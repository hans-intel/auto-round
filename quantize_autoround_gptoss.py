import contextlib
import argparse
import faulthandler
import os
import sys
import threading
import time

import pandas as pd
import psutil
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from auto_round import AutoRound


DTYPE_MAP = {
    "auto": "auto",
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def log_phase(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[quantize_gptoss] {timestamp} {message}", file=sys.stderr, flush=True)


def force_cached_kernel_loads() -> None:
    try:
        import kernels.utils as kernel_utils
    except Exception as exc:
        log_phase(f"kernel cache patch skipped error={type(exc).__name__}: {exc}")
        return

    original_install_kernel = kernel_utils.install_kernel

    def install_kernel_local_only(repo_id, revision, local_files_only=False, variant_locks=None, user_agent=None):
        return original_install_kernel(
            repo_id=repo_id,
            revision=revision,
            local_files_only=True,
            variant_locks=variant_locks,
            user_agent=user_agent,
        )

    kernel_utils.install_kernel = install_kernel_local_only
    log_phase("forced kernels.utils.install_kernel to use local_files_only=True")


@contextlib.contextmanager
def timed_phase(name: str):
    start = time.perf_counter()
    log_phase(f"{name} start")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        log_phase(f"{name} done elapsed_seconds={elapsed:.2f}")


@contextlib.contextmanager
def watchdog(name: str, seconds: int):
    enabled = seconds > 0
    if enabled:
        faulthandler.enable(file=sys.stderr)
        faulthandler.dump_traceback_later(seconds, repeat=False, file=sys.stderr)
        log_phase(f"{name} watchdog enabled seconds={seconds}")
    try:
        yield
    finally:
        if enabled:
            faulthandler.cancel_dump_traceback_later()


@contextlib.contextmanager
def heartbeat(name: str, seconds: int):
    enabled = seconds > 0
    stop_event = threading.Event()
    process = psutil.Process()
    process.cpu_percent(interval=None)

    def emit() -> None:
        while not stop_event.wait(seconds):
            try:
                children = process.children(recursive=True)
                rss_bytes = process.memory_info().rss
                child_rss_bytes = sum(child.memory_info().rss for child in children if child.is_running())
                cpu_percent = process.cpu_percent(interval=None)
                log_phase(
                    f"{name} heartbeat rss_gb={rss_bytes / (1024 ** 3):.2f} "
                    f"child_rss_gb={child_rss_bytes / (1024 ** 3):.2f} "
                    f"cpu_percent={cpu_percent:.1f} children={len(children)}"
                )
            except Exception as exc:
                log_phase(f"{name} heartbeat error={type(exc).__name__}: {exc}")

    thread = None
    if enabled:
        log_phase(f"{name} heartbeat enabled seconds={seconds}")
        thread = threading.Thread(target=emit, daemon=True)
        thread.start()
    try:
        yield
    finally:
        if enabled:
            stop_event.set()
            thread.join(timeout=max(seconds, 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True, help="Path to the GPT-OSS model")
    parser.add_argument("--dataset", required=True, help="Calibration parquet or pickle file")
    parser.add_argument("--dataset_column", default="text_input", help="Text column to read from the dataset")
    parser.add_argument("--output_dir", default=None, help="Directory to write the quantized model")
    parser.add_argument("--format", default="auto_gptq", help="AutoRound output format")
    parser.add_argument("--bits", default=4, type=int, help="Weight quantization bits")
    parser.add_argument("--group_size", default=128, type=int, help="Weight quantization group size")
    parser.add_argument("--sym", action="store_true", help="Use symmetric quantization")
    parser.add_argument("--num_samples", default=128, type=int, help="Maximum calibration samples")
    parser.add_argument("--iters", default=200, type=int, help="AutoRound iterations")
    parser.add_argument("--batch_size", default=1, type=int, help="Calibration batch size")
    parser.add_argument("--max_length", default=512, type=int, help="Calibration sequence length")
    parser.add_argument(
        "--pack_samples",
        action="store_true",
        help="Pack short texts into fixed-length token windows in original order before calibration",
    )
    parser.add_argument("--lr", default=None, type=float, help="Optional learning rate override")
    parser.add_argument("--minmax_lr", default=None, type=float, help="Optional minmax learning rate override")
    parser.add_argument(
        "--device_map",
        default="cpu",
        help="AutoRound tuning device map, such as 'cpu', '0', '0,1', 'xpu', or 'auto'",
    )
    parser.add_argument(
        "--ignore_layers",
        default="self_attn,router,lm_head,mlp.gate",
        help="Comma-separated layer patterns to keep in full precision",
    )
    parser.add_argument(
        "--low_gpu_mem_usage",
        action="store_true",
        help="Offload cached activations to CPU during tuning",
    )
    parser.add_argument(
        "--disable_low_cpu_mem_usage",
        action="store_true",
        help="Disable AutoRound immediate-saving low-CPU-memory mode",
    )
    parser.add_argument(
        "--disable_opt_rtn",
        action="store_true",
        help="Disable optimized RTN mode when iters=0",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow remote code when loading the model",
    )
    parser.add_argument(
        "--preload_model",
        action="store_true",
        help="Load the model and tokenizer explicitly before constructing AutoRound",
    )
    parser.add_argument(
        "--preload_device_map",
        default=None,
        help="Optional device_map passed to transformers when --preload_model is used",
    )
    parser.add_argument(
        "--preload_torch_dtype",
        default="auto",
        help="torch_dtype used when --preload_model is enabled: auto, bfloat16, float16, or float32",
    )
    parser.add_argument(
        "--watchdog_seconds",
        default=300,
        type=int,
        help="Emit a Python traceback if a long phase exceeds this many seconds; 0 disables it",
    )
    parser.add_argument(
        "--heartbeat_seconds",
        default=30,
        type=int,
        help="Resource heartbeat interval in seconds; 0 disables it",
    )
    parser.add_argument(
        "--stop_after_construct",
        action="store_true",
        help="Exit after AutoRound construction for loader-path debugging",
    )
    return parser.parse_args()


def load_texts(dataset_path: str, dataset_column: str, num_samples: int) -> list[str]:
    if dataset_path.endswith(".parquet"):
        dataframe = pd.read_parquet(dataset_path)
    else:
        dataframe = pd.read_pickle(dataset_path)  # nosec B301

    if dataset_column not in dataframe.columns:
        raise ValueError(f"Column '{dataset_column}' was not found in {dataset_path}")

    texts = dataframe[dataset_column].dropna().astype(str).tolist()
    if not texts:
        raise ValueError(f"No calibration rows found in column '{dataset_column}'")

    return texts[: min(len(texts), num_samples)]


def get_separator_token_ids(tokenizer) -> list[int]:
    if tokenizer.eos_token_id is not None:
        return [tokenizer.eos_token_id]
    if tokenizer.sep_token_id is not None:
        return [tokenizer.sep_token_id]
    separator_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    if separator_ids:
        return separator_ids
    raise ValueError("Tokenizer must provide eos_token_id, sep_token_id, or encode a separator string")


def pack_texts(tokenizer, texts: list[str], max_length: int) -> list[dict[str, torch.Tensor]]:
    separator_ids = get_separator_token_ids(tokenizer)
    token_stream: list[int] = []
    non_empty_texts = 0

    for text in texts:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            continue
        if token_stream:
            token_stream.extend(separator_ids)
        token_stream.extend(token_ids)
        non_empty_texts += 1

    packed_samples: list[dict[str, torch.Tensor]] = []
    usable_token_count = (len(token_stream) // max_length) * max_length
    for offset in range(0, usable_token_count, max_length):
        input_ids = torch.tensor([token_stream[offset : offset + max_length]], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        packed_samples.append({"input_ids": input_ids, "attention_mask": attention_mask})

    dropped_token_count = len(token_stream) - usable_token_count
    log_phase(
        "packed calibration dataset "
        f"source_rows={len(texts)} non_empty_rows={non_empty_texts} windows={len(packed_samples)} "
        f"window_length={max_length} total_tokens={len(token_stream)} dropped_tail_tokens={dropped_token_count}"
    )
    if not packed_samples:
        raise ValueError(
            "Packed calibration dataset is empty; increase --num_samples or reduce --max_length"
        )
    return packed_samples


def default_output_dir(model_name: str, bits: int, group_size: int, fmt: str) -> str:
    model_basename = os.path.basename(model_name.rstrip("/"))
    format_suffix = fmt.replace(":", "-")
    return f"{model_basename}-w{bits}g{group_size}-{format_suffix}"


def resolve_torch_dtype(dtype_name: str):
    normalized = dtype_name.strip().lower()
    if normalized not in DTYPE_MAP:
        valid_dtypes = ", ".join(sorted(DTYPE_MAP.keys()))
        raise ValueError(f"Unsupported preload torch dtype '{dtype_name}'. Expected one of: {valid_dtypes}")
    return DTYPE_MAP[normalized]


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or default_output_dir(args.model_name, args.bits, args.group_size, args.format)

    log_phase(
        "args parsed "
        f"model={args.model_name} dataset={args.dataset} column={args.dataset_column} "
        f"bits={args.bits} group_size={args.group_size} nsamples={args.num_samples} "
        f"iters={args.iters} batch_size={args.batch_size} max_length={args.max_length} "
        f"pack_samples={args.pack_samples} "
        f"device_map={args.device_map} format={args.format} output_dir={output_dir} "
        f"preload_model={args.preload_model} preload_device_map={args.preload_device_map} "
        f"preload_torch_dtype={args.preload_torch_dtype} "
        f"watchdog_seconds={args.watchdog_seconds} heartbeat_seconds={args.heartbeat_seconds} "
        f"stop_after_construct={args.stop_after_construct}"
    )

    force_cached_kernel_loads()

    with timed_phase("load calibration dataset"):
        texts = load_texts(args.dataset, args.dataset_column, args.num_samples)
    log_phase(f"dataset loaded rows={len(texts)}")

    model_or_path = args.model_name
    tokenizer = None
    if args.pack_samples:
        with timed_phase("load tokenizer"):
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name,
                trust_remote_code=args.trust_remote_code,
            )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        with timed_phase("pack calibration dataset"):
            calibration_dataset = pack_texts(tokenizer, texts, args.max_length)
    else:
        calibration_dataset = texts

    if args.preload_model:
        model_load_kwargs = {"trust_remote_code": args.trust_remote_code}
        if args.preload_device_map is not None:
            model_load_kwargs["device_map"] = args.preload_device_map
        model_load_kwargs["torch_dtype"] = resolve_torch_dtype(args.preload_torch_dtype)
        with timed_phase("load model"):
            with watchdog("load model", args.watchdog_seconds):
                with heartbeat("load model", args.heartbeat_seconds):
                    model_or_path = AutoModelForCausalLM.from_pretrained(
                        args.model_name,
                        **model_load_kwargs,
                    )
        if tokenizer is None:
            with timed_phase("load tokenizer"):
                tokenizer = AutoTokenizer.from_pretrained(
                    args.model_name,
                    trust_remote_code=args.trust_remote_code,
                )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        log_phase(
            f"model preloaded class={type(model_or_path).__name__} "
            f"device={getattr(model_or_path, 'device', 'unknown')}"
        )

    low_cpu_mem_usage = not args.disable_low_cpu_mem_usage
    with timed_phase("construct AutoRound"):
        with watchdog("construct AutoRound", args.watchdog_seconds):
            with heartbeat("construct AutoRound", args.heartbeat_seconds):
                autoround = AutoRound(
                    model=model_or_path,
                    tokenizer=tokenizer,
                    platform="hf",
                    scheme="W4A16",
                    dataset=calibration_dataset,
                    iters=args.iters,
                    seqlen=args.max_length,
                    nsamples=len(calibration_dataset),
                    batch_size=args.batch_size,
                    low_gpu_mem_usage=args.low_gpu_mem_usage,
                    low_cpu_mem_usage=low_cpu_mem_usage,
                    device_map=args.device_map,
                    enable_torch_compile=False,
                    disable_opt_rtn=args.disable_opt_rtn,
                    trust_remote_code=args.trust_remote_code,
                    bits=args.bits,
                    group_size=args.group_size,
                    sym=args.sym,
                    lr=args.lr,
                    minmax_lr=args.minmax_lr,
                    ignore_layers=args.ignore_layers,
                )
    log_phase("AutoRound constructed")

    if args.stop_after_construct:
        log_phase("stop_after_construct requested")
        return

    with timed_phase("quantize_and_save"):
        with watchdog("quantize_and_save", args.watchdog_seconds):
            with heartbeat("quantize_and_save", args.heartbeat_seconds):
                log_phase(f"starting quantize_and_save output_dir={output_dir}")
                autoround.quantize_and_save(output_dir, format=args.format)
    log_phase("quantize_and_save finished")


if __name__ == "__main__":
    main()
