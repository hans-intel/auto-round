# Copyright (c) 2025 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import torch
import transformers
from packaging import version
from torch import nn

transformers_version = version.parse(transformers.__version__)
if transformers_version < version.parse("5.0.0"):
    from transformers.modeling_utils import no_init_weights
else:
    from transformers.initialization import no_init_weights

from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP

from auto_round.modeling.fused_moe.replace_modules import ReplacementModuleBase
from auto_round.modeling.fused_moe.utils import _update_parameter
from auto_round.utils import clear_memory, logger, unsupported_meta_device


def _env_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _mxfp4_dequant_enabled() -> bool:
    return _env_enabled("AUTOROUND_GPT_OSS_MXFP4_TO_BF16") or _env_enabled("VLLM_GPT_OSS_MXFP4_TO_BF16")


def _debug_enabled() -> bool:
    return _env_enabled("AUTOROUND_GPT_OSS_MXFP4_DEBUG")


def _index_add_chunk_size() -> int:
    raw = os.getenv("AUTOROUND_GPT_OSS_INDEX_ADD_CHUNK", "256")
    try:
        return max(1, int(raw))
    except Exception:
        return 256


def _no_grad_moe_enabled() -> bool:
    raw = os.getenv("AUTOROUND_GPT_OSS_NO_GRAD_MOE")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _force_cpu_experts_enabled() -> bool:
    return False


def _bytes_to_gb(num_bytes: int) -> float:
    return float(num_bytes) / (1024**3)


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _describe_tensor(tensor: object) -> str:
    if isinstance(tensor, torch.Tensor):
        return (
            f"type={type(tensor)} shape={tuple(tensor.shape)} dtype={tensor.dtype} "
            f"device={tensor.device} contiguous={tensor.is_contiguous()} "
            f"numel={tensor.numel()} bytes={_tensor_bytes(tensor)}"
        )
    return f"type={type(tensor)}"


def _debug_log(message: str) -> None:
    if _debug_enabled():
        logger.warning(f"[GPT_OSS_MXFP4_DEBUG] {message}")


def _debug_log_tensor(name: str, tensor: object) -> None:
    if _debug_enabled():
        logger.warning(f"[GPT_OSS_MXFP4_DEBUG] {name}: {_describe_tensor(tensor)}")


def _debug_log_xpu_memory(prefix: str) -> None:
    if not _debug_enabled():
        return
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        try:
            allocated = torch.xpu.memory_allocated()
            reserved = torch.xpu.memory_reserved()
            logger.warning(
                "[GPT_OSS_MXFP4_DEBUG] "
                f"{prefix}: xpu_mem_allocated={_bytes_to_gb(allocated):.3f}GB "
                f"xpu_mem_reserved={_bytes_to_gb(reserved):.3f}GB"
            )
        except Exception as exc:
            logger.warning(f"[GPT_OSS_MXFP4_DEBUG] {prefix}: failed to read XPU memory: {exc}")


def _debug_log_sample_stats(name: str, tensor: object, sample_size: int = 4096) -> None:
    if not _debug_enabled() or not isinstance(tensor, torch.Tensor):
        return
    try:
        flat = tensor.reshape(-1)
        if flat.numel() == 0:
            logger.warning(f"[GPT_OSS_MXFP4_DEBUG] {name}: empty tensor")
            return
        sample = flat[: min(sample_size, flat.numel())].to(torch.float32)
        finite_ratio = float(torch.isfinite(sample).float().mean().item())
        min_v = float(sample.min().item())
        max_v = float(sample.max().item())
        mean_v = float(sample.mean().item())
        logger.warning(
            "[GPT_OSS_MXFP4_DEBUG] "
            f"{name}: sample_n={sample.numel()} finite_ratio={finite_ratio:.6f} "
            f"min={min_v:.6f} max={max_v:.6f} mean={mean_v:.6f}"
        )
    except Exception as exc:
        logger.warning(f"[GPT_OSS_MXFP4_DEBUG] {name}: failed sample stats: {exc}")


def _get_first_attr(obj: object, attr_names: tuple[str, ...]):
    for attr_name in attr_names:
        if hasattr(obj, attr_name):
            return getattr(obj, attr_name)
    return None


def _find_scale_tensor(experts: nn.Module, proj: str) -> torch.Tensor | None:
    candidates = (
        f"{proj}_scales",
        f"{proj}_scale",
        f"{proj}_weight_scale",
    )
    scale_tensor = _get_first_attr(experts, candidates)
    if isinstance(scale_tensor, torch.Tensor):
        return scale_tensor
    return None


def _unswizzle_to_blocks_scales(experts: nn.Module, proj: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    proj_tensor = _get_first_attr(experts, (proj,))
    precision_cfg = _get_first_attr(experts, (f"{proj}_precision_config",))
    if proj_tensor is None or precision_cfg is None:
        return None

    try:
        unswizzle_data = proj_tensor.storage.layout.unswizzle_data
        weight_data = proj_tensor.storage.data
        scale_tensor = precision_cfg.weight_scale
        unswizzle_scale = scale_tensor.storage.layout.unswizzle_data
        scale_data = scale_tensor.storage.data

        blocks = unswizzle_data(weight_data).transpose(-1, -2)
        scales = unswizzle_scale(scale_data).transpose(-1, -2)

        num_local_experts = experts.num_experts
        hidden_size = experts.hidden_size
        intermediate_size = experts.intermediate_size
        if proj == "gate_up_proj":
            blocks = blocks.reshape(num_local_experts, 2 * intermediate_size, hidden_size // 32, 16)
        else:
            blocks = blocks.reshape(num_local_experts, hidden_size, intermediate_size // 32, 16)

        return blocks, scales
    except Exception:
        return None


def _is_unpacked_expert_weight(tensor: object) -> bool:
    return isinstance(tensor, torch.Tensor) and tensor.ndim == 3


def _to_indexable_torch_tensor(tensor: object, name: str) -> torch.Tensor:
    if isinstance(tensor, torch.Tensor):
        try:
            _ = tensor[(0,) * tensor.ndim] if tensor.ndim > 0 else tensor
            return tensor
        except Exception:
            _debug_log(f"{name}: tensor reports torch.Tensor but indexing fails; trying fallback conversion")

    data = getattr(getattr(tensor, "storage", None), "data", None)
    if isinstance(data, torch.Tensor):
        _debug_log(f"{name}: using storage.data fallback")
        return data

    if hasattr(tensor, "__dlpack__"):
        try:
            return torch.utils.dlpack.from_dlpack(tensor)
        except Exception:
            pass

    try:
        converted = torch.as_tensor(tensor)
        if isinstance(converted, torch.Tensor):
            return converted
    except Exception:
        pass

    raise RuntimeError(
        f"{name} could not be converted to torch.Tensor for indexing. got type={type(tensor)}"
    )


def _dequantize_mxfp4_experts_to_bf16(original: GptOssMLP) -> tuple[torch.Tensor, torch.Tensor]:
    experts = original.experts
    _debug_log(f"dequantize entry experts_type={type(experts)}")
    gate_up_proj_blocks = _get_first_attr(experts, ("gate_up_proj_blocks", "gate_up_proj"))
    down_proj_blocks = _get_first_attr(experts, ("down_proj_blocks", "down_proj"))
    gate_up_proj_scales = _find_scale_tensor(experts, "gate_up_proj")
    down_proj_scales = _find_scale_tensor(experts, "down_proj")

    _debug_log_tensor("gate_up_proj_blocks(initial)", gate_up_proj_blocks)
    _debug_log_tensor("down_proj_blocks(initial)", down_proj_blocks)
    _debug_log_tensor("gate_up_proj_scales(initial)", gate_up_proj_scales)
    _debug_log_tensor("down_proj_scales(initial)", down_proj_scales)

    if gate_up_proj_scales is None or down_proj_scales is None:
        gate_unswizzled = _unswizzle_to_blocks_scales(experts, "gate_up_proj")
        down_unswizzled = _unswizzle_to_blocks_scales(experts, "down_proj")
        if gate_unswizzled is not None and down_unswizzled is not None:
            gate_up_proj_blocks, gate_up_proj_scales = gate_unswizzled
            down_proj_blocks, down_proj_scales = down_unswizzled
            _debug_log("using unswizzled blocks/scales fallback")
            _debug_log_tensor("gate_up_proj_blocks(unswizzled)", gate_up_proj_blocks)
            _debug_log_tensor("down_proj_blocks(unswizzled)", down_proj_blocks)
            _debug_log_tensor("gate_up_proj_scales(unswizzled)", gate_up_proj_scales)
            _debug_log_tensor("down_proj_scales(unswizzled)", down_proj_scales)

    if gate_up_proj_scales is None or down_proj_scales is None:
        attrs = sorted(set(list(vars(experts).keys()) + list(experts._parameters.keys()) + list(experts._buffers.keys())))
        raise RuntimeError(
            "AUTOROUND_GPT_OSS_MXFP4_TO_BF16 is enabled, but required MXFP4 scale tensors "
            "for gate_up_proj/down_proj were not found on original.experts. "
            f"Available attrs/params/buffers: {attrs}"
        )

    if not isinstance(gate_up_proj_blocks, torch.Tensor) or not isinstance(down_proj_blocks, torch.Tensor):
        raise RuntimeError(
            "AUTOROUND_GPT_OSS_MXFP4_TO_BF16/VLLM_GPT_OSS_MXFP4_TO_BF16 is enabled, but MXFP4 block tensors "
            "(gate_up_proj/down_proj or *_blocks) are not torch.Tensor."
        )

    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    _debug_log_xpu_memory("before convert_moe_packed_tensors")

    gate_up_proj = convert_moe_packed_tensors(gate_up_proj_blocks, gate_up_proj_scales, dtype=torch.bfloat16)
    down_proj = convert_moe_packed_tensors(down_proj_blocks, down_proj_scales, dtype=torch.bfloat16)
    _debug_log_tensor("gate_up_proj(dequantized_raw)", gate_up_proj)
    _debug_log_tensor("down_proj(dequantized_raw)", down_proj)
    gate_up_proj = _to_indexable_torch_tensor(gate_up_proj, "gate_up_proj")
    down_proj = _to_indexable_torch_tensor(down_proj, "down_proj")
    _debug_log_tensor("gate_up_proj(indexable)", gate_up_proj)
    _debug_log_tensor("down_proj(indexable)", down_proj)
    _debug_log_xpu_memory("after convert_moe_packed_tensors")
    return gate_up_proj, down_proj


class GPTOssSingleExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype | None = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.alpha = 1.702
        self.limit = 7.0
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=True, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=True, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        glu = gate * torch.sigmoid(gate * self.alpha)
        act = (up + 1) * glu
        return self.down_proj(act)


class SequentialGPTOSSMoE(ReplacementModuleBase):
    """
    Replaces GPT-OSS fused-expert MoE with per-expert `GPTOssSingleExpert` modules.
    Copies weights from fused tensors and reuses the original router and optional shared_expert.
    """

    def __init__(self, original: GptOssMLP, config: GptOssConfig):
        super().__init__(original)
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        dtype_str = getattr(config, "torch_dtype", None) or getattr(config, "dtype", None)
        dtype = torch.bfloat16 if str(dtype_str).endswith("bfloat16") else torch.float32
        top_k = config.num_experts_per_tok
        self.hidden_size = hidden_size
        self.intermediate = intermediate_size
        self.top_k = top_k
        self.router = original.router
        self.shared_expert = getattr(original, "shared_expert", None)
        self._debug_forward_logged = False
        self._force_cpu_experts = _force_cpu_experts_enabled()
        self._no_grad_moe = _no_grad_moe_enabled()

        # Number of experts
        E = original.experts.gate_up_proj.shape[0]
        self.num_experts = E

        # Build per-expert MLPs
        self.experts = nn.ModuleList()
        target_device = next(original.experts.parameters()).device
        with no_init_weights(), torch.device("meta"):
            for _ in range(E):
                self.experts.append(GPTOssSingleExpert(hidden_size, intermediate_size, dtype=dtype))

    def _materialize_weights(self) -> None:
        original = self._get_original_module()
        if not unsupported_meta_device(original):
            gate_up_proj = original.experts.gate_up_proj
            down_proj = original.experts.down_proj

            _debug_log(f"materialize start dequant_enabled={_mxfp4_dequant_enabled()}")
            _debug_log_tensor("original.experts.gate_up_proj", gate_up_proj)
            _debug_log_tensor("original.experts.down_proj", down_proj)
            _debug_log_tensor("original.experts.gate_up_proj_bias", original.experts.gate_up_proj_bias)
            _debug_log_tensor("original.experts.down_proj_bias", original.experts.down_proj_bias)

            if _mxfp4_dequant_enabled() and (
                not _is_unpacked_expert_weight(gate_up_proj) or not _is_unpacked_expert_weight(down_proj)
            ):
                gate_up_proj, down_proj = _dequantize_mxfp4_experts_to_bf16(original)

            gate_up_proj = _to_indexable_torch_tensor(gate_up_proj, "gate_up_proj")
            down_proj = _to_indexable_torch_tensor(down_proj, "down_proj")

            if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
                raise RuntimeError(
                    "Expected dequantized GPT-OSS expert weights with rank-3 tensors "
                    f"(gate_up_proj/down_proj), but got shapes {tuple(gate_up_proj.shape)} and "
                    f"{tuple(down_proj.shape)}. If using MXFP4 packed weights, set "
                    "AUTOROUND_GPT_OSS_MXFP4_TO_BF16=1."
                )

            _debug_log_tensor("gate_up_proj(materialized)", gate_up_proj)
            _debug_log_tensor("down_proj(materialized)", down_proj)
            if gate_up_proj.ndim == 3 and down_proj.ndim == 3 and gate_up_proj.shape[0] > 0 and down_proj.shape[0] > 0:
                _debug_log_sample_stats("gate_up_proj.expert0", gate_up_proj[0])
                _debug_log_sample_stats("down_proj.expert0", down_proj[0])

            for i, mlp in enumerate(self.experts):
                _update_parameter(mlp.gate_proj, "weight", gate_up_proj[i, :, ::2].T.contiguous())
                _update_parameter(mlp.up_proj, "weight", gate_up_proj[i, :, 1::2].T.contiguous())
                _update_parameter(mlp.down_proj, "weight", down_proj[i].T.contiguous())

                _update_parameter(mlp.gate_proj, "bias", original.experts.gate_up_proj_bias[i, ::2])
                _update_parameter(mlp.up_proj, "bias", original.experts.gate_up_proj_bias[i, 1::2])
                _update_parameter(mlp.down_proj, "bias", original.experts.down_proj_bias[i])  # [H]

            original.experts.to_empty(device="meta")  # release original experts parameters
            clear_memory()
            _debug_log_xpu_memory("after materialize+clear_memory")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)

        if _debug_enabled() and not self._debug_forward_logged:
            self._debug_forward_logged = True
            _debug_log_tensor("forward.hidden_states", hidden_states)
            _debug_log_tensor("forward.x", x)
            if len(self.experts) > 0:
                _debug_log_tensor("forward.expert0.gate_proj.weight", self.experts[0].gate_proj.weight)
                _debug_log_tensor("forward.expert0.up_proj.weight", self.experts[0].up_proj.weight)
                _debug_log_tensor("forward.expert0.down_proj.weight", self.experts[0].down_proj.weight)
                _debug_log_sample_stats("forward.expert0.gate_proj.weight", self.experts[0].gate_proj.weight)
                _debug_log_sample_stats("forward.expert0.up_proj.weight", self.experts[0].up_proj.weight)
                _debug_log_sample_stats("forward.expert0.down_proj.weight", self.experts[0].down_proj.weight)
            _debug_log_xpu_memory("forward(first_call)")

        # Use the original router (it returns scores and indices already softmaxed over top-k)
        router_scores, router_indices = self.router(x)  # scores: [tokens, E], indices: [tokens, k]
        router_scores = router_scores.detach()

        no_grad_ctx = torch.no_grad() if self._no_grad_moe else torch.enable_grad()
        with no_grad_ctx:
            if self.shared_expert is not None:
                final_hidden_states = self.shared_expert(x)
            else:
                final_hidden_states = torch.zeros_like(x)

            expert_mask = torch.nn.functional.one_hot(router_indices, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            chunk_size = _index_add_chunk_size()

            for expert_idx in expert_hit:
                expert_idx = expert_idx[0]
                if expert_idx == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                num_idx = token_idx.numel()
                for start in range(0, num_idx, chunk_size):
                    end = min(start + chunk_size, num_idx)
                    chunk_token_idx = token_idx[start:end]
                    chunk_top_k_pos = top_k_pos[start:end]
                    current_state = x[chunk_token_idx]
                    expert_output = self.experts[expert_idx](current_state)
                    expert_output.mul_(router_scores[chunk_token_idx, chunk_top_k_pos, None])
                    final_hidden_states[chunk_token_idx] = (
                        final_hidden_states[chunk_token_idx] + expert_output.to(x.dtype)
                    )

        return final_hidden_states.view(B, T, H), router_scores.view(B * T, -1)

    @classmethod
    def original_module_class(cls) -> str:
        """Return the class name of the module this replaces."""
        return "GptOssMLP"

    @classmethod
    def from_original(
        cls,
        original: GptOssMLP,
        config: GptOssConfig,
        **kwargs,
    ) -> "SequentialGPTOSSMoE":
        """Create an instance from the original module."""
        return cls(original, config)
