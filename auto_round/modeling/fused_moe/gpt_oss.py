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
from auto_round.utils import clear_memory, unsupported_meta_device


def _get_first_attr(obj: object, attr_names: tuple[str, ...]):
    for attr_name in attr_names:
        if hasattr(obj, attr_name):
            return getattr(obj, attr_name)
    return None


def _find_scale_tensor(experts: nn.Module, proj: str) -> torch.Tensor | None:
    for attr_name in (f"{proj}_scales", f"{proj}_scale", f"{proj}_weight_scale"):
        scale_tensor = getattr(experts, attr_name, None)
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
            pass

    data = getattr(getattr(tensor, "storage", None), "data", None)
    if isinstance(data, torch.Tensor):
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
    gate_up_proj_blocks = _get_first_attr(experts, ("gate_up_proj_blocks", "gate_up_proj"))
    down_proj_blocks = _get_first_attr(experts, ("down_proj_blocks", "down_proj"))
    gate_up_proj_scales = _find_scale_tensor(experts, "gate_up_proj")
    down_proj_scales = _find_scale_tensor(experts, "down_proj")

    if gate_up_proj_scales is None or down_proj_scales is None:
        gate_unswizzled = _unswizzle_to_blocks_scales(experts, "gate_up_proj")
        down_unswizzled = _unswizzle_to_blocks_scales(experts, "down_proj")
        if gate_unswizzled is not None and down_unswizzled is not None:
            gate_up_proj_blocks, gate_up_proj_scales = gate_unswizzled
            down_proj_blocks, down_proj_scales = down_unswizzled

    if not all(
        isinstance(tensor, torch.Tensor)
        for tensor in (gate_up_proj_blocks, gate_up_proj_scales, down_proj_blocks, down_proj_scales)
    ):
        raise RuntimeError(
            "Unable to resolve GPT-OSS MXFP4 packed tensors and scales for expert dequantization"
        )

    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    gate_up_proj = convert_moe_packed_tensors(gate_up_proj_blocks, gate_up_proj_scales, dtype=torch.bfloat16)
    down_proj = convert_moe_packed_tensors(down_proj_blocks, down_proj_scales, dtype=torch.bfloat16)
    return _to_indexable_torch_tensor(gate_up_proj, "gate_up_proj"), _to_indexable_torch_tensor(
        down_proj, "down_proj"
    )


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

            if not _is_unpacked_expert_weight(gate_up_proj) or not _is_unpacked_expert_weight(down_proj):
                gate_up_proj, down_proj = _dequantize_mxfp4_experts_to_bf16(original)

            gate_up_proj = _to_indexable_torch_tensor(gate_up_proj, "gate_up_proj")
            down_proj = _to_indexable_torch_tensor(down_proj, "down_proj")

            if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
                raise RuntimeError(
                    "Expected GPT-OSS expert weights with rank-3 tensors for gate_up_proj/down_proj, "
                    f"but got shapes {tuple(gate_up_proj.shape)} and {tuple(down_proj.shape)}"
                )

            for i, mlp in enumerate(self.experts):
                _update_parameter(mlp.gate_proj, "weight", gate_up_proj[i, :, ::2].T.contiguous())
                _update_parameter(mlp.up_proj, "weight", gate_up_proj[i, :, 1::2].T.contiguous())
                _update_parameter(mlp.down_proj, "weight", down_proj[i].T.contiguous())

                _update_parameter(mlp.gate_proj, "bias", original.experts.gate_up_proj_bias[i, ::2])
                _update_parameter(mlp.up_proj, "bias", original.experts.gate_up_proj_bias[i, 1::2])
                _update_parameter(mlp.down_proj, "bias", original.experts.down_proj_bias[i])  # [H]
            original.experts.to_empty(device="meta")  # release original experts parameters
            clear_memory()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)

        # Use the original router (it returns scores and indices already softmaxed over top-k)
        router_scores, router_indices = self.router(x)  # scores: [tokens, E], indices: [tokens, k]

        final_hidden_states = self.shared_expert(x) if self.shared_expert is not None else torch.zeros_like(x)
        num_all_tokens, total_num_experts = x.size(0), self.num_experts
        mask_weights = torch.zeros((num_all_tokens, total_num_experts), dtype=x.dtype, device=x.device)
        topk_ids, experts_mask = router_indices, router_scores
        topk_ids = topk_ids.to(torch.int64)

        mask_weights.scatter_(-1, topk_ids, 1)

        mask_weights = mask_weights[:num_all_tokens, :total_num_experts]
        mask_weights = mask_weights.transpose(0, 1)
        experts_mask = experts_mask[:num_all_tokens, :total_num_experts]
        experts_mask = experts_mask.transpose(0, 1)
        num_experts = total_num_experts
        for expert_index in range(num_experts):
            mask_weight = mask_weights[expert_index].unsqueeze(1)
            current_state_static = x * mask_weight
            expert = self.experts[expert_index]
            expert_output = expert(current_state_static)
            expert_output = expert_output * experts_mask[expert_index].unsqueeze(1)
            final_hidden_states += expert_output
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
