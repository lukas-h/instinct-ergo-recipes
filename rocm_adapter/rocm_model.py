"""Ergo on AMD Instinct. vLLM owns paged attention, scheduling, tokenization and the API."""
import os
from dataclasses import replace

import torch
import triton
from torch import nn
from vllm.distributed import (get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size,
                              tensor_model_parallel_all_reduce)
from aiter.ops.triton.moe.moe_routing.routing import (
    ExptData,
    RoutingData,
    _compute_expt_data_internal,
    _ep_sort_scratch,
    ep_sort_routing,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, LinearBase, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import SupportsEagle3
from vllm.models.ergo.nvidia.norm import ErgoNormScale, ErgoResidual
from .activation import relu2, round_mx8
from .experts import a16w4_local_gemm, combine, fused_route, project, select_a16w4_configs


def _patch_dspark_markov_gathered() -> None:
    """Fix upstream vLLM dtype mismatch in DSparkMarkovHead.apply_bias_gathered
    when logits/values are float32 and Markov weights/embeds are bfloat16."""
    try:
        from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead
    except ImportError:
        return
    if getattr(DSparkMarkovHead, "_fp32_gathered_patched", False):
        return
    orig = DSparkMarkovHead.apply_bias_gathered

    def _apply_bias_gathered_fp32_safe(self, markov_embed, logits, values, index, scale=1.0):
        if (
            not (self.markov_w2._retain_weight_for_gather and self.markov_w2.is_w4a16_nvfp4)
            and values.dtype != markov_embed.dtype
        ):
            weight = self.markov_w2.weight[index]
            if weight.dtype != markov_embed.dtype:
                raise RuntimeError(
                    "Gathered Markov projection requires unquantized weights or "
                    "retained ModelOpt W4A16 NVFP4 weights."
                )
            delta = torch.bmm(weight, markov_embed.unsqueeze(-1)).squeeze(-1)
            corrected = values + delta.to(values.dtype) * scale
            return logits.scatter_(1, index, corrected)
        return orig(self, markov_embed, logits, values, index, scale=scale)

    DSparkMarkovHead.apply_bias_gathered = _apply_bias_gathered_fp32_safe
    DSparkMarkovHead._fp32_gathered_patched = True


_patch_dspark_markov_gathered()


class _ErgoFp8DenseQuantConfig(QuantizationConfig):
    """Online PTPC FP8 quantization for Ergo's dense BF16 linear projections
    (wqkv, wo, Layer-0 ErgoMLP, shared_up_proj, shared_down_proj) while leaving
    routed MXFP4 experts and target lm_head untouched."""

    def get_name(self) -> str:
        return "ergo_fp8_dense"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_ErgoFp8DenseQuantConfig":
        return cls()

    def get_quant_method(self, layer: nn.Module, prefix: str):
        if isinstance(layer, LinearBase):
            return Fp8PtpcOnlineLinearMethod()
        return None

    def get_scaled_act_names(self) -> list[str]:
        return []


class RocmErgoMoE(nn.Module):
    def __init__(self, vllm_config, config, prefix):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
        if config.num_experts % tp or vllm_config.parallel_config.enable_eplb:
            raise ValueError("This ROCm layout needs evenly distributed, fixed expert shards.")
        h, i = config.hidden_size, config.moe_intermediate_size
        self.local = config.num_experts // tp
        self.first = rank * self.local
        self.top = config.num_experts_per_tok
        self.scale = config.moe_routed_scaling_factor
        self.eps = config.rms_norm_eps
        self.tp = tp

        def weight(shape, dtype):
            return nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)

        self.up_proj = weight((self.local, i, h // 2), torch.uint8)
        self.down_proj = weight((self.local, h, i // 2), torch.uint8)
        self.up_proj_scale = weight((self.local, i, h // 32), torch.uint8)
        self.down_proj_scale = weight((self.local, h, i // 32), torch.uint8)
        self.expert_output_norm = ErgoNormScale(self.local, h)
        self.gate_kernel = weight((h, config.num_experts), torch.float32)
        self.router_bias = weight((config.num_experts,), torch.float32)
        ids = torch.arange(config.num_experts, dtype=torch.int32) - self.first
        self.register_buffer("local_ids", torch.where((ids >= 0) & (ids < self.local), ids, -1), persistent=False)
        self.shared_up_proj = ColumnParallelLinear(
            h, config.shared_intermediate_size, bias=False,
            quant_config=vllm_config.quant_config,
            prefix=prefix + ".shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size, h, bias=False, reduce_results=False,
            quant_config=vllm_config.quant_config,
            prefix=prefix + ".shared_down_proj",
        )
        self.shared_expert_output_norm = ErgoNormScale(h)

    def forward(self, x):
        num_tokens = x.shape[0]
        if num_tokens == 0:
            return torch.empty_like(x), torch.empty_like(x)
        x = x.contiguous()
        logits = x.float() @ self.gate_kernel
        ids, gates = fused_route(logits, self.router_bias, self.scale, self.top)

        if num_tokens >= 4:
            up_cfg, down_cfg = select_a16w4_configs(num_tokens)
            bm = up_cfg[0]
            n_gates = num_tokens * self.top
            bufs = _compute_expt_data_internal(self.local, n_gates, bm, x.device)
            hist, tk, gi, gs, _, _ = ep_sort_routing(
                gates, ids, self.local_ids, self.local, None, num_tokens, self.top, n_gates, bufs
            )
            local_hist = hist[:self.local]
            ex = ExptData(local_hist, bufs[0], bufs[1], bufs[2])
            rd = RoutingData(
                block_m=bm,
                gate_scal=gs,
                expt_hist=local_hist,
                n_expts_tot=self.local,
                n_expts_act=self.top,
                expt_data=ex,
                topk_ids=ids,
            )
            # Keep static shapes with zero host sync across all 4 TP/EP ranks.
            # _moe_gemm_a16w4 reads ExptOffsSum on-device to skip padding tiles.
            up = a16w4_local_gemm(
                round_mx8(x), self.up_proj.transpose(1, 2), self.up_proj_scale.transpose(1, 2),
                rd, tk, n_gates, up_cfg,
            )
            down = a16w4_local_gemm(
                round_mx8(up, relu2=True), self.down_proj.transpose(1, 2), self.down_proj_scale.transpose(1, 2),
                rd, None, n_gates, down_cfg,
            )
            res = combine(down, ids, gates, self.expert_output_norm.scale, self.first, self.eps, gi, out_dtype=x.dtype)
        else:
            up = project(round_mx8(x), self.up_proj, self.up_proj_scale, ids, self.first, self.top, None)
            down = project(round_mx8(up, relu2=True), self.down_proj, self.down_proj_scale, ids, self.first, 1, None)
            res = combine(down, ids, gates, self.expert_output_norm.scale, self.first, self.eps, None, out_dtype=x.dtype)

        shared, _ = self.shared_up_proj(x)
        shared, _ = self.shared_down_proj(relu2(shared))
        if self.tp > 1:
            if num_tokens <= 2048:
                packed = tensor_model_parallel_all_reduce(torch.stack((res, shared), dim=0))
                return packed[0], packed[1]
            return tensor_model_parallel_all_reduce(res), tensor_model_parallel_all_reduce(shared)
        return res, shared


class ErgoForCausalLM(nn.Module, SupportsEagle3):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        from vllm.models.ergo.nvidia.model import ErgoModel
        self.config = vllm_config.model_config.hf_config
        if getattr(self.config, "quantization_config", {}).get("quant_method") != "mxfp4":
            raise ValueError("The ROCm adapter is for the released Ergo MXFP4 checkpoint.")
        model_vllm_config = vllm_config
        if os.environ.get("ERGO_FP8_DENSE", "0") == "1":
            model_vllm_config = replace(vllm_config, quant_config=_ErgoFp8DenseQuantConfig())
        self.model = ErgoModel(vllm_config=model_vllm_config, prefix=prefix + "model")
        self.lm_head = ParallelLMHead(self.config.vocab_size, self.config.hidden_size, prefix=prefix + "lm_head")
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model._set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = self.config.num_hidden_layers
        return (2, num_layers // 2, num_layers - 3)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        return self.model(input_ids, positions, inputs_embeds)

    def embed_input_ids(self, input_ids):
        return self.model.embed_input_ids(input_ids)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        routed = {"up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"}
        for ckpt, w in weights:
            if ckpt == "output.weight":
                name = "lm_head.weight"
            else:
                name = "model." + ckpt.replace("tok_embeddings.", "embed_tokens.", 1)
            if ".feed_forward." in name:
                path, leaf = name.split(".feed_forward.", 1)
                if leaf in routed:
                    module = self.get_submodule(path + ".feed_forward")
                    w = w.narrow(0, module.first, module.local)
                elif leaf in ("shared_up_proj", "shared_down_proj"):
                    name += ".weight"
                    w = w.t()
            param = params[name]
            loader = getattr(param, "weight_loader", None)
            if loader:
                loader(param, w)
            else:
                if param.shape != w.shape:
                    raise ValueError(f"{name}: {param.shape} vs {w.shape}")
                param.data.copy_(w)
            loaded.add(name)
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.process_weights_after_loading()
            elif isinstance(module, RocmErgoMoE):
                # Pre-allocate persistent EP sort scratch on the default allocator before graph capture.
                _ep_sort_scratch(module.local_ids.device, triton.next_power_of_2(module.local + 1))
        return loaded
