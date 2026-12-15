# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the AMD model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This AMD variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import os

import torch
from torch import nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    CUDAGraphMode,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.models.utils import maybe_prefix
from vllm.utils.torch_utils import direct_register_custom_op

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    _hc_combine_norm,
    _hc_gate_mix,
    _hc_silu,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)

logger = init_logger(__name__)

# The fused HC decode op is templated for 1..4 token rows by default; a wider
# decode batch is served by running the same token-parallel op over 4-row slices.
_NATIVE_HC_MIX_ROWS = 4


def _hc_q8_enabled() -> bool:
    """Read the HC projections as their checkpoint Q8_0 blocks (default off)."""
    return os.getenv("VLLM_QWEN4EXP_HC_Q8", "0") == "1"


def _hc_mix_chunk_rows() -> int:
    """Token rows the fused op may take in one launch.

    8-row slices read every HC weight once per decode step instead of the
    twice the 4-row chunking costs at a padded width of 8. Both are token
    parallel, so the math is unchanged. Requires the rebuild that adds the
    8-row template; a tree with the old op keeps the 4-row cut-off.
    """
    if (
        os.getenv("VLLM_QWEN4EXP_HC_MIX_ROWS8", "0") == "1"
        and hasattr(torch.ops._rocm_C, "qwen4exp_hc_mix_q8")
    ):
        return 8
    return _NATIVE_HC_MIX_ROWS


# The layout win is a GEMM-tile selection that scales with M, while the
# per-call transpose costs ~0.53 ms/mix; break-even is ~1300 tokens, so 2048
# leaves ~0.4 ms/mix margin. Below it the flag must stay inert: the decode
# graph takes this projection path when the native HC mix is not captured
# (FULL_DECODE_ONLY does not match CUDAGraphMode.FULL), and an ungated flag
# cost +1.77 ms at c1 and +34-48 ms at TTFT@512.
_HC_PREFILL_LAYOUT_MIN_ROWS = 2048


def _hc_prefill_layout_enabled(rows: int) -> bool:
    """Feed large-M HC projections as a row-major operand (default off).

    `F.linear(x, W)` hands rocBLAS a transposed-B GEMM; for the HC prefill
    shapes (N=336 / N=10240, K=10240 / K=320) that picks a 7.7-TFLOPS Tensile
    tile, while the same FLOPs with a row-major transposed operand reach
    11.4-13.2 TFLOPS. The copy is per call (~6.9 MB/mix, 0.36 ms), so no
    resident transposed weight copy is kept. Prefill only (>= 2048 rows): at
    M=512 the copy costs more than the tile wins. Not for LoRA serving, where
    the Linear wrapper carries the adapter delta.
    """
    return (
        rows >= _HC_PREFILL_LAYOUT_MIN_ROWS
        and os.getenv("VLLM_QWEN4EXP_HC_PREFILL_LAYOUT", "0") == "1"
    )


def _hc_mix_out_enabled() -> bool:
    """Write chunked HC-mix outputs into preallocated buffers (default off).

    At a padded width of 8 the decode rows are split into two 4-row calls; the
    shipped glue joins the three per-chunk outputs with torch.cat, i.e. three
    copy kernels per mix (~13 us x 96 mixes = 1.25 ms/step at c8). With this
    flag the chunks write straight into the preallocated outputs by row offset
    (the op's out_materialized/out_block/out_injection arguments) and no cat
    runs. The kernels and arithmetic are unchanged: bitwise identical.
    """
    return os.getenv("VLLM_QWEN4EXP_HC_MIX_OUT", "0") == "1"


def _hc_mix_fast_enabled() -> bool:
    """Use the single-call 8-row fast kernels for the c8 chunk join (default off).

    With VLLM_QWEN4EXP_HC_MIX_FAST=1 an 8-row decode mix no longer splits into
    two 4-row chunks: `_native_hc_mix` makes one 8-row call and
    `qwen4exp_hc_mix` runs the 8-row fast kernels (one norm pass for all 8 rows;
    half2-chain 2-rows-per-CTA down; 8-columns-per-CTA up with a 3-step 8-lane
    shfl reduction). Rows 1..7 keep the shipped kernels and chunking, so
    c1..c4 stay bitwise identical. Default off keeps the shipped path
    byte-identical.
    """
    return os.getenv("VLLM_QWEN4EXP_HC_MIX_FAST", "0") == "1"


def _hc_final_native_enabled() -> bool:
    """Run the final (use_combine=False) mixer through the fused op too."""
    return os.getenv("VLLM_QWEN4EXP_HC_FINAL_NATIVE", "0") == "1"


def _native_hc_mix_max_rows() -> int:
    """Row cap for the fused HC decode op.

    The op is templated for 1..4 rows; above that it used to fall back to a
    5-kernel Triton chain per mix (~97 mixes/step), which was the decode step
    cliff between 4 and 5 concurrent streams (34.4 -> 128.8 ms). Every kernel in
    the op is token-parallel, so 4-row slices are concatenated instead: measured
    128.4 -> 110.0 ms and 62.4 -> 72.7 tok/s aggregate at 8 streams, bit-exact
    against the per-row path, no change at <=4 streams. Set
    VLLM_QWEN4EXP_HC_MIX_MAX_ROWS=4 to restore the old cut-off.
    """
    try:
        return max(
            4,
            int(os.getenv("VLLM_QWEN4EXP_HC_MIX_MAX_ROWS", "8")),
        )
    except ValueError:
        return _NATIVE_HC_MIX_ROWS


def _native_hc_mix(hidden_states, block, injection, norm, down, up, eps, q8=None):
    """Run the fused HC decode op, chunking rows past its template width."""
    if q8 is not None:
        op = torch.ops._rocm_C.qwen4exp_hc_mix_q8
        down, up = q8
    else:
        op = torch.ops._rocm_C.qwen4exp_hc_mix
    chunk = _hc_mix_chunk_rows()
    if (
        chunk < 8
        and q8 is None
        and hidden_states.shape[0] == 8
        and _hc_mix_fast_enabled()
    ):
        # Single 8-row call: the op selects the fast 8-row down/up kernels
        # (VLLM_QWEN4EXP_HC_MIX_FAST=1); one norm+down+up launch, no chunking
        # and no cat. Only rows == 8 take this path; rows 1..7 (c1..c7) keep
        # the shipped path and chunking.
        chunk = 8
    if hidden_states.shape[0] <= chunk:
        return op(hidden_states, block, injection, norm, down, up, eps)
    if q8 is None and _hc_mix_out_enabled():
        # Out-param path (fp16 op only): chunks write in place, no torch.cat.
        rows_total = hidden_states.shape[0]
        out_hidden = hidden_states.new_empty(hidden_states.shape)
        out_block = hidden_states.new_empty((rows_total, 2560))
        out_injection = hidden_states.new_empty((rows_total, 4))
        for start in range(0, rows_total, chunk):
            rows = slice(start, start + chunk)
            op(
                hidden_states[rows],
                None if block is None else block[rows],
                None if injection is None else injection[rows],
                norm,
                down,
                up,
                eps,
                out_hidden[rows],
                out_block[rows],
                out_injection[rows],
            )
        if block is None:
            # No combine: the materialized state is the input itself (the
            # shipped path copied it through torch.cat to the same values).
            out_hidden = hidden_states
        return out_hidden, out_block, out_injection
    parts = []
    for start in range(0, hidden_states.shape[0], chunk):
        rows = slice(start, start + chunk)
        parts.append(
            op(
                hidden_states[rows],
                None if block is None else block[rows],
                None if injection is None else injection[rows],
                norm,
                down,
                up,
                eps,
            )
        )
    return tuple(torch.cat([p[i] for p in parts], dim=0) for i in range(3))


def _hc_two_stage_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The graph is compiled for a symbolic token count, so the choice between
    # the skinny decode kernels and the Triton chain has to be made here.
    if 1 <= residual.shape[0] <= max_tokens:
        return rocm_aiter_ops.hc_two_stage_combine_and_mix(
            residual=residual,
            block_output=block_output,
            injection=injection,
            norm_weight=norm_weight,
            w_down_inject_folded=w_down_inject_folded,
            w_up=w_up,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            eps=eps,
        )

    out, xn = _hc_combine_norm(
        residual, block_output, injection, norm_weight, eps, hc_count
    )
    down = rocm_unquantized_gemm_impl(xn, w_down_inject)
    lowrank = _hc_silu(down[:, :hc_lowrank], hc_count)
    gate = rocm_unquantized_gemm_impl(lowrank, w_up)
    block_input = _hc_gate_mix(xn, gate, hc_count)
    return out, block_input, down[:, hc_lowrank : hc_lowrank + hc_count]


def _hc_two_stage_combine_and_mix_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Both paths return the injection as a column slice of the down output,
    # and Inductor checks the real strides against these.
    n, dim = residual.shape
    down = residual.new_empty((n, w_down_inject.shape[0]))
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, dim // hc_count)),
        down[:, hc_lowrank : hc_lowrank + hc_count],
    )


direct_register_custom_op(
    op_name="qwen4_exp_hc_two_stage_combine_and_mix",
    op_func=_hc_two_stage_combine_and_mix,
    fake_impl=_hc_two_stage_combine_and_mix_fake,
)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    `use_combine=False` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    GEMM dispatch (e.g. the low-latency skinny GEMM) applies through the
    standard quant_method mechanism.
    """

    w_down_inject_folded: torch.Tensor

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        vllm_config = get_current_vllm_config_or_none()
        up_quant_config = None
        if (
            os.getenv("VLLM_QWEN4EXP_GGUF_HC_UP_QUANT", "0") == "1"
            and vllm_config is not None
            and vllm_config.quant_config is not None
            and vllm_config.quant_config.get_name() == "gguf"
        ):
            up_quant_config = vllm_config.quant_config
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=up_quant_config,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )

        # The two-stage skinny decode kernels need the norm affine folded into
        # the down+inject weight; process_weights_after_loading fills it.
        # Under VLLM_BATCH_INVARIANT this stays off, because the token-count
        # dispatch in the op would make outputs depend on batch size. The
        # kernels take only bf16 weights and activations.
        model_config = get_current_vllm_config().model_config
        act_dtype = config.params_dtype if model_config is None else model_config.dtype
        self.hc_two_stage_max_tokens = 0
        self._hc_q8_dropped = False
        if (
            use_combine
            and not envs.VLLM_BATCH_INVARIANT
            and config.params_dtype == act_dtype == torch.bfloat16
            and rocm_aiter_ops.is_hc_two_stage_enabled()
        ):
            down_rows = self.hc_lowrank + self.hc_count + self.pad_size
            self.hc_two_stage_max_tokens = rocm_aiter_ops.hc_two_stage_max_tokens(
                self.hyper_hidden_size, down_rows, self.hc_count, self.hc_lowrank
            )
            if self.hc_two_stage_max_tokens:
                self.register_buffer(
                    "w_down_inject_folded",
                    torch.empty(
                        down_rows, self.hyper_hidden_size, dtype=config.params_dtype
                    ),
                    persistent=False,
                )
                logger.info_once(
                    "Using AITER FlyDSL two-stage HC combine_and_mix for <= %d tokens.",
                    self.hc_two_stage_max_tokens,
                )
            else:
                logger.warning_once(
                    "AITER FlyDSL two-stage HC combine_and_mix does not support "
                    "hidden size %d with hc_count %d and hc_lowrank %d; using "
                    "the Triton kernels.",
                    self.hyper_hidden_size,
                    self.hc_count,
                    self.hc_lowrank,
                )

    # hc_norm.weight requires grad, so outside no_grad the fold would keep its
    # fp32 intermediates alive through the buffer's autograd graph.
    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        if self.hc_two_stage_max_tokens:
            w_down_inject = self.input_mix_weight_down_block_inject.weight
            assert isinstance(w_down_inject, torch.Tensor)
            self.w_down_inject_folded.copy_(
                rocm_aiter_ops.hc_fold_norm_weight(
                    w_down_inject, self.hc_norm.weight, self.hc_count
                )
            )
        self._pack_hc_q8()

    @torch.no_grad()
    def _pack_hc_q8(self) -> None:
        """Repack the loaded fp16 projections as their checkpoint Q8_0 blocks.

        The GGUF checkpoint already stores these projections Q8_0 and the
        loader expands them to fp16; the packed copy is what the fused decode
        op reads, halving the HC weight bytes without a second quantisation
        (the repack recovers the checkpoint codes exactly, see
        docs/gfx906-notes/42_hc_opt.md).
        """
        if not _hc_q8_enabled():
            return
        if not hasattr(torch.ops._rocm_C, "qwen4exp_hc_q8_pack"):
            return
        down_weight = self._hc_down_weight()
        up_weight = self.input_mix_weight_up.weight
        if (
            down_weight is None
            or up_weight is None
            or not down_weight.is_cuda
            or not up_weight.is_cuda
        ):
            return
        # The 12 alignment-pad rows are not checkpoint weights and are dropped.
        down_rows = min(self.hc_lowrank + self.hc_count, down_weight.shape[0])
        pack = torch.ops._rocm_C.qwen4exp_hc_q8_pack
        down_q8 = pack(down_weight[:down_rows])
        self.register_buffer("_hc_down_q8", down_q8, persistent=False)
        self.register_buffer("_hc_up_q8", pack(up_weight), persistent=False)
        if os.getenv("VLLM_QWEN4EXP_HC_Q8_DROP_FP16", "0") == "1":
            self._drop_hc_fp16()

    def _drop_hc_fp16(self) -> None:
        """Free the fp16 HC projections the packed copy replaces.

        Decode reads the packed weights; prefill dequantises them on demand in
        `_hc_project_down/_hc_project_up`, which costs one small dequant per
        module per prefill call and frees a replicated 1.2 GiB at TP8.
        """
        self._hc_q8_dropped = True
        if self.use_combine:
            self.input_mix_weight_down_block_inject.register_parameter("weight", None)
        else:
            self.input_mix_weight_down.register_parameter("weight", None)
        self.input_mix_weight_up.register_parameter("weight", None)
        torch.accelerator.empty_cache()

    def _hc_down_weight(self) -> torch.Tensor | None:
        if self.use_combine:
            return getattr(self.input_mix_weight_down_block_inject, "weight", None)
        return getattr(self.input_mix_weight_down, "weight", None)

    @property
    def _hc_q8(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        down = getattr(self, "_hc_down_q8", None)
        up = getattr(self, "_hc_up_q8", None)
        return None if down is None or up is None else (down, up)

    def _split_down_inject(
        self, down_and_injection: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sizes = [self.hc_lowrank, self.hc_count]
        if self._hc_q8_dropped:
            # No alignment-pad rows in the packed projection.
            lowrank, injection = down_and_injection.split(sizes, dim=-1)
            return lowrank, injection
        lowrank, injection, _ = down_and_injection.split(
            [*sizes, self.pad_size], dim=-1
        )
        return lowrank, injection

    def _hc_project_down(self, xn: torch.Tensor) -> torch.Tensor:
        if _hc_prefill_layout_enabled(xn.shape[0]) and not self._hc_q8_dropped:
            weight = self._hc_down_weight()
            if weight is not None:
                return torch.matmul(xn, weight.t().contiguous())
        if not self._hc_q8_dropped:
            if self.use_combine:
                return self.input_mix_weight_down_block_inject(xn)
            return self.input_mix_weight_down(xn)
        weight = torch.ops._rocm_C.qwen4exp_hc_q8_dequant(self._hc_down_q8)
        return xn @ weight.t()

    def _hc_project_up(self, lowrank: torch.Tensor) -> torch.Tensor:
        if not self._hc_q8_dropped:
            return self.input_mix_weight_up(lowrank)
        weight = torch.ops._rocm_C.qwen4exp_hc_q8_dequant(self._hc_up_q8)
        return lowrank @ weight.t()

    def _native_mix(
        self,
        hidden_states: torch.Tensor,
        block: torch.Tensor | None,
        injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        q8 = self._hc_q8
        down = None if q8 is not None else self._hc_down_weight()
        up = None if q8 is not None else self.input_mix_weight_up.weight
        out = _native_hc_mix(
            hidden_states,
            block,
            injection,
            self.hc_norm.weight,
            down,
            up,
            self.config.rms_norm_eps,
            q8,
        )
        return out if self.use_combine else (out[0], out[1], None)

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self._use_native_decode_mix(hidden_states):
            return self._native_mix(hidden_states, None, None)
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self.use_combine:
            # produce injection logits for combine
            lowrank, injection = self._split_down_inject(self._hc_project_down(xn))
        else:
            lowrank = self._hc_project_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self._hc_project_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm.
        """
        if self._use_native_decode_mix(hidden_states):
            return self._native_mix(
                hidden_states, prev_block_output, prev_injection
            )
        if (
            self.hc_two_stage_max_tokens
            # LoRA wraps the projections after __init__, and the op reads their
            # weights directly, which would skip the adapter's delta.
            and isinstance(self.input_mix_weight_up, ReplicatedLinear)
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
        ):
            return torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.input_mix_weight_down_block_inject.weight,
                self.w_down_inject_folded,
                self.input_mix_weight_up.weight,
                self.config.rms_norm_eps,
                self.hc_count,
                self.hc_lowrank,
                self.hc_two_stage_max_tokens,
            )

        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self.use_combine:
            # produce injection logits for combine
            lowrank, injection = self._split_down_inject(self._hc_project_down(xn))
        else:
            lowrank = self._hc_project_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self._hc_project_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    def _use_native_decode_mix(self, hidden_states: torch.Tensor) -> bool:
        q8 = self._hc_q8
        if q8 is not None:
            weights_ready = hasattr(torch.ops._rocm_C, "qwen4exp_hc_mix_q8")
        else:
            weights_ready = (
                self._hc_down_weight() is not None
                and getattr(self.input_mix_weight_up, "weight", None) is not None
                and hasattr(torch.ops._rocm_C, "qwen4exp_hc_mix")
            )
        if (
            os.getenv("VLLM_QWEN4EXP_NATIVE_HC_MIX", "1") != "1"
            or not (self.use_combine or _hc_final_native_enabled())
            or self.hc_count != 4
            or self.hc_lowrank != 320
            or hidden_states.ndim != 2
            or hidden_states.shape[0] < 1
            or hidden_states.shape[0] > _native_hc_mix_max_rows()
            or hidden_states.shape[1] != 10240
            or hidden_states.dtype != torch.float16
            or not hidden_states.is_cuda
            or not hidden_states.is_contiguous()
            or not weights_ready
        ):
            return False
        from vllm.platforms.rocm import on_gfx906

        return on_gfx906() and (
            not torch.cuda.is_current_stream_capturing()
            or (
                is_forward_context_available()
                and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            )
        )

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
