# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp low-latency GEMM hook for AMD ROCm."""

import os

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.platforms.rocm import on_gfx906
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


def _hc_gemv_uses_wide(num_m: int) -> bool:
    """Whether the wide (single K row) kernel handles this row count.

    `_hc_gemv_kernel` builds its token axis with ``tl.arange(0, NUM_M)``, and
    Triton requires a power of two there, so a 3-row batch (e.g. four
    concurrent sequences completing one at a time) would fail to compile. Any
    count other than 1/2/4 is routed to the wide kernel, which iterates the
    token axis with ``tl.static_range`` and accepts any count.
    """
    return num_m not in (1, 2, 4)


# Per-shape CTA width.  The 2560x768 GDN out projection is a narrow-K, tall
# output GEMV: one warp keeps 24 weights per lane and drops the cross-warp
# reduction from the 5..8-row wide kernel (M=8: 43.5 -> 15.7 us/call).
_THIN_GEMV_WARPS = {(2560, 768): 1}


def _thin_gemv_ladder(rows: int, k: int, wide: bool) -> tuple[int, int]:
    """(BLOCK_K, num_warps) for a CTA-per-output-row GEMV.

    The K block is capped so the weight row is streamed in slices instead of
    being materialised whole: at K=10240 the next power of two is 16384, which
    both wastes 37% of the load and puts the row in registers. Fewer warps per
    program leave more independent rows resident per CU when the output is
    narrow.
    """
    # `_hc_gemv_wide_kernel` keeps one K-sized row in registers, so it needs the
    # whole row; the blocked kernel trades that for a streaming K loop.
    block_k = triton.next_power_of_2(k) if wide else min(1024, triton.next_power_of_2(k))
    warps_env = os.getenv("VLLM_QWEN4EXP_THIN_GEMV_WARPS")
    if warps_env:
        num_warps = max(1, int(warps_env))
    elif (rows, k) in _THIN_GEMV_WARPS:
        num_warps = _THIN_GEMV_WARPS[(rows, k)]
    elif rows >= 2048:
        num_warps = 4
    elif rows >= 512:
        num_warps = 2
    else:
        num_warps = 1
    return block_k, num_warps


@triton.jit
def _hc_gemv_wide_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    stride_x_row,
    stride_w_row,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_M: tl.constexpr,
):
    """One K-sized weight slice in registers, reused by every token row.

    Best for more than four rows: the whole row is loaded once, which is what
    keeps 5..16-row verify batches from re-reading the matrix per token.
    """
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    weight = tl.load(weight_ptr + row * stride_w_row + offsets, offsets < K, other=0)
    for token in tl.static_range(NUM_M):
        x = tl.load(x_ptr + token * stride_x_row + offsets, offsets < K, other=0)
        value = tl.sum(x.to(tl.float32) * weight.to(tl.float32), axis=0)
        tl.store(out_ptr + token * N + row, value)


@triton.jit
def _hc_gemv_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    stride_x_row,
    stride_w_row,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_M: tl.constexpr,
    NUM_K_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    tokens = tl.arange(0, NUM_M)
    # A CTA per output row exposes all HC rows to the GPU, and the weight row
    # is loaded once and dotted with every token row, so verify-style batches
    # (2-4 rows) don't re-read the matrix per token. Accumulation is
    # FP32, including the multiplication, before the final FP16 rounding.
    acc = tl.zeros((NUM_M, BLOCK_K), dtype=tl.float32)
    for block in tl.static_range(NUM_K_BLOCKS):
        cols = block * BLOCK_K + offsets
        mask = cols < K
        weight = tl.load(weight_ptr + row * stride_w_row + cols, mask, other=0)
        act = tl.load(
            x_ptr + tokens[:, None] * stride_x_row + cols[None, :],
            mask[None, :],
            other=0,
        )
        acc += act.to(tl.float32) * weight.to(tl.float32)[None, :]
    tl.store(out_ptr + tokens * N + row, tl.sum(acc, axis=1))


def _hc_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    rows, k = weight.shape[0], weight.shape[1]
    num_m = x.shape[0]
    wide = _hc_gemv_uses_wide(num_m)
    block_k, num_warps = _thin_gemv_ladder(rows, k, wide)
    out = x.new_empty((num_m, rows))
    common = dict(
        N=rows,
        K=k,
        NUM_M=num_m,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if not wide:
        _hc_gemv_kernel[(rows,)](
            x,
            weight,
            out,
            x.stride(0),
            weight.stride(0),
            NUM_K_BLOCKS=triton.cdiv(k, block_k),
            **common,
        )
    else:
        _hc_gemv_wide_kernel[(rows,)](
            x, weight, out, x.stride(0), weight.stride(0), **common
        )
    return out


def _hc_gemv_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen4_exp_gemv_gfx906",
    op_func=_hc_gemv,
    fake_impl=_hc_gemv_fake,
)


def _thin_gemv_module_enabled() -> bool:
    return os.getenv("VLLM_QWEN4EXP_THIN_GEMV", "1") == "1"


# (rows, K) of the FP16 projections whose reference path is a plain GEMM even at
# one to sixteen rows. The row-cap GEMV only needs each weight row once, so it
# replaces the launch as soon as the weight is resident in FP16.
_THIN_GEMV_SHAPES = frozenset(
    {
        (336, 10240),  # HC down + block injection, merged
        (320, 10240),  # HC down, split form
        (10240, 320),  # HC up + gate mix
        (4, 10240),  # HC block injection, split form
        (512, 2560),  # router gate
    }
)


class Qwen4ExpHCGemvMethod(UnquantizedLinearMethod):
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight
        if (
            not envs.VLLM_BATCH_INVARIANT
            and bias is None
            and x.ndim == 2
            and 1 <= x.shape[0] <= 16
            and x.is_cuda
            and x.device == weight.device
            and x.dtype == weight.dtype == torch.float16
            and x.shape[1] == weight.shape[1]
            and (
                8192 < weight.shape[1] <= 16384
                or (weight.shape[0] == 1 and 0 < weight.shape[1] <= 8192)
                or (
                    _thin_gemv_module_enabled()
                    and (weight.shape[0], weight.shape[1]) in _THIN_GEMV_SHAPES
                )
            )
            and x.stride(1) == weight.stride(1) == 1
        ):
            if not torch.compiler.is_compiling():
                return _hc_gemv(x, weight)
            return torch.ops.vllm.qwen4_exp_gemv_gfx906(x, weight)
        return super().apply(layer, x, bias)


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    """Use reduction GEMVs for gfx906 FP16 HC and scalar expert gates."""
    if not on_gfx906() or dtype != torch.float16:
        return
    config = get_current_vllm_config_or_none()
    if config is not None and config.kernel_config.linear_backend != "auto":
        return
    for name, child in module.named_modules():
        if not (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        ):
            continue
        weight = child.weight
        if weight.ndim != 2:
            continue
        hc_projection = (
            envs.VLLM_QWEN4EXP_HC_GEMV
            and name.endswith(
                ("input_mix_weight_down", "input_mix_weight_down_block_inject")
            )
            and 8192 < weight.shape[1] <= 16384
        )
        thin_projection = (
            _thin_gemv_module_enabled()
            and name.endswith(("input_mix_weight_up", "mlp.gate"))
            and (weight.shape[0], weight.shape[1]) in _THIN_GEMV_SHAPES
            and weight.dtype == torch.float16
        )
        scalar_gate = (
            envs.VLLM_QWEN4EXP_SHARED_EXPERT_GATE_GEMV
            and name.endswith("shared_expert_gate")
            and weight.shape[0] == 1
            and 0 < weight.shape[1] <= 8192
        )
        if hc_projection or thin_projection or scalar_gate:
            child.quant_method = Qwen4ExpHCGemvMethod()
