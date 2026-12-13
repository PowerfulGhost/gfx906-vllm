# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx906 two-plane repack for Q8_0 GGUF weights.

Canonical ``block_q8_0`` rows (34 B per 32 values: an f16 scale followed by 32
int8 quanta) are permuted into two planes per matrix:

* a ``qs`` plane with one row per output row at ``qs_stride`` bytes, where
  ``qs_stride = col`` bumped by 16 whenever ``col % 128 == 0`` so that
  successive rows do not start on the same memory channel;
* an f16 scale plane after the whole ``qs`` plane, holding the scale of
  ``(row, block)`` at ``row * n_blocks + block`` so that a row's scales are
  adjacent.

The permutation moves bytes only: no value, scale or rounding changes. The
layout matches ``csrc/quantization/gguf/mmq_mi50.cuh``.

An expert tensor is packed as one such two-plane block per expert and
concatenated, because the scale plane offset of a block depends on its own row
count; a kernel then walks experts with a constant ``expert_stride``.
"""

from __future__ import annotations

import torch

Q8_0_BLOCK_VALUES = 32
Q8_0_BLOCK_BYTES = 34
_DEALIAS_BYTES = 16


def q8_0_repack_geometry(col: int) -> tuple[int, int, int]:
    """Return ``(qs_stride, n_blocks, row_bytes)`` of a repacked ``col``-wide row."""
    if col <= 0 or col % Q8_0_BLOCK_VALUES:
        raise ValueError(f"col must be a positive multiple of 32, got {col}")
    n_blocks = col // Q8_0_BLOCK_VALUES
    qs_stride = col + (_DEALIAS_BYTES if col % 128 == 0 else 0)
    return qs_stride, n_blocks, qs_stride + n_blocks * 2


def _shape_of(qweight: torch.Tensor, col: int) -> tuple[int, int]:
    """``(experts, rows_per_expert)`` of a canonical ``[..., col // 32 * 34]`` tensor."""
    n_blocks = col // Q8_0_BLOCK_VALUES
    if qweight.shape[-1] != n_blocks * Q8_0_BLOCK_BYTES:
        raise ValueError(
            f"expected a last dim of {n_blocks * Q8_0_BLOCK_BYTES} bytes for "
            f"col={col}, got {qweight.shape[-1]}"
        )
    experts = 1 if qweight.dim() == 2 else qweight.shape[0]
    return experts, qweight.numel() // (experts * n_blocks * Q8_0_BLOCK_BYTES)


def _repack(qweight: torch.Tensor, col: int) -> torch.Tensor:
    qs_stride, n_blocks, row_bytes = q8_0_repack_geometry(col)
    experts, rows = _shape_of(qweight, col)
    src = qweight.reshape(experts, rows, n_blocks, Q8_0_BLOCK_BYTES)
    expert_stride = rows * row_bytes
    out = torch.zeros(
        experts * expert_stride, dtype=torch.uint8, device=qweight.device
    )
    out.as_strided(
        (experts, rows, n_blocks, Q8_0_BLOCK_VALUES),
        (expert_stride, qs_stride, Q8_0_BLOCK_VALUES, 1),
    ).copy_(src[..., 2:])
    out.as_strided(
        (experts, rows, n_blocks, 2),
        (expert_stride, n_blocks * 2, 2, 1),
        storage_offset=rows * qs_stride,
    ).copy_(src[..., :2])
    return out.view(experts, expert_stride)


def _unrepack(packed: torch.Tensor, col: int) -> torch.Tensor:
    qs_stride, n_blocks, row_bytes = q8_0_repack_geometry(col)
    experts = packed.shape[0]
    rows = packed.shape[1] // row_bytes
    expert_stride = rows * row_bytes
    flat = packed.reshape(-1)
    out = torch.empty(
        experts, rows, n_blocks, Q8_0_BLOCK_BYTES,
        dtype=torch.uint8, device=packed.device,
    )
    out[..., 2:] = flat.as_strided(
        (experts, rows, n_blocks, Q8_0_BLOCK_VALUES),
        (expert_stride, qs_stride, Q8_0_BLOCK_VALUES, 1),
    )
    out[..., :2] = flat.as_strided(
        (experts, rows, n_blocks, 2),
        (expert_stride, n_blocks * 2, 2, 1),
        storage_offset=rows * qs_stride,
    )
    return out.reshape(experts, rows * n_blocks * Q8_0_BLOCK_BYTES)


def repack_q8_0_weight(qweight: torch.Tensor, col: int) -> torch.Tensor:
    """Permute a dense canonical Q8_0 weight ``[rows, col // 32 * 34]``."""
    if qweight.dim() != 2:
        raise ValueError(f"expected a 2-D weight, got {tuple(qweight.shape)}")
    rows = qweight.shape[0]
    return _repack(qweight, col).reshape(rows, -1)


def repack_q8_0_experts(qweight: torch.Tensor, col: int) -> torch.Tensor:
    """Permute an expert tensor ``[experts, rows, col // 32 * 34]``.

    Returns ``[experts, rows * row_bytes]``: one self-contained two-plane block
    per expert, which is the ``expert_stride`` the kernel indexes with.
    """
    if qweight.dim() != 3:
        raise ValueError(f"expected a 3-D expert weight, got {tuple(qweight.shape)}")
    return _repack(qweight, col)


def unrepack_q8_0_weight(packed: torch.Tensor, col: int) -> torch.Tensor:
    """Inverse of the dense repack (round-trip test aid)."""
    rows = packed.shape[0] if packed.dim() == 2 else 1
    return _unrepack(packed.reshape(1, -1), col).reshape(rows, -1)
