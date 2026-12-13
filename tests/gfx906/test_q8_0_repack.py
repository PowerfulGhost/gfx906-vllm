# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exactness of the gfx906 Q8_0 two-plane repack (host only, no GPU).

    /opt/venv/bin/python -m pytest tests/gfx906/test_q8_0_repack.py -v
    /opt/venv/bin/python tests/gfx906/test_q8_0_repack.py --report
"""

from __future__ import annotations

import sys

import pytest
import torch

from vllm.model_executor.layers.quantization.gguf_q8_0_repack import (
    Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_VALUES,
    q8_0_repack_geometry,
    repack_q8_0_experts,
    repack_q8_0_weight,
    unrepack_q8_0_weight,
)

# Column widths of the real model: dense projections, expert FFN, lm_head.
REAL_COLS = (2560, 640, 3072, 6144, 1280, 10240, 2048)


def _canonical(rows: int, col: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q = torch.randint(
        0, 256, (rows, col // Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES), dtype=torch.uint8,
        generator=gen,
    )
    return q


def test_geometry():
    for col in REAL_COLS:
        qs_stride, n_blocks, row_bytes = q8_0_repack_geometry(col)
        assert n_blocks == col // 32
        # The de-alias bump only fires where it cannot break uint4 alignment.
        assert qs_stride == col + (16 if col % 128 == 0 else 0)
        assert qs_stride % 16 == 0
        assert row_bytes == qs_stride + 2 * n_blocks
        # Canonical bytes per row is 34/32 of the payload; the repack adds at
        # most the 16-byte de-alias pad.
        assert row_bytes - col // 32 * Q8_0_BLOCK_BYTES in (0, 16)


@pytest.mark.parametrize("col", REAL_COLS)
@pytest.mark.parametrize("rows", [1, 7, 64, 129])
def test_round_trip_bit_exact(col: int, rows: int):
    src = _canonical(rows, col)
    packed = repack_q8_0_weight(src, col)
    assert packed.dtype == torch.uint8
    assert packed.shape == (rows, q8_0_repack_geometry(col)[2])
    back = unrepack_q8_0_weight(packed, col)
    assert torch.equal(back, src)


@pytest.mark.parametrize("col", REAL_COLS)
def test_layout_planes(col: int):
    """The qs plane is byte-identical to the canonical block payload and the
    scale plane holds each block's f16 scale at row * n_blocks + block."""
    rows = 33
    src = _canonical(rows, col, seed=7)
    packed = repack_q8_0_weight(src, col)
    qs_stride, n_blocks, _ = q8_0_repack_geometry(col)
    flat = packed.reshape(-1)
    src_blocks = src.view(rows, n_blocks, Q8_0_BLOCK_BYTES)
    qs_plane = flat[: rows * qs_stride].as_strided(
        (rows, n_blocks, 32), (qs_stride, 32, 1)
    )
    d_plane = flat[rows * qs_stride :].view(rows, n_blocks, 2)
    assert torch.equal(qs_plane, src_blocks[:, :, 2:])
    assert torch.equal(d_plane, src_blocks[:, :, :2])
    # Padding bytes are zeroed, so a repacked tensor has no uninitialised hole.
    pad = flat[: rows * qs_stride].as_strided(
        (rows, qs_stride - col), (qs_stride, 1), storage_offset=col
    )
    assert not pad.any()


def test_expert_tensor_is_per_expert_two_plane():
    """Each expert gets its own self-contained two-plane block, so the kernel can
    walk experts with a constant expert stride: a block's scale-plane offset
    depends on its own row count, not on the whole tensor's."""
    experts, rows, col = 5, 17, 640
    src = _canonical(experts * rows, col, seed=3).view(experts, rows, -1)
    packed = repack_q8_0_experts(src, col)
    qs_stride, n_blocks, row_bytes = q8_0_repack_geometry(col)
    assert packed.shape == (experts, rows * row_bytes)
    expert_stride = rows * row_bytes
    flat = packed.reshape(-1)
    for e in range(experts):
        block = flat[e * expert_stride : (e + 1) * expert_stride]
        assert torch.equal(block, repack_q8_0_weight(src[e], col).reshape(-1))
        d_view = flat.as_strided(
            (rows, n_blocks, 2),
            (n_blocks * 2, 2, 1),
            storage_offset=e * expert_stride + rows * qs_stride,
        )
        assert torch.equal(d_view, src[e].view(rows, n_blocks, 34)[:, :, :2])


def test_one_expert_matches_dense():
    """A one-expert 3-D tensor packs to the same bytes as its 2-D form."""
    col = 2560
    src = _canonical(9, col)
    assert torch.equal(
        repack_q8_0_experts(src.view(1, 9, -1), col)[0].reshape(9, -1),
        repack_q8_0_weight(src, col),
    )


def _report() -> int:
    worst = 0
    for col in REAL_COLS:
        for rows in (1, 7, 64, 129, 1024):
            src = _canonical(rows, col, seed=rows + col)
            packed = repack_q8_0_weight(src, col)
            ok = torch.equal(unrepack_q8_0_weight(packed, col), src)
            worst += 0 if ok else 1
            print(
                f"col={col:6d} rows={rows:5d} canonical={src.numel():9d} B "
                f"packed={packed.numel():9d} B "
                f"(+{100.0 * (packed.numel() / src.numel() - 1):.3f}%) "
                f"round_trip={'bit-exact' if ok else 'MISMATCH'}"
            )
    print(f"\nmismatches: {worst}")
    return 1 if worst else 0


if __name__ == "__main__":
    sys.exit(_report() if "--report" in sys.argv else pytest.main([__file__, "-v"]))
