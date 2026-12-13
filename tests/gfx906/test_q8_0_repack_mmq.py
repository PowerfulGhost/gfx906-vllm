# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q8_0 repacked-weight prefill GEMM: correctness against the canonical path.

    HSA_TOOLS_LIB=1 /opt/venv/bin/python -m pytest \
        tests/gfx906/test_q8_0_repack_mmq.py -v --noconftest

Three independent checks per shape:

* the GPU repack is byte-identical to the host reference layout
  (``gguf_q8_0_repack.py``), so the kernel and the reference cannot drift;
* the repacked GEMM matches ``ggml_dequantize`` + an fp32 matmul (max abs error
  normalised by the reference's largest magnitude, and the relative 2-norm);
* the repacked GEMM matches the tree's canonical Q8_0 MMQ, which consumes the
  same quantised weights and the same quantised activations, so this isolates
  the new kernel from the quantisation both paths share.
"""

from __future__ import annotations

import pytest
import torch

from vllm.model_executor.layers.quantization.gguf_q8_0_repack import (
    q8_0_repack_geometry,
    repack_q8_0_weight,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs the gfx906 GPU container"
)

Q8_0 = 8  # ggml type id of Q8_0
# (M, N, K) of the real model's Q8_0 projections: attention/GDN, expert gate/up,
# expert down, lm_head, plus the aggregate prefill shape.
MODEL_SHAPES = (
    (512, 6144, 2560),
    (512, 2560, 6144),
    (2048, 1280, 2560),
    (2048, 2560, 640),
    (512, 248320, 2560),
    (4096, 2560, 2560),
)
TP_SHAPES = tuple((m, n // 2, k // 2) for m, n, k in MODEL_SHAPES[:4])


def quantize_q8_0_weight(w: torch.Tensor) -> torch.Tensor:
    """Canonical ``block_q8_0`` bytes, shape ``[N, K // 32 * 34]``."""
    rows, k = w.shape
    blk = w.reshape(rows, k // 32, 32)
    d = blk.abs().amax(-1, keepdim=True) / 127.0
    q = torch.round(blk / d.clamp_min(1e-30)).clamp(-127, 127).to(torch.int8)
    out = torch.empty(rows, k // 32, 34, dtype=torch.uint8, device=w.device)
    out[..., :2] = d.squeeze(-1).to(torch.float16).view(torch.uint8).view(rows, -1, 2)
    out[..., 2:] = q.view(torch.uint8)
    return out.reshape(rows, -1)


def dequantize_q8_0_weight(qw: torch.Tensor, k: int) -> torch.Tensor:
    rows = qw.shape[0]
    blk = qw.view(rows, k // 32, 34)
    d = blk[..., :2].contiguous().view(torch.float16).view(rows, -1, 1).float()
    q = blk[..., 2:].contiguous().view(torch.int8).float()
    return (q * d).reshape(rows, k)


def _make(m: int, n: int, k: int, seed: int, device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(n, k, generator=gen) * 0.05
    x = torch.randn(m, k, generator=gen)
    return (
        quantize_q8_0_weight(w).to(device),
        x.to(torch.float16).to(device),
        dequantize_q8_0_weight(quantize_q8_0_weight(w), k).to(device),
    )


def quantize_q8_1_activation(x: torch.Tensor) -> torch.Tensor:
    """The values the kernel's int8 activation blocks decode to.

    The 2e-3 gate is about kernel arithmetic, so the reference must consume the
    same int8 activations; comparing against the exact input would measure the
    per-32-value activation quantisation (~5e-3), which every Q8_0 dp4a kernel
    has, the canonical one included.
    """
    rows, k = x.shape
    blk = x.float().reshape(rows, k // 32, 32)
    d = blk.abs().amax(-1, keepdim=True) / 127.0
    q = torch.round(blk / d.clamp_min(1e-30)).clamp(-127, 127)
    return (q * d).reshape(rows, k)


def _errors(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    got, ref = got.float(), ref.float()
    return (
        ((got - ref).abs().max() / ref.abs().max()).item(),
        ((got - ref).norm() / ref.norm()).item(),
    )


@pytest.mark.parametrize("m,n,k", MODEL_SHAPES + TP_SHAPES)
def test_repacked_gemm_matches_canonical_and_dequant(m: int, n: int, k: int):
    qw, x, w_ref = _make(m, n, k, seed=m + n + k, device="cuda")
    packed = torch.ops._C.ggml_repack_q8_0_two_plane(qw, k)
    rows, row_bytes = packed.shape
    assert (rows, row_bytes) == (n, q8_0_repack_geometry(k)[2])
    # The kernel and the host reference must agree byte for byte.
    assert torch.equal(packed.cpu(), repack_q8_0_weight(qw.cpu(), k))

    # Below the measured K crossover the repacked kernel loses, so the engine
    # dispatches those shapes with the canonical tensor; mirror that here
    # instead of handing a packed buffer to a kernel that would read it as
    # canonical (the layout is 34-byte-block-incompatible).
    use_repacked = k >= 1024
    got = torch.ops._C.ggml_mul_mat_a8(packed if use_repacked else qw, x, Q8_0, n)
    canon = torch.ops._C.ggml_mul_mat_a8(qw, x, Q8_0, n)
    ref = quantize_q8_1_activation(x) @ w_ref.T
    assert not torch.isnan(got).any()

    max_rel_ref, rms_rel_ref = _errors(got, ref)
    max_rel_canon, rms_rel_canon = _errors(got, canon)
    print(
        f"M={m:5d} N={n:6d} K={k:5d} "
        f"| max|d|/max|ref| {max_rel_ref:.2e} rms {rms_rel_ref:.2e} "
        f"(vs dequant weights x quantised activations, "
        f"{'repacked' if use_repacked else 'canonical below the K crossover'})"
        f" | vs canonical MMQ max {max_rel_canon:.2e} rms {rms_rel_canon:.2e}"
    )
    # Against the canonical path both sides see identical quantised inputs, so
    # only the accumulation order differs.
    assert rms_rel_canon < 2e-3, (
        f"repacked GEMM differs from canonical MMQ: rms {rms_rel_canon:.3e}"
    )
    assert max_rel_canon < 2e-3
    assert rms_rel_ref < 2e-3
    assert max_rel_ref < 2e-3
    # Information: against the exact (unquantised) inputs the error is the
    # activation quantisation both Q8_0 paths share.
    exact = x.float() @ w_ref.T
    _, rms_exact = _errors(got, exact)
    assert rms_exact < 2e-2


@pytest.mark.parametrize("m,n,k", [(1, 2560, 2560), (127, 640, 2560), (129, 2560, 640)])
def test_edge_tile_shapes(m: int, n: int, k: int):
    """Shapes that do not fill a 64-row x 128-token tile exercise the bounds
    checks; the result must still match the canonical kernel."""
    qw, x, _ = _make(m, n, k, seed=m + n, device="cuda")
    packed = torch.ops._C.ggml_repack_q8_0_two_plane(qw, k)
    # Below the measured K crossover the repacked kernel loses, so the engine
    # dispatches those shapes with the canonical tensor; mirror that here
    # instead of handing a packed buffer to a kernel that would read it as
    # canonical (the layout is 34-byte-block-incompatible).
    use_repacked = k >= 1024
    got = torch.ops._C.ggml_mul_mat_a8(packed if use_repacked else qw, x, Q8_0, n)
    canon = torch.ops._C.ggml_mul_mat_a8(qw, x, Q8_0, n)
    assert not torch.isnan(got).any()
    _, rms = _errors(got, canon)
    assert rms < 2e-3, f"M={m} N={n} K={k}: rms {rms:.3e}"


def test_expert_tensor_layout():
    """An expert tensor packs to per-expert blocks of ``rows * row_bytes``."""
    experts, rows, col = 4, 1280, 2560
    gen = torch.Generator(device="cpu").manual_seed(11)
    w = torch.randn(experts, rows, col, generator=gen) * 0.05
    qw = torch.stack([quantize_q8_0_weight(w[e]) for e in range(experts)]).cuda()
    packed = torch.ops._C.ggml_repack_q8_0_two_plane(qw, col)
    row_bytes = q8_0_repack_geometry(col)[2]
    assert packed.shape == (experts, rows * row_bytes)
    for e in range(experts):
        host = repack_q8_0_weight(qw[e].cpu(), col)
        assert torch.equal(packed[e].reshape(rows, row_bytes).cpu(), host)
