# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch rules for the gfx906 HC GEMV (host only, no GPU).

Motivation: a batch of 3 rows used to be routed to `_hc_gemv_kernel`, whose
token axis is `tl.arange(0, NUM_M)`. Triton requires that range to be a power
of two, so the first 3-row call (e.g. four concurrent sequences, one
finishing) raised `CompilationError` and took the EngineCore down. Any count
other than 1/2/4 must take the wide kernel, and the wide kernel needs the whole
K row because it loads a single K-sized slice.

`vllm.triton_utils.triton` is a placeholder in a CPU-only test process, so the
block-size tests stub its one call (`next_power_of_2`) instead of initialising a
GPU.
"""

import pytest

from vllm.models.qwen4_exp.amd import low_latency_gemm as llg
from vllm.utils.math_utils import next_power_of_2


class _TritonStub:
    """Only what `_thin_gemv_ladder` uses from Triton."""

    next_power_of_2 = staticmethod(next_power_of_2)


@pytest.mark.parametrize("num_m", range(1, 10))
def test_dispatch_never_feeds_a_non_power_of_two_row_count_to_the_blocked_kernel(
    num_m: int,
):
    # _hc_gemv_kernel uses tl.arange(0, NUM_M); 3, 5, 6, 7, ... must be wide.
    assert llg._hc_gemv_uses_wide(num_m) == (num_m not in (1, 2, 4))


@pytest.mark.parametrize("num_m", (1, 2, 4))
def test_power_of_two_row_counts_keep_the_blocked_kernel(num_m: int):
    # The blocked kernel streams K and is the fast path for decode/verify.
    assert not llg._hc_gemv_uses_wide(num_m)


@pytest.mark.parametrize("k", (2048, 10240, 16384))
def test_wide_kernel_gets_the_whole_k_block(k: int, monkeypatch):
    # The wide kernel loads one K-sized slice; a capped BLOCK_K would compute
    # a partial dot product without any error.
    monkeypatch.setattr(llg, "triton", _TritonStub)
    block_k, _ = llg._thin_gemv_ladder(10240, k, True)
    assert block_k == next_power_of_2(k)


@pytest.mark.parametrize("k", (2048, 10240, 16384))
def test_blocked_kernel_streams_k(k: int, monkeypatch):
    monkeypatch.setattr(llg, "triton", _TritonStub)
    block_k, _ = llg._thin_gemv_ladder(10240, k, False)
    assert block_k == min(1024, next_power_of_2(k))
