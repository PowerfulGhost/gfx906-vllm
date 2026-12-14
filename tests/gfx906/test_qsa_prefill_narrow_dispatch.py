# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L0 (no GPU) checks for the gfx906 QSA prefill narrow-tile dispatch.

`VLLM_GFX906_QSA_PREFILL_NARROW=1` (default off) routes gfx906 fp16 prefill
shapes whose head group the existing gs=8/12 rules do not cover onto the
narrow block_n=16 tile:

    TP8: 24 q heads / 1 kv head per rank  -> group_size 3, 4-row tile, 1 warp
    TP4:  6 q heads / 1 kv head per rank  -> group_size 6, 8-row tile, 2 warps

TP2/TP1 (group_size 12) and group_size 8 already have their own gfx906 rules
and must keep them, and decode-sized grids (base_programs <= 512) must keep
their per-row-count profiles:

    /opt/venv/bin/python -m pytest \
        tests/gfx906/test_qsa_prefill_narrow_dispatch.py -v
"""

from __future__ import annotations

import pytest

from vllm.models.qwen4_exp.amd.ops import qsa as qsa_ops


def test_narrow_tile_covers_tp8_and_tp4_prefill() -> None:
    # TP8 prefill: 4096 rows * 1 kv head, 4-row query tile -> 16-col, 1 warp.
    assert qsa_ops._qsa_prefill_narrow_tile(4096, 3, 4) == (16, 1)
    # TP4 prefill: 4096 rows * 1 kv head, 8-row query tile -> 16-col, 2 warps.
    assert qsa_ops._qsa_prefill_narrow_tile(4096, 6, 8) == (16, 2)
    # Larger prefills keep the same tile.
    assert qsa_ops._qsa_prefill_narrow_tile(8192, 3, 4) == (16, 1)
    assert qsa_ops._qsa_prefill_narrow_tile(8192, 6, 8) == (16, 2)


@pytest.mark.parametrize("group_size,block_m", [(8, 8), (12, 16)])
def test_narrow_tile_leaves_existing_gfx906_rules_alone(
    group_size: int, block_m: int
) -> None:
    # gs=8 and gs=12 already narrow block_n in their own branches.
    assert qsa_ops._qsa_prefill_narrow_tile(4096, group_size, block_m) is None
    assert qsa_ops._qsa_prefill_narrow_tile(1, group_size, block_m) is None


@pytest.mark.parametrize("base_programs", [1, 2, 4, 8, 32, 256, 512])
def test_narrow_tile_does_not_touch_decode_or_small_prefill(base_programs: int) -> None:
    # TP8/TP4 decode grids are <= 8 programs; <=512 also covers 512-token
    # prompts, which keep their existing split profile.
    assert qsa_ops._qsa_prefill_narrow_tile(base_programs, 3, 4) is None
    assert qsa_ops._qsa_prefill_narrow_tile(base_programs, 6, 8) is None
