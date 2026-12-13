# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L0 (no GPU) checks for the Qwen4Exp QSA fused QKV+gate TP layout.

The checkpoint ships Q (with the sigmoid gate packed next to each query head)
followed by K and V, and ``QKVParallelLinear`` stacks them into one GGUF
projection.  Qwen4Exp QSA has 24 query heads, 2 KV heads and head_dim 256, so
at TP4 ``QKVParallelLinear`` replicates K/V (``num_kv_heads=1``,
``num_kv_head_replicas=2``).  Before the fix the GGUF loader sliced every
checkpoint shard as ``rows // tp_size``, keeping half a KV head per rank
(128 of 256 rows), which produced the 3328-row projection behind both the
fused-prepare shape assert and the non-fused ``split_with_sizes`` failure.

These tests construct the real ``QKVParallelLinear`` with a monkeypatched TP
world, feed row-tagged tensors through the real ``weight_loader`` and check
the per-rank layout, so they run on CPU:

    /opt/venv/bin/python -m pytest tests/gfx906/test_qsa_tp4_layout.py -v
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types

import pytest
import torch
from torch.nn.parameter import Parameter


def _install_amdsmi_probe_stub() -> None:
    """Resolve the ROCm platform without a GPU in this CPU-only L0 suite.

    ``vllm.platforms.rocm`` queries amdsmi at import time; the CPU test
    container has no amdsmi and its torch fallback initializes CUDA.  Only
    the arch probe is stubbed, and only when the real package is missing, so
    GPU runs are unaffected.
    """
    if importlib.util.find_spec("amdsmi") is not None:
        return
    stub = types.ModuleType("amdsmi")
    stub.AmdSmiException = type("AmdSmiException", (Exception,), {})

    class AmdSmiMemoryType:
        VRAM = 0

    stub.AmdSmiMemoryType = AmdSmiMemoryType
    stub.amdsmi_init = stub.amdsmi_shut_down = lambda: None
    stub.amdsmi_get_processor_handles = lambda: [object()]
    stub.amdsmi_get_gpu_asic_info = lambda handle: {
        "target_graphics_version": "gfx906"
    }
    def unavailable(*args, _name, **kwargs):
        raise RuntimeError(_name)

    for name in (
        "amdsmi_get_gpu_device_uuid",
        "amdsmi_get_gpu_memory_total",
        "amdsmi_topo_get_link_type",
        "amdsmi_topo_get_numa_node_number",
    ):
        setattr(
            stub, name, lambda *a, _name=name, **k: unavailable(*a, _name=_name, **k)
        )
    sys.modules["amdsmi"] = stub


_install_amdsmi_probe_stub()

HEAD_DIM = 256
GATE_ENV = "VLLM_GFX906_QSA_KV_REPLICATE"
TOTAL_Q_HEADS = 24
TOTAL_KV_HEADS = 2
# Q and its gate are interleaved per head: two head-sized slots per query head.
QG_ROWS = 2 * TOTAL_Q_HEADS * HEAD_DIM
KV_ROWS = TOTAL_KV_HEADS * HEAD_DIM
TP_SIZES = (1, 2, 4)


def _linear():
    return importlib.import_module("vllm.model_executor.layers.linear")


def _make_layer(tp_size: int, tp_rank: int, monkeypatch):
    linear = _linear()
    # Both modules bind the distributed helpers by name at import time.
    for module in (linear, importlib.import_module("vllm.model_executor.parameter")):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: tp_rank)
    return linear.QKVParallelLinear(
        2560,
        HEAD_DIM,
        2 * TOTAL_Q_HEADS,
        TOTAL_KV_HEADS,
        bias=False,
        prefix=f"test.qkv_proj.tp{tp_size}.{tp_rank}",
    )


def _make_gguf_param():
    from vllm.model_executor.utils import set_weight_attrs

    param = Parameter(torch.empty(0))
    set_weight_attrs(
        param,
        {
            "output_dim": 0,
            "is_gguf_weight": True,
            "data_container": [],
            "shard_id": [],
            "shard_id_map": {},
        },
    )
    return param


def _tagged(rows: int) -> torch.Tensor:
    """One row per output channel, tagged with its checkpoint row index."""
    return torch.arange(rows, dtype=torch.float32).unsqueeze(1).expand(rows, 4)


def _load_rank(tp_size: int, tp_rank: int, monkeypatch) -> dict[str, list[int]]:
    """Run the real GGUF weight loader for one rank; return shard row tags."""
    layer = _make_layer(tp_size, tp_rank, monkeypatch)
    param = _make_gguf_param()
    widths = {"q": QG_ROWS, "k": KV_ROWS, "v": KV_ROWS}
    for shard_id, rows in widths.items():
        layer.weight_loader(param, _tagged(rows), shard_id)
    shards = {
        shard_id: [int(row) for row in param.data_container[idx][:, 0]]
        for shard_id, idx in param.shard_id_map.items()
    }
    shards["_layer"] = layer  # type: ignore[assignment]
    return shards


def _attn_heads(tp_size: int) -> tuple[int, int]:
    num_heads = TOTAL_Q_HEADS // tp_size
    num_kv_heads = max(1, TOTAL_KV_HEADS // tp_size)
    return num_heads, num_kv_heads


def _kv_head(row: int) -> int:
    return row // HEAD_DIM


@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_local_shard_rows_sum_to_head_aligned_width(tp_size, monkeypatch):
    num_heads, num_kv_heads = _attn_heads(tp_size)
    expected_width = 2 * (num_heads + num_kv_heads) * HEAD_DIM
    monkeypatch.setenv(GATE_ENV, "1")
    for tp_rank in range(tp_size):
        shards = _load_rank(tp_size, tp_rank, monkeypatch)
        layer = shards.pop("_layer")
        rows = {name: len(tags) for name, tags in shards.items()}
        assert sum(rows.values()) == expected_width
        assert rows["q"] == 2 * num_heads * HEAD_DIM
        assert rows["k"] == rows["v"] == num_kv_heads * HEAD_DIM
        assert expected_width % HEAD_DIM == 0
        # The loader must fill exactly the parameter the layer declared for
        # this rank; a short K/V slice is what slipped through before.
        assert sum(rows.values()) == layer.output_size_per_partition


@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_q_and_gate_shards_are_complete_head_pairs(tp_size, monkeypatch):
    num_heads, _ = _attn_heads(tp_size)
    monkeypatch.setenv(GATE_ENV, "1")
    q_heads: list[int] = []
    gate_heads: list[int] = []
    for tp_rank in range(tp_size):
        tags = _load_rank(tp_size, tp_rank, monkeypatch)["q"]
        # Every rank owns whole (query, gate) head pairs.
        assert len(tags) == 2 * num_heads * HEAD_DIM
        for slot in range(2 * num_heads):
            head_rows = tags[slot * HEAD_DIM : (slot + 1) * HEAD_DIM]
            assert head_rows == list(
                range(head_rows[0], head_rows[0] + HEAD_DIM)
            ), "query/gate slot is not one contiguous checkpoint head"
        q_heads += [tags[2 * h * HEAD_DIM] // HEAD_DIM for h in range(num_heads)]
        gate_heads += [
            tags[(2 * h + 1) * HEAD_DIM] // HEAD_DIM for h in range(num_heads)
        ]
    # Across ranks: every checkpoint q/gate head appears exactly once, so the
    # concatenated q shards reproduce the original checkpoint rows.
    assert sorted(q_heads) == sorted(range(0, 2 * TOTAL_Q_HEADS, 2))
    assert sorted(gate_heads) == sorted(range(1, 2 * TOTAL_Q_HEADS, 2))
    assert len(q_heads) + len(gate_heads) == 2 * TOTAL_Q_HEADS


def test_kv_heads_are_replicated_whole_at_tp4(monkeypatch):
    monkeypatch.setenv(GATE_ENV, "1")
    replicas = 4 // TOTAL_KV_HEADS
    per_rank = []
    for tp_rank in range(4):
        shards = _load_rank(4, tp_rank, monkeypatch)
        per_rank.append((shards["k"], shards["v"]))
        for tags in (shards["k"], shards["v"]):
            assert len(tags) == HEAD_DIM
            assert {_kv_head(row) for row in tags} == {_kv_head(tags[0])}
            assert tags == list(range(tags[0], tags[0] + HEAD_DIM))
    # Each replica group of `replicas` adjacent ranks shares one KV head ...
    for group in range(TOTAL_KV_HEADS):
        group_shards = per_rank[group * replicas : (group + 1) * replicas]
        assert all(shard == group_shards[0] for shard in group_shards)
    # ... and the groups together cover both KV heads exactly once.
    assert {_kv_head(per_rank[group * replicas][0][0]) for group in range(2)} == {0, 1}
    k_union = sorted({row for tags, _ in per_rank for row in tags})
    v_union = sorted({row for _, tags in per_rank for row in tags})
    assert k_union == v_union == list(range(KV_ROWS))


@pytest.mark.parametrize("tp_size", (1, 2))
def test_kv_replicate_gate_is_noop_at_tp1_tp2(tp_size, monkeypatch):
    """KV replication only exists at TP>total_kv_heads; TP1/TP2 are untouched."""
    monkeypatch.setenv(GATE_ENV, "1")
    enabled = [_load_rank(tp_size, rank, monkeypatch) for rank in range(tp_size)]
    monkeypatch.setenv(GATE_ENV, "0")
    legacy = [_load_rank(tp_size, rank, monkeypatch) for rank in range(tp_size)]
    monkeypatch.delenv(GATE_ENV)
    default = [_load_rank(tp_size, rank, monkeypatch) for rank in range(tp_size)]
    for new, old, dflt in zip(enabled, legacy, default):
        assert new.pop("_layer")
        assert old.pop("_layer")
        assert dflt.pop("_layer")
        assert new == old == dflt


def test_legacy_even_split_reproduces_tp4_bug(monkeypatch):
    """The default and explicit-off paths keep the historical K/V slice."""
    for gate in (None, "0"):
        if gate is None:
            monkeypatch.delenv(GATE_ENV, raising=False)
        else:
            monkeypatch.setenv(GATE_ENV, gate)
        widths = set()
        for tp_rank in range(4):
            shards = _load_rank(4, tp_rank, monkeypatch)
            widths.add(len(shards["q"]) + len(shards["k"]) + len(shards["v"]))
            assert len(shards["k"]) == KV_ROWS // 4
        # 3072 (12 complete q/gate heads) + 128 + 128 = 3328 = 6.5 * 512: the
        # width both QSA failures were diagnosed from.
        assert widths == {3328}


def test_opt_in_replication_fixes_tp4_width(monkeypatch):
    monkeypatch.setenv(GATE_ENV, "1")
    for tp_rank in range(4):
        shards = _load_rank(4, tp_rank, monkeypatch)
        assert len(shards["q"]) + len(shards["k"]) + len(shards["v"]) == 3584
        assert len(shards["k"]) == HEAD_DIM


@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_prepare_derived_q_heads_match_attention(tp_size):
    from vllm.models.qwen4_exp.amd.ops.qsa_prepare import derive_main_q_heads

    num_heads, num_kv_heads = _attn_heads(tp_size)
    local_width = 2 * (num_heads + num_kv_heads) * HEAD_DIM
    assert derive_main_q_heads(local_width, HEAD_DIM, num_kv_heads) == num_heads


def test_prepare_rejects_half_head_kv_width():
    from vllm.models.qwen4_exp.amd.ops.qsa_prepare import derive_main_q_heads

    # 3328 rows is not 2 * head_dim aligned (6.5 * 512), so the old silent
    # floor (5 query heads vs the layer's 6) now fails loudly.
    with pytest.raises(ValueError, match="aligned"):
        derive_main_q_heads(3328, HEAD_DIM, 1)
