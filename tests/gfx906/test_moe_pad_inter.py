# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L0 (no GPU) checks for the block-aligned GGUF MoE expert layout.

Qwen3.8-Flash-Next ships ``ffn_{gate,up,down}_exps`` as Q8_0 with
``intermediate_size = 640``, so one expert weight row is ``640 / 32 * 34 =
680`` bytes: twenty self-contained 34-byte quantization blocks.  The routed
experts shard the intermediate axis, so at TP8 a rank keeps ``640 / 8 = 80``
values -- 2.5 blocks -- and the 85-byte slice is not a legal GGUF row.  The
fork's kernels derive K from the activation width, so they silently read 64 of
that rank's 80 columns (``85 // 34 * 32``).

``VLLM_GFX906_MOE_PAD_INTER`` pads the per-rank width to whole blocks (80 ->
96, global 640 -> 768), gives every rank a block-aligned slice of the
checkpoint and zero-fills the tail.  These tests build the real
``RoutedExperts``/``GGUFMoEMethod`` and drive the real GGUF weight loader with
real Q8_0 bytes, then check the dequantized layout, so they run on CPU:

    HSA_TOOLS_LIB=1 PYTHONPATH=$PWD /opt/venv/bin/python -m pytest \\
        tests/gfx906/test_moe_pad_inter.py -q --confcutdir=tests/gfx906
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types

import gguf
import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType, quants


def _install_amdsmi_probe_stub() -> None:
    """Resolve the ROCm platform without a GPU in this CPU-only L0 suite.

    ``vllm.platforms.rocm`` queries amdsmi at import time; the CPU test
    container has no amdsmi and its torch fallback initializes CUDA.  Only
    the arch probe is stubbed, and only when the real package is missing, so
    GPU runs are unaffected.
    """
    try:
        found = importlib.util.find_spec("amdsmi") is not None
    except ValueError:
        # Another L0 module already installed a spec-less stub.
        found = True
    if found:
        return
    stub = types.ModuleType("amdsmi")
    stub.__spec__ = importlib.machinery.ModuleSpec("amdsmi", loader=None)
    stub.AmdSmiException = type("AmdSmiException", (Exception,), {})

    class AmdSmiMemoryType:
        VRAM = 0

    stub.AmdSmiMemoryType = AmdSmiMemoryType
    stub.amdsmi_init = stub.amdsmi_shut_down = lambda: None
    stub.amdsmi_get_processor_handles = lambda: [object()]
    stub.amdsmi_get_asic_info = lambda handle: {}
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


from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    FusedMoEConfig,
    FusedMoEParallelConfig,
    MoEActivation,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import (  # noqa: E402
    ExpertMapManager,
)
from vllm.model_executor.layers.fused_moe.routed_experts import (  # noqa: E402
    RoutedExperts,
)
from vllm.model_executor.layers.quantization.gguf import (  # noqa: E402
    GGUFConfig,
    gguf_shared_expert_needs_replication,
)
from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP  # noqa: E402

HIDDEN = 2560
INTERMEDIATE = 640
EXPERTS = 2
TP_SIZES = (1, 2, 4, 8)
PAD_ENV = "VLLM_GFX906_MOE_PAD_INTER"
Q8_0 = GGMLQuantizationType.Q8_0
BLOCK, TYPE_SIZE = gguf.GGML_QUANT_SIZES[Q8_0]  # (32, 34)


@pytest.fixture
def default_vllm_config():
    """`tests/conftest.py`'s fixture, which `--confcutdir` would cut off."""
    from vllm.config import VllmConfig, set_current_vllm_config

    try:
        config = VllmConfig()
    except RuntimeError:
        # No GPU in this process (CPU-only test run): the device is unused by
        # these shape/sharding tests, but VllmConfig still needs a device type.
        from vllm.config.device import DeviceConfig

        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(config):
        yield config


def _quantize_q8_0(rng: np.random.Generator, shape: tuple[int, ...]) -> torch.Tensor:
    """Q8_0 checkpoint bytes: the last axis (the GGML ne0) is quantized."""
    weights = (rng.standard_normal(shape) * 0.02).astype(np.float32)
    return torch.from_numpy(
        np.ascontiguousarray(quants.quantize(weights, Q8_0))
    )


@pytest.fixture(scope="module")
def checkpoint() -> dict[str, torch.Tensor]:
    """One layer's expert projections, expert-major and Q8_0, as GGUF stores them.

    ``ffn_gate_exps``/``ffn_up_exps`` quantize the hidden (K) axis, so their
    rows are the 640 intermediate outputs at ``2560 / 32 * 34 = 2720`` bytes;
    ``ffn_down_exps`` quantizes the intermediate axis, so its rows are the 2560
    hidden outputs at ``640 / 32 * 34 = 680`` bytes.
    """
    rng = np.random.default_rng(20261213)
    return {
        "w1": _quantize_q8_0(rng, (EXPERTS, INTERMEDIATE, HIDDEN)),
        "w3": _quantize_q8_0(rng, (EXPERTS, INTERMEDIATE, HIDDEN)),
        "w2": _quantize_q8_0(rng, (EXPERTS, HIDDEN, INTERMEDIATE)),
    }


def _dequantize(weight: torch.Tensor) -> np.ndarray:
    return quants.dequantize(np.ascontiguousarray(weight.numpy()), Q8_0)


def _make_layer(tp_size: int, tp_rank: int) -> RoutedExperts:
    parallel = FusedMoEParallelConfig(
        tp_size=tp_size,
        pcp_size=1,
        dp_size=1,
        ep_size=1,
        tp_rank=tp_rank,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )
    moe_config = FusedMoEConfig(
        num_experts=EXPERTS,
        experts_per_token=1,
        hidden_dim=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_local_experts=EXPERTS,
        num_logical_experts=EXPERTS,
        moe_parallel_config=parallel,
        in_dtype=torch.float16,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=16,
    )
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=16,
        top_k=1,
        global_num_experts=EXPERTS,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=parallel,
        placement_strategy="round_robin",
        enable_eplb=False,
        num_fused_shared_experts=0,
        rocm_aiter_enabled=False,
    )
    return RoutedExperts(
        layer_name="test.experts",
        params_dtype=torch.float16,
        moe_config=moe_config,
        quant_config=GGUFConfig(),
        expert_map_manager=expert_map_manager,
    )


def _load_rank(
    checkpoint: dict[str, torch.Tensor],
    tp_size: int,
    tp_rank: int,
    quant_type: GGMLQuantizationType = Q8_0,
) -> RoutedExperts:
    """Load one rank through the real GGUF expert weight loader."""
    layer = _make_layer(tp_size, tp_rank)
    # GGUF yields every `.qweight_type` before any weight; `load_weights` then
    # feeds each expert tensor whole (expert-major, `expert_id=0`).
    for stem, param in (
        ("w13", layer.w13_qweight_type),
        ("w2", layer.w2_qweight_type),
    ):
        param.weight_loader(
            param=param,
            loaded_weight=torch.tensor(int(quant_type), dtype=torch.uint8),
            weight_name=f"{layer.layer_name}.{stem}_qweight_type",
            shard_id="w2" if stem == "w2" else "w1",
            expert_id=0,
            return_success=True,
        )
    for shard_id, name in (("w1", "w13"), ("w3", "w13"), ("w2", "w2")):
        param = layer.w13_qweight if name == "w13" else layer.w2_qweight
        param.weight_loader(
            param=param,
            loaded_weight=checkpoint[shard_id],
            weight_name=f"{layer.layer_name}.{name}_qweight",
            shard_id=shard_id,
            expert_id=0,
            return_success=True,
        )
    return layer


def _local_width(tp_size: int) -> int:
    return -(-INTERMEDIATE // tp_size // BLOCK) * BLOCK


def _load_all(
    checkpoint: dict[str, torch.Tensor], tp_size: int, monkeypatch, pad: str = "1"
) -> list[RoutedExperts]:
    monkeypatch.setenv(PAD_ENV, pad)
    return [_load_rank(checkpoint, tp_size, rank) for rank in range(tp_size)]


@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_local_width_is_whole_blocks(tp_size, checkpoint, monkeypatch):
    """(a) every shard row is a legal GGUF row and TP1/2/4 are untouched."""
    layers = _load_all(checkpoint, tp_size, monkeypatch)
    local = _local_width(tp_size)
    for layer in layers:
        assert layer.moe_config.intermediate_size_per_partition == local
        # w2 rows are bytes: whole 34-byte blocks, or the kernel would round K
        # down to a multiple of 32 on its own.
        assert layer.w2_qweight.shape[2] == local // BLOCK * TYPE_SIZE
        assert layer.w2_qweight.shape[2] % TYPE_SIZE == 0
        assert layer.w13_qweight.shape[1] == 2 * local
        assert layer.w13_qweight.shape[1] % 2 == 0
        # w13 rows are whole elements and its own row is one block set.
        assert layer.w13_qweight.shape[2] % TYPE_SIZE == 0
        assert layer.w2_qweight.shape[1] == HIDDEN
    padded = tp_size * local != INTERMEDIATE
    assert all(layer.moe_config.tp_shard_with_padding is padded for layer in layers)
    assert padded == (tp_size == 8)


@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_shards_reassemble_bit_exactly(tp_size, checkpoint, monkeypatch):
    """(b) real columns exact, (c) padding exactly zero, (d) reassembly exact."""
    layers = _load_all(checkpoint, tp_size, monkeypatch)
    local = _local_width(tp_size)

    def shard(layer, half):
        rows = layer.w13_qweight[:, :local] if half == "w1" else (
            layer.w13_qweight[:, local:]
        )
        return _dequantize(rows)

    for checkpoint_key, half in (("w1", "w1"), ("w3", "w3")):
        reassembled = np.concatenate(
            [shard(layer, half) for layer in layers], axis=1
        )
        original = _dequantize(checkpoint[checkpoint_key])
        assert reassembled.shape == (EXPERTS, tp_size * local, HIDDEN)
        # (b) + (d): the real columns are the checkpoint's, bit for bit.
        assert np.array_equal(reassembled[:, :INTERMEDIATE], original)
        # (c): the padded tail dequantizes to exactly zero.
        assert not reassembled[:, INTERMEDIATE:].any()

    # w2 shards the quantized (intermediate) axis, i.e. the last one.
    reassembled = np.concatenate(
        [_dequantize(layer.w2_qweight) for layer in layers], axis=2
    )
    original = _dequantize(checkpoint["w2"])
    assert reassembled.shape == (EXPERTS, HIDDEN, tp_size * local)
    assert np.array_equal(reassembled[:, :, :INTERMEDIATE], original)
    assert not reassembled[:, :, INTERMEDIATE:].any()


@pytest.mark.parametrize("tp_size", (1, 2, 4))
def test_tp_up_to_4_is_byte_identical(tp_size, checkpoint, monkeypatch):
    """(e) aligned widths take the historical path, byte for byte."""
    padded = _load_all(checkpoint, tp_size, monkeypatch, pad="1")
    legacy = _load_all(checkpoint, tp_size, monkeypatch, pad="0")
    monkeypatch.delenv(PAD_ENV)
    default = _load_all(checkpoint, tp_size, monkeypatch, pad="0")
    for new, old, unset in zip(padded, legacy, default):
        for other in (old, unset):
            assert not new.moe_config.tp_shard_with_padding
            assert not other.moe_config.tp_shard_with_padding
            for name in ("w13_qweight", "w2_qweight"):
                assert np.array_equal(
                    getattr(new, name).numpy(), getattr(other, name).numpy()
                )
                assert getattr(new, name).shape == getattr(other, name).shape


def test_legacy_even_split_is_not_a_legal_gguf_row(checkpoint, monkeypatch):
    """The default path keeps the broken 85-byte TP8 slice the fix removes."""
    monkeypatch.delenv(PAD_ENV, raising=False)
    layer = _load_rank(checkpoint, 8, 0)
    bytes_per_row = layer.w2_qweight.shape[2]
    assert bytes_per_row == (INTERMEDIATE // BLOCK * TYPE_SIZE) // 8  # 85
    assert bytes_per_row % TYPE_SIZE != 0  # 2.5 blocks: not a legal row
    # The kernels derive K from the activation width, so 80 becomes
    # 80 // 32 * 32 = 64 columns of garbage instead of 80.
    assert INTERMEDIATE // 8 % BLOCK != 0
    assert INTERMEDIATE // 8 // BLOCK * BLOCK == 64
    with pytest.raises(ValueError, match="not a multiple"):
        _dequantize(layer.w2_qweight)


def test_padded_weights_pass_the_post_load_check(checkpoint, monkeypatch):
    layers = _load_all(checkpoint, 8, monkeypatch)
    for layer in layers:
        layer.quant_method.process_weights_after_loading(layer)


def test_k_quant_checkpoint_is_rejected(checkpoint, monkeypatch):
    """Only 32-value blocks can be padded losslessly; anything else fails closed."""
    monkeypatch.setenv(PAD_ENV, "1")
    layer = _load_rank(checkpoint, 8, 0, quant_type=GGMLQuantizationType.Q4_K)
    with pytest.raises(ValueError, match="32-value blocks"):
        layer.quant_method.process_weights_after_loading(layer)


def test_shared_expert_replication_rule(monkeypatch):
    """The shared-expert down_proj shards the quantized axis; TP8 is mid-block."""
    monkeypatch.setenv(PAD_ENV, "1")
    assert not gguf_shared_expert_needs_replication(INTERMEDIATE, 1)
    assert not gguf_shared_expert_needs_replication(INTERMEDIATE, 2)
    assert not gguf_shared_expert_needs_replication(INTERMEDIATE, 4)
    assert gguf_shared_expert_needs_replication(INTERMEDIATE, 8)
    # Opt-in only: the default-off tree keeps the historical sharded expert.
    monkeypatch.setenv(PAD_ENV, "0")
    assert not gguf_shared_expert_needs_replication(INTERMEDIATE, 8)


def _load_shared_down_proj(mlp, weight: torch.Tensor, quant_type=Q8_0) -> None:
    type_param = mlp.down_proj.qweight_type
    type_param.weight_loader(
        param=type_param,
        loaded_weight=torch.tensor(int(quant_type), dtype=torch.uint8),
    )
    mlp.down_proj.weight_loader(mlp.down_proj.qweight, weight)


def test_replicated_shared_expert_keeps_full_width(
    default_vllm_config, monkeypatch
):
    """`disable_tp=True` (the replication path) loads whole 680-byte K rows.

    At TP8 the sharded path slices the quantized input axis into 85-byte rows
    (2.5 Q8_0 blocks), which is the defect; the replicated path keeps the full
    640-value width on every rank, which is why the model replicates it.
    """
    rng = np.random.default_rng(7)
    down = _quantize_q8_0(rng, (HIDDEN, INTERMEDIATE))

    replicated = Qwen2MoeMLP(
        HIDDEN,
        INTERMEDIATE,
        "silu",
        quant_config=GGUFConfig(),
        disable_tp=True,
        prefix="test.shared_expert.replicated",
    )
    _load_shared_down_proj(replicated, down)
    assert replicated.down_proj.input_size_per_partition == INTERMEDIATE
    assert replicated.down_proj.qweight.shape == (
        HIDDEN,
        INTERMEDIATE // BLOCK * TYPE_SIZE,
    )

    linear = importlib.import_module("vllm.model_executor.layers.linear")
    parameter = importlib.import_module("vllm.model_executor.parameter")
    for module in (linear, parameter):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: 8
        )
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    sharded = Qwen2MoeMLP(
        HIDDEN,
        INTERMEDIATE,
        "silu",
        quant_config=GGUFConfig(),
        disable_tp=False,
        prefix="test.shared_expert.sharded",
    )
    _load_shared_down_proj(sharded, down)
    assert sharded.down_proj.input_size_per_partition == INTERMEDIATE // 8
    assert sharded.down_proj.qweight.shape == (HIDDEN, 85)
    assert sharded.down_proj.qweight.shape[1] % TYPE_SIZE != 0
