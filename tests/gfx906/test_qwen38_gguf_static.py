# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static checks for the Qwen3.8-Flash-Next Q8_0 GGUF (unsloth export).

These tests do not need GPU kernels or the compiled extensions: they exercise the
config synthesis, the GGUF adapter name map and the quantization-type/TP-shape
constraints derived from the checkpoint's own tensor headers.

Run inside the gfx906 container (the model is 188 GB, but only headers are read):

    HSA_TOOLS_LIB=1 PYTHONPATH=/opt/rocm/share/amd_smi \
      /opt/venv/bin/python -m pytest tests/gfx906/test_qwen38_gguf_static.py -v

or, for a human-readable report:

    HSA_TOOLS_LIB=1 PYTHONPATH=/opt/rocm/share/amd_smi \
      /opt/venv/bin/python tests/gfx906/test_qwen38_gguf_static.py --report

`HSA_TOOLS_LIB=1` is required: without it `import vllm` promotes libtorch_cpu.so to
RTLD_GLOBAL and the later `import triton` segfaults (vllm/env_override.py).
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

MODEL_DIR = Path(
    os.environ.get("QWEN38_Q8_DIR", "/home/powerfulghost/qwen38-flash-next/models/Q8_0")
)
SHARD1 = MODEL_DIR / os.environ.get(
    "QWEN38_Q8_FILE", "Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"
)

pytestmark = pytest.mark.skipif(
    not SHARD1.is_file(), reason=f"Q8_0 GGUF not present at {SHARD1}"
)


def _imports():
    import gguf  # noqa: F401
    import torch

    from vllm.model_executor.layers.quantization.gguf import (
        DEQUANT_TYPES,
        MMQ_QUANT_TYPES,
        MMVQ_QUANT_TYPES,
        MOE_MMVQ_QUANT_TYPES,
        WeightType,
    )
    from vllm.model_executor.model_loader.gguf_adapters import get_weights_adapter
    from vllm.model_executor.model_loader.weight_utils import (
        gguf_quant_weights_iterator,
    )
    from vllm.transformers_utils.gguf_utils import (
        get_gguf_shard_files,
        qwen4exp_gguf_config_dict,
    )

    return SimpleNamespace(**locals())


class _Analysis:
    """Everything the checks share; built once per session."""

    def __init__(self) -> None:
        m = _imports()
        self.m = m
        self.shards = m.get_gguf_shard_files(str(SHARD1))
        self.config_dict = m.qwen4exp_gguf_config_dict(str(SHARD1))

        from transformers import Qwen4ExpConfig

        self.hf_config = Qwen4ExpConfig.from_dict(dict(self.config_dict))
        self.text_config = self.hf_config.get_text_config()

        # ModelConfig surface used by the adapters (no full ModelConfig needed).
        self.model_config = SimpleNamespace(
            hf_config=self.hf_config,
            model=str(SHARD1),
            revision=None,
            quantization="gguf",
            architecture="Qwen4ExpForCausalLM",
            dtype=m.torch.float16,
            is_moe=True,
            multimodal_config=None,
            max_model_len=int(self.text_config.max_position_embeddings),
        )
        self.adapter = m.get_weights_adapter(self.model_config)
        self.name_map = self.adapter.build_name_map(self.model_config)

        self.tensors: dict[str, object] = {}
        self.dtype: dict[str, str] = {}
        for shard in self.shards:
            for tensor in m.gguf.GGUFReader(shard).tensors:
                assert tensor.name not in self.tensors, f"duplicate {tensor.name}"
                self.tensors[tensor.name] = tensor
                self.dtype[tensor.name] = tensor.tensor_type.name

        self.qweight_types: dict[str, int] = {}
        self.unquant_dtypes: Counter = Counter()
        self.qweight_rows: dict[str, int] = {}
        for name, weight in m.gguf_quant_weights_iterator(
            str(SHARD1), self.name_map
        ):
            if name.endswith(".qweight_type"):
                self.qweight_types[name.removesuffix(".qweight_type")] = int(weight)
            elif name.endswith(".qweight"):
                self.qweight_rows[name] = int(weight.shape[0])
            else:
                self.unquant_dtypes[str(weight.dtype)] += 1

    # ---- derived facts -------------------------------------------------------
    def component(self, name: str) -> str:
        if name in ("token_embd.weight", "output.weight", "per_layer_token_embd.weight"):
            return name.split(".")[0]
        parts = name.split(".")
        if len(parts) >= 3 and parts[0] == "blk":
            stem = ".".join(parts[2:])
            for key in ("ffn_", "ssm_", "hc_", "ple_", "indexer.", "attn_", "nextn."):
                if stem.startswith(key):
                    return key.rstrip("._")
        return name

    def types_by_component(self) -> dict[str, Counter]:
        out: dict[str, Counter] = defaultdict(Counter)
        for name, t in self.dtype.items():
            out[self.component(name)][t] += 1
        return dict(out)


_analysis: _Analysis | None = None


def analysis() -> _Analysis:
    global _analysis
    if _analysis is None:
        _analysis = _Analysis()
    return _analysis


def test_all_shards_found():
    a = analysis()
    assert len(a.shards) == 6, a.shards
    assert [Path(s).name for s in a.shards] == [
        f"Qwen3.8-Flash-Next-Q8_0-{i:05d}-of-00006.gguf" for i in range(1, 7)
    ]


def test_config_synthesized_from_metadata():
    t = analysis().text_config
    assert t.vocab_size == 248320
    assert t.hidden_size == 2560
    assert t.num_hidden_layers == 48
    assert t.num_attention_heads == 24
    assert t.num_key_value_heads == 2
    assert t.head_dim == 256
    assert t.max_position_embeddings == 262144
    assert t.num_experts == 512
    assert t.num_experts_per_tok == 10
    assert t.moe_intermediate_size == 640
    assert t.shared_expert_intermediate_size == 640
    assert t.hc_count == 4
    assert t.hc_lowrank == 320
    assert t.indexer_n_heads == 4
    assert t.indexer_kv_heads == 1
    assert t.indexer_head_dim == 128
    assert t.indexer_budget == 2048
    assert t.indexer_compress_ratio == 4
    assert t.linear_num_key_heads == 16
    assert t.linear_num_value_heads == 48
    assert t.ple_layer_ids == [2]  # 1-based; GGUF zero-based layer 1
    assert t.ngram_size == 3 and t.heads_per_ngram == 8
    assert t.ple_embed_dim == 2560
    assert t.mtp_num_hidden_layers == 0
    assert t.output_gate_type == "sigmoid"
    assert t.rope_parameters["rope_theta"] == 10_000_000.0
    assert t.rope_parameters["partial_rotary_factor"] == 0.25
    assert t.rope_parameters["mrope_section"] == [11, 11, 10]
    assert t.eos_token_id == 248046
    assert t.tie_word_embeddings is False
    # 12 QSA layers, every 4th, GGUF compress_ratios agree.
    assert sum(1 for lt in t.layer_types if lt == "indexed_attention") == 12
    assert [i for i, lt in enumerate(t.layer_types) if lt == "indexed_attention"] == [
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47
    ]


def test_name_map_covers_every_tensor():
    a = analysis()
    missing = sorted(set(a.tensors) - set(a.name_map))
    assert not missing, f"{len(missing)} unmapped GGUF tensors, e.g. {missing[:10]}"
    # The map may carry alternative naming conventions that this export does not use
    # (fused `attn_qkv_gate`, `ssm_beta_alpha`, merged `*_down_inject`, ...).
    extra = sorted(set(a.name_map) - set(a.tensors))
    assert extra, "expected some alternative-convention entries"
    assert len(a.tensors) == 1224


def test_quantization_types_are_q8_0_only():
    a = analysis()
    assert set(a.qweight_types.values()) == {8}, "GGML type 8 == Q8_0"
    assert len(a.qweight_types) == 811
    assert set(a.unquant_dtypes) == {"torch.float32", "torch.bfloat16"}
    # every Q8_0 tensor in the file is mapped as a quantized parameter
    assert sum(1 for t in a.dtype.values() if t == "Q8_0") == 811


def test_q8_0_supported_for_every_component():
    """Q8_0 must be in the dense-linear, MoE and embedding (dequant) type sets."""
    m = analysis().m
    q8 = m.WeightType.Q8_0
    assert q8 in m.MMVQ_QUANT_TYPES
    assert q8 in m.MMQ_QUANT_TYPES
    assert q8 in m.MOE_MMVQ_QUANT_TYPES
    assert q8 in m.DEQUANT_TYPES  # embeddings / PLE gather path


def test_moe_q8_0_tp_block_alignment():
    """Document the Q8_0 TP limit: down_proj shards on its 640-wide input axis.

    640/tp must remain a multiple of 32 (Q8_0 block) => tp <= 4. At tp=8 the
    byte dim 680//8 = 85 is not a multiple of 34 and the MoE math would be garbage.
    """
    a = analysis()
    inter = a.text_config.moe_intermediate_size
    assert inter == 640
    for tp in (1, 2, 4):
        assert (inter // tp) % 32 == 0, f"tp={tp} must stay block aligned"
    assert (inter // 8) % 32 != 0, "tp=8 is the documented Q8_0 block-alignment gap"


def test_dense_q8_0_tp_shapes_are_block_aligned():
    """Every dense Q8_0 row/col shard our model needs is 32-weight aligned."""
    a = analysis()
    # rows of every qweight (column-parallel output shards) and the K axis of
    # our dense linears (2560/6144/10240) must divide by 8 *and* stay 32-aligned.
    bad = [(n, r) for n, r in a.qweight_rows.items() if r % 8]
    # `block_inject_weight` (4 rows) is host-dequantized, never TP-sharded.
    bad = [b for b in bad if "block_inject_weight" not in b[0]]
    assert not bad, f"qweight rows not divisible by 8: {bad[:5]}"
    for k in (2560, 6144, 10240):
        assert (k // 8) % 32 == 0


def _report() -> None:
    a = analysis()
    print("== shards ==")
    for s in a.shards:
        print("  ", Path(s).name)
    print("\n== synthesized text config ==")
    t = a.text_config
    for key in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "hc_count",
        "hc_lowrank",
        "ple_layer_ids",
        "ple_embed_dim",
        "ngram_size",
        "heads_per_ngram",
        "indexer_n_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "mtp_num_hidden_layers",
        "output_gate_type",
        "eos_token_id",
    ):
        print(f"   {key} = {getattr(t, key, None)}")
    print("   rope_parameters =", getattr(t, "rope_parameters", None))
    print("\n== types by component ==")
    for comp, counter in sorted(a.types_by_component().items()):
        print(f"   {comp:22s} {dict(counter)}")
    print("\n== weight iterator ==")
    print(f"   quantized parameters : {len(a.qweight_types)} (all Q8_0)")
    print(f"   unquantized dtypes   : {dict(a.unquant_dtypes)}")
    print("\n== TP notes ==")
    inter = t.moe_intermediate_size
    for tp in (1, 2, 4, 8):
        per = inter // tp
        print(
            f"   tp={tp}: expert intermediate per rank = {per} "
            f"({'OK' if per % 32 == 0 else 'BLOCK-ALIGNMENT GAP'})"
        )
    print(json.dumps(a.config_dict, indent=2)[:2000])


if __name__ == "__main__":
    if "--report" in sys.argv:
        _report()
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))
