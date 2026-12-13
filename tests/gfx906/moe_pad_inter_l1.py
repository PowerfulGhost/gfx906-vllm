#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L1: one-GPU numeric check of the padded GGUF MoE expert layout.

Simulates TP8 on a single card: each of the eight ranks loads its block-aligned
slice of the same Q8_0 checkpoint, runs the real GGUF MoE kernel on the same
activation, and the partial sums are added in fp32 -- exactly what the TP
all-reduce does at runtime.  The result is compared against a torch reference
computed from the dequantized checkpoint.

    HSA_TOOLS_LIB=1 PYTHONPATH=<tree> /opt/venv/bin/python \
        tests/gfx906/moe_pad_inter_l1.py [--gpu N] [--tokens 1 64]

``HSA_TOOLS_LIB=1`` is required: without it the fork's ``import vllm`` makes the
later ``import triton`` (pulled in by ``moe_align_block_size``) segfault.
"""

from __future__ import annotations

import argparse
import os
import sys

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType, quants

HIDDEN = 2560  # the real checkpoint hidden size (multiple of 32)
INTERMEDIATE = 640  # the real checkpoint's moe_intermediate_size
EXPERTS = 2
TOP_K = 2
BLOCK, TYPE_SIZE = gguf.GGML_QUANT_SIZES[GGMLQuantizationType.Q8_0]
Q8_0 = GGMLQuantizationType.Q8_0
# Q8_0 quantizes both the activation and the SiLU output, so on random
# synthetic data the kernel's *own* noise floor is ~1e-2 of the max output;
# the pad must add nothing on top of it.
MAX_REL_REF = 2e-2
# Padded TP8 vs the unpadded TP1 layer runs the identical kernel on identical
# Q8_1 blocks, so they differ only by the fp16 partial sums the real TP
# all-reduce would add (measured 5-6e-4 of the max output).
MAX_REL_PAD = 2e-3


def _amdsmi_stub() -> None:
    """Only needed when importing vllm on a box without a usable amdsmi."""
    import importlib.machinery
    import importlib.util
    import types

    try:
        if importlib.util.find_spec("amdsmi") is not None:
            return
    except ValueError:
        return
    stub = types.ModuleType("amdsmi")
    stub.__spec__ = importlib.machinery.ModuleSpec("amdsmi", loader=None)
    stub.AmdSmiException = type("AmdSmiException", (Exception,), {})
    stub.AmdSmiMemoryType = type("AmdSmiMemoryType", (), {"VRAM": 0})
    stub.amdsmi_init = stub.amdsmi_shut_down = lambda: None
    stub.amdsmi_get_processor_handles = lambda: [object()]
    stub.amdsmi_get_asic_info = lambda handle: {}
    stub.amdsmi_get_gpu_asic_info = lambda handle: {"target_graphics_version": "gfx906"}
    for name in (
        "amdsmi_get_gpu_device_uuid",
        "amdsmi_get_gpu_memory_total",
        "amdsmi_topo_get_link_type",
        "amdsmi_topo_get_numa_node_number",
    ):
        setattr(
            stub,
            name,
            lambda *a, _name=name, **k: (_ for _ in ()).throw(RuntimeError(_name)),
        )
    sys.modules["amdsmi"] = stub


_amdsmi_stub()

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
from vllm.model_executor.layers.quantization.gguf import GGUFConfig  # noqa: E402


def _quantize(rng: np.random.Generator, shape: tuple[int, ...]) -> torch.Tensor:
    """Q8_0 checkpoint bytes; the last axis (the GGML ne0) is quantized."""
    weights = (rng.standard_normal(shape) * 0.02).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(quants.quantize(weights, Q8_0)))


def _make_layer(tp_size: int, tp_rank: int) -> RoutedExperts:
    """Real RoutedExperts; called under `with torch.device(...)` to place it."""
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
        experts_per_token=TOP_K,
        hidden_dim=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_local_experts=EXPERTS,
        num_logical_experts=EXPERTS,
        moe_parallel_config=parallel,
        in_dtype=torch.float16,
        activation=MoEActivation.SILU,
        device=torch.device("cuda", torch.cuda.current_device()),
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=256,
    )
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=256,
        top_k=TOP_K,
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
        layer_name=f"test.experts.tp{tp_size}.{tp_rank}",
        params_dtype=torch.float16,
        moe_config=moe_config,
        quant_config=GGUFConfig(),
        expert_map_manager=expert_map_manager,
    )


def _load_rank(
    checkpoint: dict[str, torch.Tensor],
    tp_size: int,
    tp_rank: int,
    device: torch.device,
) -> RoutedExperts:
    with torch.device(device):
        layer = _make_layer(tp_size, tp_rank)
    for stem, param in (
        ("w13", layer.w13_qweight_type),
        ("w2", layer.w2_qweight_type),
    ):
        param.weight_loader(
            param=param,
            loaded_weight=torch.tensor(int(Q8_0), dtype=torch.uint8),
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
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def _dequantize(weight: torch.Tensor) -> torch.Tensor:
    array = quants.dequantize(np.ascontiguousarray(weight.numpy()), Q8_0)
    return torch.from_numpy(array).half().float()


def _reference(
    checkpoint: dict[str, torch.Tensor], x: torch.Tensor
) -> torch.Tensor:
    """Every expert, summed (topk_weights == 1 for both experts)."""
    x = x.float()
    gate = _dequantize(checkpoint["w1"])  # [E, intermediate, hidden]
    up = _dequantize(checkpoint["w3"])
    down = _dequantize(checkpoint["w2"])  # [E, hidden, intermediate]
    out = torch.zeros(x.shape[0], HIDDEN)
    for expert in range(EXPERTS):
        g = x @ gate[expert].T
        u = x @ up[expert].T
        hidden = torch.nn.functional.silu(g) * u
        out += hidden @ down[expert].T
    return out


def _run_rank(layer, x, topk_weights, topk_ids) -> torch.Tensor:
    return layer.quant_method.apply(layer, x, topk_weights, topk_ids, None, None)


def _max_rel(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 64])
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--pad", type=int, default=1)
    parser.add_argument("--legacy", type=int, default=1,
                        help="also run the unpatched TP flag=0 arm (expected broken)")
    args = parser.parse_args()

    if not os.getenv("HSA_TOOLS_LIB"):
        print("HSA_TOOLS_LIB=1 is required (triton import segfaults without it)")
        return 2

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    torch.manual_seed(0)
    rng = np.random.default_rng(20261213)
    checkpoint = {
        "w1": _quantize(rng, (EXPERTS, INTERMEDIATE, HIDDEN)),
        "w3": _quantize(rng, (EXPERTS, INTERMEDIATE, HIDDEN)),
        "w2": _quantize(rng, (EXPERTS, HIDDEN, INTERMEDIATE)),
    }

    tp = args.tp
    local = -(-INTERMEDIATE // tp // BLOCK) * BLOCK
    print(
        f"tp={tp} local_intermediate={local} global={tp * local} "
        f"(checkpoint {INTERMEDIATE}), w2 row bytes {local // BLOCK * TYPE_SIZE}"
    )
    os.environ["VLLM_GFX906_MOE_PAD_INTER"] = str(args.pad)
    ranks = [_load_rank(checkpoint, tp, rank, device) for rank in range(tp)]
    single = _load_rank(checkpoint, 1, 0, device)
    print(
        f"padded weights: w13 {tuple(ranks[0].w13_qweight.shape)} "
        f"w2 {tuple(ranks[0].w2_qweight.shape)}; "
        f"single-rank w2 {tuple(single.w2_qweight.shape)}"
    )

    failures = 0
    for tokens in args.tokens:
        generator = torch.Generator().manual_seed(7)
        x = torch.randn(tokens, HIDDEN, generator=generator) * 0.1
        x = x.to(device=device, dtype=torch.float16)
        topk_ids = torch.arange(EXPERTS, dtype=torch.int32, device=device).repeat(
            tokens, 1
        )
        topk_weights = torch.ones(
            tokens, TOP_K, dtype=torch.float16, device=device
        )
        ref = _reference(checkpoint, x.cpu())

        parts = [
            _run_rank(layer, x, topk_weights, topk_ids).float() for layer in ranks
        ]
        padded = torch.stack(parts).sum(dim=0).cpu()
        baseline = _run_rank(single, x, topk_weights, topk_ids).float().cpu()

        padded_rel = _max_rel(padded, ref)
        baseline_rel = _max_rel(baseline, ref)
        cross_rel = _max_rel(padded, baseline)
        rank_last = parts[-1].abs().max().item()
        rank_mid = parts[-2].abs().max().item()
        finite = bool(torch.isfinite(padded).all())
        print(
            f"tokens={tokens:3d}  padded-vs-ref {padded_rel:.2e}  "
            f"tp1-vs-ref {baseline_rel:.2e}  padded-vs-tp1 {cross_rel:.2e}  "
            f"finite={finite}  rank{tp - 1} max {rank_last:.1e}  "
            f"rank{tp - 2} max {rank_mid:.3f}"
        )
        ok = (
            finite
            and padded_rel < MAX_REL_REF
            and baseline_rel < MAX_REL_REF
            and cross_rel < MAX_REL_PAD
            and rank_last == 0.0
        )
        failures += 0 if ok else 1
        if not ok:
            print(
                f"  FAIL: reference max {ref.abs().max():.4f}, "
                f"padded max {padded.abs().max():.4f}, "
                f"baseline max {baseline.abs().max():.4f}"
            )
        if args.legacy:
            # Negative control: the unpatched TP8 slice is 2.5 blocks, so the
            # kernel reads misaligned blocks and the result is garbage.
            os.environ["VLLM_GFX906_MOE_PAD_INTER"] = "0"
            legacy_ranks = [
                _load_rank(checkpoint, tp, rank, device) for rank in range(tp)
            ]
            legacy_parts = [
                _run_rank(layer, x, topk_weights, topk_ids).float()
                for layer in legacy_ranks
            ]
            legacy = torch.stack(legacy_parts).sum(dim=0).cpu()
            legacy_finite = bool(torch.isfinite(legacy).all())
            legacy_rel = (
                torch.full((), float("nan")) if not legacy_finite
                else torch.tensor(_max_rel(legacy, ref))
            )
            print(
                f"            legacy(pad=0): w2 row "
                f"{legacy_ranks[0].w2_qweight.shape[2]} B, finite={legacy_finite}, "
                f"vs-ref {float(legacy_rel):.2e}, vs-padded "
                f"{_max_rel(legacy, padded) if legacy_finite else float('nan'):.2e}"
            )
            if legacy_finite and float(legacy_rel) < MAX_REL_REF:
                print("  FAIL: unpatched TP8 unexpectedly matches the reference")
                failures += 1
            del legacy_ranks, legacy_parts, legacy
            os.environ["VLLM_GFX906_MOE_PAD_INTER"] = str(args.pad)
    print("L1 PASS" if failures == 0 else f"L1 FAIL ({failures} case(s))")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
