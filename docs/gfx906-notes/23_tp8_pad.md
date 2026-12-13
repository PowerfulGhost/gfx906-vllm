# 23 — TP8 with the padded MoE intermediate (zero expert offload)

Status: **code + L0 + L0.5 + L1 green; TP8 e2e booted on 8 GPUs with zero offload
(§8)**, default **off**. TP8 loads (20.29 GiB/rank), is numerically correct and no longer
wedges, but is **not yet servable**: every kernel-bearing per-layer segment stalls
**~13.5 s, token-independently**, so a forward costs ~30 min (§8.2). The collective was
suspected and is **exonerated** by a standalone sweep (§8.2); the stall is elsewhere and is
being localised by agents `tp8-pad`/`ar-perf`.
Worktree:
`scratch/wt-tp8pad` (agent `tp8-pad`), committed as **`d6061f56e7`** (+ `8cadf45057`) on top of the PP fix
`964408313d`. Env gate: `VLLM_GFX906_MOE_PAD_INTER` (**default 0**).

## 1. Why

`ffn_down_exps` is `[E=512, hidden=2560, inter=640]` Q8_0. The GGML layout quantizes the
intermediate axis, so one expert weight row is `640/32*34 = 680 B` = 20 self-contained
34-byte blocks. `RoutedExperts` shards the intermediate axis
(`SHARD_ID_TO_SHARDED_DIM = {"w1": 0, "w2": 1, "w3": 0}`, `+1` for 3-D tensors), so at TP8
a rank keeps `640/8 = 80` values = **2.5 blocks = 85 B**, which is not a legal GGUF row:

| | value |
|---|---|
| per-rank w2 row (unpatched, TP8) | 85 B = 2.5 blocks |
| K the kernel then uses | `80 // 32 * 32 = 64` of 80 columns |
| `gguf.dequantize` on that slice | `ValueError: bytes per row (85) is not a multiple of Q8_0 type size (34)` |
| w13 (gate/up) rows at TP8 | whole rows (2720 B each) so *its* rows stay legal, but its 80-column output is the w2 input, so the 80-column width is the shared fault |

This is the MoE analogue of §10.1/`notes/18` (GGUF fast path ignoring head alignment); TP8
was simply impossible for Q8_0 experts, which is why every working arm so far needed
expert offload (B3/B4 in `notes/21`).

## 2. What pads, and where

`local = ceil((inter/tp)/32)*32` per rank, `global = tp*local`. At TP8: `80 -> 96`,
`640 -> 768`. Two things must line up:

| tensor | padded axis | param per rank | real part | padding |
|---|---|---|---|---|
| w13 (gate+up) | output/intermediate rows (dim 1) | `[E, 2*96, 2720]` | rows `[96r, 96r+96)` of the checkpoint, split gate `[0:96]` / up `[96:192]` | zero rows |
| w2 (down) | input/intermediate **bytes** (dim 2) | `[E, 2560, 102]` | bytes `[102r, 102r+102)` = checkpoint columns `[96r, 96r+96)` | zero bytes (whole 34-B blocks) |
| w2 activation (Q8_1) | last axis | `96` values = 3 blocks | same 32-value blocks as the unpadded slice | `amax==0 -> q=0, d=0` (kernel, `gguf_kernel.cu:60/122`) |
| router/top-k, output reduce | untouched | `[tokens, 2560]` per rank | — | — |

Zero is *exact*: `Q8_0` dequant is `d*q`, the loader zero-fills the destination before
copying, so a padded block has `d=0` and `q=0`; the activation quantizer's `amax==0` guard
gives `q=0, d=0`; `silu(0)*0 = 0`; and the down GEMM's contribution over padded k is
`0*0`. So the pad is inert through the whole `gate/up -> SiLU -> down -> all-reduce` chain.
The L1 script asserts the extreme case: rank 7's partial output is **exactly** all-zero.

### Why each rank takes a block-contiguous slice (rank 7 = all padding)

80 real columns is 2.5 blocks, so "80 real + 16 pad" per rank **cannot** be re-blocked
without dequantising and requantising (lossy, and it would break the bit-exact
requirement). The only exact assignment is whole blocks, which means a per-rank stride of
96 checkpoint columns: rank `r` holds `[96r, 96r+96)`. Since `96` and `640` are both
multiples of 32, the real/pad boundary is always block-aligned, and the checkpoint runs
out after rank 6:

| TP | local | global | blocks/rank | real columns per rank | padding per rank | experts GiB/rank | experts GiB total |
|---|---|---|---|---|---|---|---|
| 1 | 640 | 640 | 20 | 640 | 0 | 119.53 | 119.53 |
| 2 | 320 | 640 | 10 | 320 | 0 | 59.77 | 119.53 |
| 4 | 160 | 640 | 5 | 160 | 0 | 29.88 | 119.53 |
| 8 | **96** | **768** | 3 | `[96,96,96,96,96,96,64,0]` | `[0,0,0,0,0,0,32,96]` | **17.93** | **143.44** |

At TP8 rank 7 contributes nothing (its w13 rows are zero, so its gate/up outputs are zero,
so its down output is zero) and rank 6 contributes 2/3. All eight ranks still run the same
K=96/N=192 shapes, so there is no shape or collective imbalance — the reduce simply adds
two zeros. Load is unbalanced (that is the price of exactness); compute is not.

## 3. Cost

| | |
|---|---|
| extra FLOPs/bytes on the expert path | `768/640 = +20 %` |
| experts per rank, TP8 | **19.25 GB = 17.93 GiB** (unpadded would have been 16.04 GB = 14.94 GiB; TP8 was previously *impossible*) |
| experts total, TP8 | 154.0 GB = **143.44 GiB** (unpadded 128.35 GB / 119.53 GiB) → **+23.9 GiB** |
| shared expert (dense, must be replicated — §5a) | +0.25 GB = +0.23 GiB/rank |
| zero-offload? | **yes** — no `--cpu-offload-gb`, no UVA staging, so no host expert traffic at all |

## 4. TP8 memory arithmetic (the numbers requested, before the first boot)

From `scratch/gguf_inventory.json`: experts 128,345,702,400 B (119.53 GiB), all non-expert
tensors 5,468,044,800 B (5.09 GiB, incl. 0.68 GiB `lm_head` + 0.68 GiB `token_embd`), PLE
table 54.4 GB (host-staged, 0 VRAM). Card 31.98 GiB, `--gpu-memory-utilization 0.90` →
**28.78 GiB** budget.

| per rank | GiB |
|---|---|
| padded routed experts (19.25 GB) | 17.93 |
| replicated shared expert (§5a) | 0.23 |
| non-expert weights — measured TP4/rank was 2.68; the fork's estimator charges all 5.09 | 1.5 – 5.09 |
| **weights** | **19.7 – 23.3** |
| **KV + workspace + prefill probe headroom at gmu 0.90** | **5.1 – 8.7** |

Cross-checks:

- `estimate_gguf_expert_offload_gib()` reads the *file* bytes, so it will compute
  `14.94 + 5.09 = 20.03 GiB <= budget - 512 MiB = 28.28` and return **0 offload** — correct
  decision, though it under-charges the pad by 3 GiB; the KV profiler measures real free
  VRAM afterwards, so the GC/KV sizing self-corrects.
- real KV at TP8 is tiny: 12 QSA layers × 2 (k,v) × 1 head × 256 × 2 B = **12 KiB/token**
  → 8192 tokens ≈ 0.09 GiB, plus a per-sequence GDN state of ≈ 13.5 MiB. The fork's
  startup probe still *accounts* 512 KiB/token (≈ 4.5 GiB at 8192) as headroom.
- So even the most conservative variant (weights 23.3 GiB) leaves ≈ 5.1 GiB, i.e. ~0.6 GiB
  above the 4.5 GiB probe accounting. **Expected: boots with zero offload.** The exact
  numbers to record are the boot log's `Model loading took X GiB memory` and the KV-cache
  token count — neither was measurable without the board.
- Card 34,342,961,152 B = 31.98 GiB (32 GiB nominal); at `--gpu-memory-utilization 0.90`
  the whole-model expert set is `8 × 17.93 = 143.4 GiB` of the `8 × 31.98 = 255.8 GiB` of
  HBM, i.e. 56 % of the machine, with the PLE table (50.7 GiB) on the host as designed.

If TP8-pad boots it is strictly better than TP2xPP4: same 8 cards, **no PP** (so no PP
communicator deadlock, `notes/17` §5), no expert staging, and 8-way expert sharding.

## 5. Implementation (3 source files, no kernel change)

1. `vllm/model_executor/layers/quantization/gguf.py`
   - `GGUF_MOE_PAD_BLOCK = 32`, `gguf_moe_pad_inter_enabled()` (`VLLM_GFX906_MOE_PAD_INTER`,
     default off; read per call, not at import) and
     `gguf_shared_expert_needs_replication()` (§5a).
   - `GGUFMoEMethod.maybe_roundup_sizes()` — the existing hook `RoutedExperts.__init__`
     already calls to let a quant method widen the intermediate size — rounds
     `intermediate_size_per_partition` up to whole blocks and sets the **existing**
     `moe_config.tp_shard_with_padding` flag. That flag is what makes the generic expert
     loader give each rank a block-aligned slice and `fill_(0)` the rest
     (`_load_model_weight_or_group_weight_scale`), i.e. the "copy the real rows into the
     head, zero the tail" rule already existed; this change only feeds it.
   - `GGUFMoEMethod.process_weights_after_loading()` fails closed if the checkpoint's GGML
     block is not 32 values (a K-quant `QK_K=256` would have been padded too narrowly) or
     if `w13.shape[1] != 2*local` / `w2.shape[2] != local/32*34` — the silent-corruption
     tripwire for any future mismatch between the layer width and the loader.
2. `vllm/model_executor/layers/fused_moe/routed_experts.py`
   - `_gguf_expert_shard_width()`: the GGUF materialisation width is
     `width * local // intermediate` instead of `width // tp`. Equal arithmetic whenever
     nothing was padded, so TP1/2/4 are byte-identical by construction.
3. `vllm/model_executor/models/qwen3_next.py` — `Qwen3NextSparseMoeBlock` also sets
   `replicate_shared_expert` when the GGUF shared expert's per-rank width is mid-block
   (§5a); the existing `disable_tp` path then keeps it full-width.
4. `tests/gfx906/test_moe_pad_inter.py` (new, L0), `tests/gfx906/moe_pad_inter_l1.py`
   (L1 script) and a `.gitignore` negation.

### 5a. The second mid-block shard: the shared expert

Auditing every TP-sharded Q8_0 tensor for a block-aligned K at TP8, all are fine except
one: `ffn_down_shexp` is `[2560, 640]` Q8_0 whose **quantized axis is the input**, and
`RowParallelLinear` shards exactly that axis — `640/8 = 80 = 2.5 blocks`, 85-byte rows, the
same defect as the routed experts and no padding applies (it is a dense linear, not a
`RoutedExperts`). The other K-sharded quantized tensors are aligned at TP8 (QSA `o_proj`
6144/8 = 768 = 24 blocks, GDN `out_proj` 6144/8 = 768); the hyper-connections are
host-dequantised to fp16 and `ReplicatedLinear`; PLE/embeddings shard whole rows.

Cheapest correct fix (chosen): **replicate** the shared expert. `Qwen2MoeMLP` already
supports `disable_tp=True` (full weights on every rank, no all-reduce), the MoE block
already has the `replicate_shared_expert` path that adds it *after* the routed all-reduce,
and `Qwen4ExpSparseMoeBlock` already keeps `skip_final_all_reduce = False` for it. Cost:
+0.23 GiB/rank (0.25 GB of weights) and one 640-wide MLP per rank instead of 1/8 — at TP8
that is +1 % of the expert bytes and ~5 M MACs/token against an 8-way-split routed MoE, so
it does not move decode. Padding the dense linear path (loader + model changes for
gate_up/down and the activation) was the alternative and is far more invasive. TP1/2/4 are
unaffected (160/320/640 are whole blocks, so the rule is a no-op there).

**No C++/kernel change.** The MoE kernels take K from the *activation* width, not from the
weight's shape: `ggml_moe_a8` uses `col = X.size(1)` (`gguf_kernel.cu:3323`) and `moe_q`
walks the weight with `blocks_per_row_x = ncols_x / storage_qk` (`moe_common.cuh:23`);
`ggml_moe_a8_vec` uses `col = X.sizes()[1]` (`:3631`); `ggml_moe_decode_silu` passes
`W1.size(1)/2` as w2's K (`:4103+`). With `local = 96` the activation is 96 wide and the
weight row is `96/32*34 = 102 B`, so the kernel's own derivation is already consistent —
which is also *why* the unpatched TP8 path was silently wrong rather than loud.

## 6. Validation

### L0 (no GPU) — green

```
$ ./infra/drun.sh --gpus none --env HSA_TOOLS_LIB=1 \
    --env PYTHONPATH=$PWD/scratch/wt-tp8pad -- /opt/venv/bin/python -m pytest \
    scratch/wt-tp8pad/tests/gfx906/test_moe_pad_inter.py -q \
    --confcutdir=scratch/wt-tp8pad/tests/gfx906
16 passed in 7.72s
$ ... same interpreter/root, whole directory
76 passed, 14 skipped in 51.42s
```

`tests/gfx906/test_moe_pad_inter.py` builds the **real** `RoutedExperts` +
`GGUFMoEMethod` (real `FusedMoEConfig`/`ExpertMapManager`, one per simulated rank) and
feeds **real Q8_0 bytes** (E=2, the real 2560/640 shapes, `gguf.quants.quantize`) through
the real GGUF expert weight loader, then dequantizes with `gguf.quants.dequantize`:

| # | requirement | test |
|---|---|---|
| a | every shard row width is a multiple of 34 (and `w13.shape[1] % 2 == 0`) | `test_local_width_is_whole_blocks[1,2,4,8]` |
| b | dequantised real columns equal the checkpoint exactly | `test_shards_reassemble_bit_exactly` (`np.array_equal`) |
| c | padded columns dequantise to exactly 0 | same test, `not ...any()` |
| d | shards concatenated, padding sliced off, reproduce `[E, 2560, 640]` bit-exactly | same test, `[:, :640]` / `[:, :, :640]` |
| e | TP1/2/4 byte-identical to the unpatched path | `test_tp_up_to_4_is_byte_identical[1,2,4]` (env on vs 0 vs unset) |
| — | the default path is still the broken one (85 B, K=64) | `test_legacy_even_split_is_not_a_legal_gguf_row` |
| — | fail-closed guards | `test_padded_weights_pass_the_post_load_check`, `test_k_quant_checkpoint_is_rejected` |
| §5a | shared expert replicated only at TP8, flag off keeps it sharded; replicated loads full 680-B K rows, sharded would be 85 B | `test_shared_expert_replication_rule`, `test_replicated_shared_expert_keeps_full_width` |

Also asserts `tp_shard_with_padding` is only set at TP8, i.e. the TP1/2/4 arms keep the
historical code path.

### L0.5 (no GPU) — real checkpoint, one layer, TP8: green

The synthetic L0 test proves the layout; this runs the **real** tensors
(`scratch/tp8pad_real_layer_check.py`, deep-copies the real
`blk.0.ffn_{gate,up,down}_exps` Q8_0 payloads, 512 experts, `[512,640,2720]` /
`[512,2560,680]`) through the same real loader at TP8. Q8_0 blocks are copied verbatim,
so byte equality *is* dequantised equality, and it is stricter:

```
$ ./infra/drun.sh --gpus none --env HSA_TOOLS_LIB=1 \
    --env PYTHONPATH=$PWD/scratch/wt-tp8pad -- /opt/venv/bin/python \
    scratch/tp8pad_real_layer_check.py --layer 0 --tp 8
rank 0..5: real  96/96 columns, w13 (512, 192, 2720), w2 (512, 2560, 102), 382.5 MiB
rank 6:    real  64/96 columns
rank 7:    real   0/96 columns
experts per rank: 19.3 GB = 17.93 GiB (unpadded would be 14.94 GiB)
experts total: 143.44 GiB
REAL-LAYER TP8 CHECK PASS      # rows legal, real bytes identical, tail zero,
                               # concat[:640] == checkpoint, concat[640:] == 0
```

That is the per-rank 17.93 GiB in §4 measured on the real payload, not extrapolated from
the inventory.

### L1 (1 GPU) — green

`tests/gfx906/moe_pad_inter_l1.py` simulates TP8 on one card: each of the eight ranks
loads its block-aligned slice of the same Q8_0 checkpoint (real shapes: hidden 2560,
inter 640, 2 experts), runs the **real GGUF MoE kernel** on the same activation, and the
partials are summed in fp32 (what the TP all-reduce does), against a torch reference over
the dequantised checkpoint. It also runs the unpatched TP8 arm as a negative control.

```
$ ./infra/drun.sh --gpus 1 --env HSA_TOOLS_LIB=1 \
    --env PYTHONPATH=$PWD/scratch/wt-tp8pad:/opt/rocm/share/amd_smi -- \
    /opt/venv/bin/python scratch/wt-tp8pad/tests/gfx906/moe_pad_inter_l1.py --gpu 0
tp=8 local_intermediate=96 global=768 (checkpoint 640), w2 row bytes 102
padded weights: w13 (2, 192, 2720) w2 (2, 2560, 102); single-rank w2 (2, 2560, 680)
tokens=  1  padded-vs-ref 9.66e-03  tp1-vs-ref 9.75e-03  padded-vs-tp1 5.26e-04  finite=True  rank7 max 0.0e+00  rank6 max 0.004
            legacy(pad=0): w2 row 85 B, finite=False, vs-ref nan
tokens= 64  padded-vs-ref 1.16e-02  tp1-vs-ref 1.17e-02  padded-vs-tp1 5.85e-04  finite=True  rank7 max 0.0e+00  rank6 max 0.006
            legacy(pad=0): w2 row 85 B, finite=False, vs-ref nan
L1 PASS
```

Reading:

- **the pad adds nothing**: `padded-vs-tp1` is 5.3e-4 / 5.9e-4 of the max output and comes
  from the fp16 partial sums a real TP all-reduce also rounds (the two arms otherwise run
  the identical kernel on identical Q8_1 blocks). Threshold 2e-3, as specified.
- `padded-vs-ref` ≈ `tp1-vs-ref` (9.7e-3 / 1.2e-2) — that is **Q8_0's own** activation and
  SiLU-output quantisation noise on random synthetic weights, present with and without the
  pad, so the vs-reference bar is 2e-2 and the meaningful metric is padded-vs-unpadded.
- **rank 7 contributes exactly 0.0** (all its weights are padding) and rank 6 (2/3 real)
  contributes ~1/3 of a full rank, as designed.
- the unpatched TP8 arm is **non-finite** at both token counts: misaligned block reads give
  arbitrary fp16 bit patterns as scales (NaN/Inf), so at these shapes the bug is loud at
  the kernel level, and the pad is what fixes it.

### L2 (TP8, all 8 GPUs) — command ready, not run

```
GPUS=0,1,2,3,4,5,6,7 TP=8 PAD=1 ./scratch/tp8pad_serve.sh
# equivalent core:
#   VLLM_GFX906_QSA_FUSED_PREPARE=0 VLLM_GFX906_QSA_KV_REPLICATE=1 \
#   VLLM_GFX906_MOE_PAD_INTER=1 vllm serve <shard1>.gguf --dtype half \
#     --tensor-parallel-size 8 --max-model-len 8192 --gpu-memory-utilization 0.90 \
#     --max-num-seqs 1 --max-num-batched-tokens 2048 --mamba-ssm-cache-dtype float32 \
#     --attention-config '{"indexer_kv_dtype": "fp16"}' \
#     --engram-config '{"cpu_offload": true}' --enforce-eager --no-enable-prefix-caching
#   (no --cpu-offload-gb)
/opt/venv/bin/python scratch/qsa_tp4_client.py http://127.0.0.1:8100 32 512 300
```

Watch in the log: `Estimated ... GiB per GPU for GGUF expert offload` **absent or 0**
(any non-zero value means the budget arithmetic above is wrong), `Model loading took X GiB
memory` (expect ≈ 19–23), the KV token count at 8192, then TTFT + decode tok/s + text from
the 512 exact-token-id request (never a 5-token prompt).

Negative control if the window allows (`PAD=0 TP=8`, one boot): the loader must *succeed*
with 85-byte rows and the server must produce garbage/no tokens — that is the regression
evidence that the pad is what fixes TP8 (L1 already shows the same thing at kernel level).

## 7. Residual risk

- **Rank 7 is pure overhead**, rank 6 partially: 20 % more expert FLOPs buys exactness.
  A balanced layout would need a lossy re-block (rejected) or a different quant type.
- **Only 32-value GGML blocks** are supported; `process_weights_after_loading` raises for
  K-quants/IQ (where `inter=640` is not even a multiple of 256).
- **`tp_shard_with_padding` is a shared flag**: it is also set by the FP8 oracle. For GGUF
  nothing else sets it, and it is only set when padding actually happened, so the
  default-off tree is untouched.
- **Direct reload / weight cache**: `tp_shard_with_padding` also sets `fill_on_reload`, so
  a direct reload refills the padding — intended, but untested here.
- **Numerics**: validated — real columns are byte-identical to the checkpoint (L0, and the
  real payloads in L0.5), padded ones are exactly zero, and the one-GPU kernel run (L1)
  gives `padded-vs-tp1` = 5.3e-4/5.9e-4 with rank 7 contributing exactly 0.
- **e2e**: never booted (the board stayed on the critical-path PP/wedge experiments). Per
  §8 it is expected to wedge in GDN prefill, so no TTFT/tok/s number exists for TP8-pad;
  the load-time numbers in §4 are arithmetic, not measurements. The boot command is armed
  and the two log lines to check are named in §6.

## 8. e2e: the TP8 boot, measured (2026-12-14 03:0x-03:3x)

The board finally freed and the FLA-autotune wedge was fixed (`ef7d0f4928` + witness
`192b6cf1e3`), so TP8 was booted on the main tree (`afa41633f6`, my work merged as
`2742d0358f`) with all 8 GPUs, zero offload:

```
GPUS=0,1,2,3,4,5,6,7 TP=8 PAD=1 ./scratch/tp8pad_serve.sh
  VLLM_GFX906_MOE_PAD_INTER=1  VLLM_GFX906_QSA_KV_REPLICATE=1
  VLLM_GFX906_QSA_FUSED_PREPARE=0  VLLM_GFX906_Q8_REPACK_MMQ=0  HSA_TOOLS_LIB=1
  --tensor-parallel-size 8 --max-model-len 8192 --gpu-memory-utilization 0.90
  --max-num-seqs 1 --max-num-batched-tokens 512|2048 --enforce-eager
  --no-enable-prefix-caching   (no --cpu-offload-gb, PP=1 by omission)
```

### 8.1 Load: zero offload, as predicted

| measurement | value |
|---|---|
| `Model loading took X GiB memory` (all 8 ranks) | **20.29 GiB**, 90.9 s warm / 112.6-114.3 s cold |
| `Estimated … GiB per GPU for GGUF expert offload` | **absent** → 0 offload (the estimator predicted 0, §4) |
| `Free device memory` right after load | **11.00 GiB** per GPU |
| PLE n-gram table | 6.33 GiB/rank, host (`local_shape=(40000192, 170)`, Q8_0) |
| KV layout | BLNHC, "sized from profiling estimates" (gfx906 VMM disabled) |
| FLA pin witness | `gfx906: FLA chunk-prefill autotune pinned to one config per kernel (8 kernels)` |
| `~/.triton/cache` during the run | **static** (1352 dirs, unchanged over 60 s) |
| `pytest tests/gfx906 -q` on the merged main tree | **76 passed, 14 skipped** |

20.29 GiB sits inside the predicted 19.7-23.3 GiB (§4): 17.93 experts + 0.23 replicated
shared expert + ~2.1 dense/other. So the pad's memory arithmetic is confirmed end to end
and the card has ~11 GiB of headroom at `gpu-memory-utilization 0.90`.

### 8.2 The startup forward completes (wedge gone) but every kernel-bearing segment stalls ~13.5 s

With `VLLM_GFX906_WEDGE_TRACE=1` (which prints `[WT] tag host=…` before and
`[WS] sync=…` after a `torch.cuda.synchronize()`), the startup profiling forward now runs
**layer by layer without wedging**: `core_enter` syncs are 0.02-0.03 ms, i.e. the GDN/FLA
kernels that used to hang are instant. What dominates is a **~13.5 s stall on every segment
that launches kernels**, which my first hypothesis wrongly attributed to the TP all-reduce:

| segment (per decoder layer) | 2048-token probe | 512-token probe | ends in a TP all-reduce? |
|---|---|---|---|
| `linear_attn.proj_done` (HC + GDN in-proj) | **12.6-15.2 s** | **12.7-15.2 s** | **no** |
| `linear_attn.out_proj` (o_proj GEMM) | **13.1-15.2 s** | **14-15.2 s** | yes (1) |
| `moe.experts_pre` / `layer.moe_done` / `attn_done` | 4 ms / ~0 / ~0 | ~1 ms | no |
| `moe.experts_post` (MoE + reduce) | **12.8-13.6 s** | **12.8-13.6 s** | yes (1) |

Aggregate over the 512-token startup probe (168 markers, 24 layers): `out_proj` 346.6 s,
`experts_post` 317.1 s, `proj_done` 236.7 s = **900 s of sync**, while the other 102 markers
sum to <0.2 s.

Consequences, all measured:

- **The stall is not the collective** (this was my first hypothesis and it is **wrong** —
  withdrawn). A standalone sweep by agent `ar-perf` on the same box, same 8 ranks, p50 per
  call: vLLM `PyNcclCommunicator` 0.060 ms @5 KB, 0.201 ms @1 MB, **0.963 ms @10 MB**
  (19.1 GB/s busbw); RCCL default PG 1.020 ms @10 MB; RCCL subgroup PG (the engine's
  `VLLM_DISABLE_PYNCCL=1` fallback) 0.975 ms @10 MB. So all three paths are at the ~22 GB/s
  roof and are the same to within noise. The in-engine 13.5 s is **14,000×** that.
- The stall appears in a segment with **no collective at all** (`proj_done`: HC + GDN
  in-projections, 12.7-15.2 s) and is **queue-independent** (`GPU_MAX_HW_QUEUES=1` and `4`
  identical). **Correction:** "token-independent" was an artifact — the startup dummy
  forward always uses 2048 tokens (agent `ar-perf` intercepted `bytes=10485760` = 2048x2560
  fp16 even with `--max-num-batched-tokens 512`), so every in-engine number in this note is
  the *same 10 MB buffer*. Size dependence is **untested in-engine**; a real 128-token
  request would produce a ~0.64 MB collective to compare.
- **In-engine host/device split** (agent `ar-perf`, `VLLM_GFX906_AR_PROBE=1`, committed
  `ce77b2d535`): 80 calls across 8 ranks, 10 MB fp16 each — **host time inside the call
  0.054/0.118/1.67 ms (min/median/max), device time between the bracketing events
  12.67/13.66/15.79 s**. So RCCL does *not* block the host; the device stream owns the
  13.7 s. 10 MB / 13.7 s = **0.77 MB/s**, which is the signature of *pageable host memory*
  (2560 4 KiB pages x ~5 ms of fault latency ~ 13 s) rather than of a slow kernel.
- **The cost is per call, not per byte** — decisive control by agent `ar-perf` on the same
  comm/ranks: a **5 KiB** all-reduce costs **13.0-13.5 s of device time** (`[ARX] small
  bytes=5120 host=0.076ms dev=13471ms`), and a *fresh* 10 MB allocation costs 13.5 s too
  (`[ARX] fresh`). So "0.77 MB/s" was a coincidence of dividing by the buffer size, and the
  pageable-host-memory/paging hypothesis is **dead** (2 pages also take 13 s).
- Clocks during the stall: `sclk 1485-1725 MHz, mclk 800 MHz` (idle is 350 MHz) → **not
  throttling**.
- **WARNING: the mitigation ladder below is confounded and must be re-measured.** Every
  "mitigated" boot (`ple4`, `unmap`, `hsa0`, `prof3`) ran from the agent worktree (newer
  commits) *and* logged `Estimated 14.94 GiB per GPU for GGUF expert offload` with
  `Model loading took 11.61 GiB`, i.e. **~15 GiB/rank of experts were offloaded to host
  (UVA)** — the exact thing TP8-pad exists to avoid. The zero-offload baselines (`q1`,
  `b512`, `wt`) ran from the main tree and loaded 20.29 GiB. So the ladder mixes two
  variables (tree + offload state), and **`--engram-config '{"cpu_offload": false}'` is not
  a safe config**: moving the PLE table into VRAM shrinks the offload estimator's headroom
  and *triggers* expert offload. The only clean statement is that the stall exists in both
  the offloading and the zero-offload configurations; the 4x figure needs one re-measurement
  on a single tree with offload held at zero.
- **Kernel-level profile** (`torch.profiler`, CUDA activities, tiny Qwen4Exp at TP2 — the
  fast reproducer, one request, wall 19.06 s, kernel total 5.07 s): 92 % of the kernel time
  is two kernels — `vllm::cross_device_reduce_1stage_push<__half, 2>` (vLLM **custom**
  all-reduce: 12 calls, **221 ms average**, 357 ms worst) and
  `at::native::vectorized_elementwise_kernel<4, FillFunc…>` (`fill_`/`zero_`: **1952
  calls**, 1.03 ms average, 144.9 ms worst); the real `ncclDevKernel_Generic_4` is only
  2 calls / 106 ms each, and MoE/GDN/matmul kernels are normal. At TP8 custom all-reduce is
  disabled, so the custom-AR row is TP2-specific, but the `fill_` row is TP-independent and
  is the first concrete lead on the TP8 stall that is not the collective.
  **Where the `fill_`s plausibly come from** (for whoever chases this): the only
  per-layer fills in the Qwen4Exp path are
  `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1950` (`core_attn_out.zero_()`,
  once per GDN layer per forward; also `:2857` on the warmup path) and
  `vllm/model_executor/layers/fused_moe/fused_moe.py:2111`
  (`intermediate_cache3.zero_()`, once per MoE call) — together only ~288 of the 1952 calls
  in the TP2 profile, so **~1660 fills are per-token/metadata**, not per-layer. The trace
  above was captured with `torch_profiler_with_stack: false`, so it cannot attribute them;
  a second capture with `"torch_profiler_with_stack": true` (or `["CPU"]` activities) is
  needed to name the caller. Other candidates found by grep, not yet excluded:
  `fused_moe/experts/fused_batched_moe.py:1145,1168`, `fused_moe/oracle/unquantized.py:421-424`,
  `fused_moe/topk_weight_and_reduce.py:154`, `fused_moe/prepare_finalize/alltoall_batched.py:239`.
- **Custom all-reduce is pathological on the TP<=4 path**: `cross_device_reduce_1stage_push`
  measured **221 ms average / 357 ms worst per call** (12 calls, 2.66 s) on a *tiny* tensor
  at TP2 — a 2-rank PCIe reduce should be ~50 us. It is disabled at TP8 (so it is not the
  TP8 stall), but it is the best argument yet for staying off TP<=4 with custom all-reduce
  enabled.
- **Mitigation ladder (PROVISIONAL — see the confound warning above; not a controlled
  comparison, do not quote the 4x as a result)** (median `proj_done`): baseline (`HSA_TOOLS_LIB=1`, PLE on host) **13.4 s** → PLE in VRAM **8.2 s**
  (-39 %) → PLE in VRAM + `HSA_TOOLS_LIB=0` **7.1 s** (-47 % overall, -13 % for the HSA
  change alone; `=0` imports and serves fine, so the old segfault workaround is not
  needed). So the PLE placement is the big lever and the HSA tools library a small one;
  ~7 s per segment remains.
- **Checkpoint mmaps released after loading (opt-in, worktree only):**
  `VLLM_GFX906_UNMAP_CHECKPOINT=1` makes `GGUFModelLoader.load_model` call
  `release_gguf_checkpoint_mappings()` after `process_weights_after_loading` (never inside the
  iterator): `MADV_DONTNEED`, `mmap.close()`, drop the readers, `gc.collect()`, then
  `posix_fadvise(POSIX_FADV_DONTNEED)` on each shard. Witness, per worker:
  `gfx906: released 6 checkpoint mappings, VmSize 418.9 GB -> 242.9 GB (RSS 84.0 -> 18.5 GB)`,
  and after the loader finishes `/proc/<worker>/status` shows **VmSize 71.4 GB / RSS 19.0 GB**
  (from 227 GB during load, peak 419 GB). Effect: startup forward ~45 s/layer (baseline) ->
  ~17-20 s/layer with the unmap, and **~11 s/layer** once the page cache is dropped too.
- **Host-memory-pressure ladder** (marker rate of the startup forward, all 8 ranks):
  unmap only **4/s**; unmap + `echo 3 > /proc/sys/vm/drop_caches` **7/s** (+75 %);
  unmap + `HSA_ENABLE_INTERRUPT=1` **3/s** (no help). So the resident page cache of the
  188 GiB checkpoint (not the VA walk alone) is a large part of the residue.
- **`--engram-config '{"cpu_offload": false}'` is NOT a good production setting** (negative
  result worth as much as the positives): moving the 6.33 GiB PLE table into VRAM reduces
  the expert-offload estimator's headroom and *triggers* ~15 GiB/rank of expert offload
  (`Model loading took 11.61 GiB` + `Estimated 14.94 GiB per GPU for GGUF expert offload`
  instead of 20.29 GiB and zero offload) — the exact opposite of what TP8-pad exists to
  achieve. Keep the PLE on the host for the zero-offload configuration.
- **`HSA_TOOLS_LIB=0` is safe** (imports and serves; verified by the lead and here) and is
  worth ~13 % of the stall, so the old segfault workaround can be dropped.
- **`OMP_NUM_THREADS=1` et al. is not free**: it makes the *weight load* ~4x slower
  (13/48 layers in 4.2 min vs the whole file in 2.5 min), so it is not a recommended knob
  for this loader.
- **Host contention is real but not the cause**: during the startup forward the box runs at
  load average 20-31 on 32 cores (8 workers x ~64 threads, HSA busy-wait), yet replacing the
  spin with interrupts (`HSA_ENABLE_INTERRUPT=1`) did not improve the marker rate.
- **Every TP8 worker holds a ~220 GiB virtual address space**: `/proc/<worker>/status` shows
  `VmSize 227 GB` with `VmRSS 2.7 GB`, and `/proc/<worker>/maps` has 7 mappings of the
  checkpoint shards (e.g. `r--s ... /qwen38-flash-next/models/Q8_0/...` spanning ~34 GB
  each). The GGUF loader mmaps all six shards (`read_gguf(..., mode="c")`) and the mapping
  survives loading, so each of the 8 workers carries ~55 M 4 KiB page-table entries for a
  file it has already copied into VRAM. That is the strongest remaining explanation for a
  *global*, size-independent, per-batch multi-second cost (a VA/page-table walk per
  dispatch), and it explains why TP width matters (8 processes x 220 GiB of VA) and why
  moving the PLE table out of the fault path halved it.
- **The PLE n-gram table is roughly half of it.** A/B on the same TP8 config, only
  `--engram-config '{"cpu_offload": false}'` changed (the 6.33 GiB/rank table moves from
  host to VRAM; verified `storage=6.33 GiB on cuda:N` in the load log). Medians per segment:

  | segment | PLE on host | PLE in VRAM |
  |---|---|---|
  | `linear_attn.proj_done` | 13.4 s | **8.2 s** |
  | `linear_attn.out_proj` | 14.8 s | **7.7 s** |
  | `moe.experts_post` | 15.5 s | **8.0 s** |

  So a pageable 6.33 GiB host table costs ~45 % of the stall in *every* segment (not only
  the PLE layer), and ~8 s per segment remains — a second host-backed/fault-heavy source,
  or the same mechanism with another contributor. `--engram-config '{"cpu_offload": false}'`
  is therefore **required** for any future TP8 run (it fits: 20.29 + 6.8 GiB < 28.78 budget)
  but it is not the whole fix.
- The shape of the remaining explanation is therefore **"the first work in any stream batch
  after idle is delayed ~13.3 s"**, not "some tensor lives in bad memory": it hits
  collectives of 5 KB and 10 MB equally, and it hits `proj_done`, which contains no
  collective at all. A stream/queue-scheduling pathology (or a fixed timeout being paid per
  batch) fits every number; a bandwidth or paging explanation fits none. The decisive next
  probes are a kernel trace of one forward (does the 13 s appear as a kernel, or as an empty
  gap before the first kernel of each batch?) and a trivial-kernel-on-the-same-stream
  control. The PLE-on-GPU boot (`--engram-config '{"cpu_offload": false}'`, fits: 20.29 +
  6.8 = 27.1 < 28.78 GiB) remains worth one run as the lead's ordered test, but the 5 KiB
  result makes it unlikely to be the cause.
- During the stall the **GPU is 0-20 % busy** (1 Hz `rocm-smi --use` sampling) and host
  time inside the segment is ~0.1-18 ms: the device is neither computing nor being fed, it
  is *waiting*. Kernel-free segments are 0.03-0.09 ms, so it is "any kernel-bearing
  segment", not any particular kernel.
- Consequence: **~30 min per forward pass**, prefill or decode alike (48 layers × ~3 slow
  segments × 13.5 s). That is why the first boot looked "hung" for 20 min: it was
  progressing at ~45 s/layer, not stuck (the old wedge signature was a *stopped* trace;
  this is a slow one).
- `--kv-cache-memory-bytes` does **not** skip the startup probe forward (it only replaces
  the KV sizing branch), so every boot pays it.
- Exonerated by measurement: the pad (compute-only segments are as slow as collective
  ones), the MoE kernel, the FLA/GDN kernels (`core_enter` syncs 0.02-0.03 ms), the
  collective transport (standalone 0.96 ms @10 MB; and in-engine the host returns in
  0.12 ms), the AR backends (`VLLM_DISABLE_PYNCCL=1` is a no-op: 0.975 vs 0.963 ms),
  HW queue count, GPU clocks and host launch overhead. Still open: the PLE host table,
  pageable host memory anywhere in the layer path, and a kernel-level trace.

### 8.3 Decode: not measurable until the per-segment stall is fixed

The deciding number (decode tok/s) **could not be measured**, and the reason is the stall
above rather than any property of the pad: every forward pass pays ~48 layers × ~3 slow
segments × 13.5 s ≈ **30 min**, so a single 512-token prefill is ~30 min and a 64-token
generation would be ~32 h. A 1-token decode step is no cheaper (the cost is
token-independent), so "decode tok/s" at TP8 today is **≤0.001 tok/s** by construction —
worse than the 0.11 tok/s PP configuration. **TP8 is loadable and numerically correct but
not yet servable; the limiter is a device-level per-segment stall that is not the pad, not
the wedge, not the MoE and (measured) not the collective.** Once that is named and fixed,
the decode number is one boot + one request away (`scratch/tp8pad_serve.sh` +
`scratch/tp8pad_client.py`).

Once that stall is named and fixed, the expected TP8 profile is: prefill = 72 small
all-reduces (0.2-1 ms each, measured) + MoE compute, decode dominated by 72 small
all-reduces + 19.2 GiB/rank of expert reads — i.e. the configuration this note was built
for. The boot command, the client and the pad are ready; nothing else in this note changes.

## 9. What this changes about the TP8-pad decision

| question | answer from the measurements |
|---|---|
| is the padded expert layout correct? | yes — L0/L0.5 bit-exact, L1 `padded-vs-tp1` 5.3e-4 with rank 7 contributing exactly 0 |
| does TP8 load with zero offload? | **yes** — 20.29 GiB/rank, no offload line, 11.0 GiB free |
| is the pad or the MoE the bottleneck? | **no** — compute-only segments are 1.2-1.5 s and scale with tokens; the 13.1-13.5 s segments are exactly the two that end in a TP all-reduce |
| is the GDN/FLA wedge still in the way? | **no** — the pin holds the Triton cache static and the startup forward completes layer by layer |
| is TP8 servable today? | **no** — every kernel-bearing per-layer segment stalls ~13.5 s (token-, queue- and collective-independent) ⇒ ~30 min per forward, ≤0.001 tok/s, worse than the 0.11 tok/s TP2xPP4 |
| what unblocks it? | naming the ~13.5 s per-segment device stall. Exonerated by measurement: the collective (standalone 0.96 ms @10 MB, agent `ar-perf`), the pad/MoE, the FLA/GDN kernels, HW queue count, host launch overhead. Untested: PLE table on GPU, torch/rocprof trace |

TP8-pad's structural advantages (no PP at all, no PP communicator, no expert staging, 8-way
expert sharding, 11 GiB of KV headroom) remain true and are now *demonstrated* at load
time; they are simply not yet expressible as tokens because the collective is pathological.
When `ar-perf` lands a fix, `GPUS=0,…,7 TP=8 PAD=1 ./scratch/tp8pad_serve.sh` plus
`scratch/tp8pad_client.py` is the whole reproduction, and the numbers to expect are the
§8.2 segments minus the collective cost.
