# 33 — MoE expert prefill: wide-token-tile Q8_0 grouped GEMM (measured negative)

Owner: `moerepack` (mission: close the 4k-prefill gap, vLLM 1668 t/s vs llama.cpp
2190 t/s at pp4096). **Phase 1 complete, measured on one MI50 in the probe lane
(2026-12-14 23:35, GPU exclusive to this probe).**

## 0. Bottom line

1. **The wide-token-tile grouped MoE kernel is a clean negative for Q8_0.** The
   already-compiled `ggml_moe_prefill_32/64` is **1.11x-1.43x slower** than the
   shipped 8-token tile on the real TP8 shapes at every M (M=512, 2048, 4096),
   yet **bitwise identical** — a correct reschedule that loses. It only wins at
   OR-padding-disabled-for-routing: with 64 hot experts (not our router's
   regime) tile 64 beats legacy 1.41x on w1 and 1.11x on the chain. Do not wire
   it; no e2e boot was spent on it.
2. **The expert MoE GEMM is ~24.5 % of the 4096-token prefill step, not the
   dominant term.** Measured chain: 12.52 ms/layer x 48 = **601 ms of the
   2455 ms** step (w1 366 ms, w2 192 ms, silu 19 ms, reduce 21 ms, align 4 ms).
   The `Y.zero_()` fills inside the op are 14.8 ms = 0.6 %. Dense GEMM is
   ~10 % (cross-checked from the shipped repack arm's +3.57 % at a +37 % kernel
   gain). So **~65 % of the step is attention / GDN / PLE / HC / collectives /
   launch overhead**, and even a 2x expert GEMM would only be +12 % prefill
   (0.76x -> 0.85x vs llama.cpp). The 4k-prefill gap is not in the expert GEMM.
3. The legacy MoE kernel runs at **45-48 % of the 769 GB/s HBM roof** (367 GB/s
   w1, 349 GB/s w2), i.e. there is ~350 ms of headroom inside the 25 % (worth up
   to +14 % prefill if fully recovered). The only MoE-side lever left is a
   better canonical-layout load pipeline, not a token tile (see §6).

Target kernel: the routed-expert grouped GEMM of the Q8_0 MoE layers, i.e.
`_C::ggml_moe_a8` with `block_size=0` (legacy `moe_q8_0`, `MOE_X_Q8_0=8`,
`MOE_Y_Q8_0=128`, 512 threads) and, as the candidate, the already-compiled
wide-token-tile kernel `ggml_moe_prefill_32/64` (`TOKEN_TILE` 32/64 x 64 rows,
256 threads), gated off for Q8_0 in Python.

At TP8 the per-rank expert shapes (with `VLLM_GFX906_MOE_PAD_INTER`, local
intermediate 96) are:

| tensor | shape per rank | Q8_0 row bytes | K blocks |
|---|---|---|---|
| `w13` (gate+up) | `[E=512, 192, 2560]` | 2720 | 80 |
| `w2` (down) | `[E=512, 2560, 96]` | 102 | 3 |

routing: M tokens x top_k=10 over 512 experts (prefill chunk M <= 4096).

---

## 1. The roof argument (what it predicted, and what happened)

A grouped MoE GEMM that processes `T` routed rows per weight read has arithmetic
intensity `2*T*32/34 ~= 1.88*T` FLOP per weight byte; at the measured 769 GB/s
HBM read ceiling the per-GPU weight-bandwidth roof is 11.6 TFLOPS at T=8, 46.3
at T=32, 92.6 at T=64. Expert FLOPs per 4096-token prefill at TP8 are 23.2 TFLOP
aggregate = 2.90 TFLOP/rank (padded), and the legacy tile reads each expert's
rows once per 8 routed tokens (10 reads per expert at ~80 routes/expert).

The prediction was a fork in the road: legacy at the roof (~700+ GB/s, chain
~250 ms = 10 % of prefill) => wide tile worth +6-7 % at best; legacy far off the
roof => wide tile the big lever. **The measurement landed in between and then
refuted the second half:** the legacy kernel is at 45-48 % of the roof, but the
wide tile is *slower still* because it is not bandwidth-bound at all — it
achieves 4-6 TFLOPS (8-12 % of the 51.8 TOPS dot4 peak) and 10-13 % of the byte
roof. The wide tile's per-token activation staging and inner loop cost more than
the weight traffic it saves. It was designed/tuned for Q4/Q5/IQ formats; Q8_0
(2x payload per block, and a K=96 down projection = 3 blocks) is its worst case.

## 2. Phase-1 probe (built, ran, artefacts)

`kernels/gfx906_moe/prefill_tile_probe.py` — one GPU, torch only, no vLLM engine,
no rebuild. It drives the **already-compiled** ops through `torch.ops._C`:
`ggml_moe_a8` (type 8) with `block_size=0/32/64` on identical inputs,
`torch.ops._moe_C.moe_align_block_size` (inlined, because `import vllm` segfaults
in a bare container — notes/14 3.2), `ggml_silu_and_mul_quantize_row_q8_1`,
`moe_weighted_sum`. Tiles are interleaved within each rep; w1/w2 are the real
shapes above with valid synthetic Q8_0 weights; the numeric check compares wide
vs legacy on identical inputs. Runner: `kernels/gfx906_moe/run_prefill_probe.sh`
(lease, no-engine guard, drun device fallback, CSV under `results/kernel/moe/`).

Raw data:
`results/kernel/moe/prefill-tile-20261214-2335/` (run 1),
`...-2340/` (run 2, numeric check), `...-2343-skew/` (skew routing).

## 3. Measurements

### 3.1 M=4096 (the S2 prefill chunk): per layer, per GPU, median of 5 runs

| tile | align | w1 | w1 GB/s (%roof) | w2 | w2 GB/s (%roof) | silu | reduce | chain | x48 layers |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8 (shipped)** | 77 us | **7 623 us** | **367 (48 %)** | **4 004 us** | **349 (45 %)** | 389 us | 426 us | **12 520 us** | **601 ms (24.5 %)** |
| 32 | 75 us | 9 192 us | 87 (11 %) | 7 783 us | 52 (7 %) | 390 us | 442 us | 17 882 us | 858 ms (35 %) |
| 64 | 76 us | 6 962 us | 76 (10 %) | 6 050 us | 44 (6 %) | 390 us | 450 us | 13 927 us | 668 ms (27 %) |

TFLOPS: legacy w1 5.3 / w2 5.0; tile 32 4.4 / 2.6; tile 64 5.8 / 3.3.
Grid/waves @1 block/CU: legacy w1 2x5355 = 10 710 blocks (178.5 waves), w2
20x5355 = 107 100 blocks (1 785 waves); tile 32/64 w1 3x1540 / 3x1008, w2
40x1540 / 40x1008. Padding waste: legacy 4.4 %, tile 32 16.9 %, tile 64 36.5 %.

### 3.2 Other M (chain us per layer; legacy / tile 32 / tile 64)

| M | legacy | tile 32 | tile 64 | note |
|---:|---:|---:|---:|---|
| 512 | **2 238** | 5 441 | 5 324 | padding 26 / 69 / 84 %; wide 2.4x worse |
| 2 048 | **6 851** | 11 161 | 7 375 | padding 8 / 34 / 38 % |
| 4 096 | **12 520** | 17 882 | 13 927 | the shipping 4k chunk |
| 4 096 skew64 | 11 912 | 15 988 | **10 632** | 64 hot experts: tile 64 wins on w1 (5 135 vs 7 253 us) and on the chain; w2 still loses |

Repeatability: run 1 vs run 2 at M=4096: w1 7 623.8 / 7 623.2 us, chain
12 539.9 / 12 519.9 us (<0.2 %).

### 3.3 Numerics

Wide vs legacy, identical inputs, every M: **bitwise identical** for w1 and w2
(`maxabs = 0.0`, `rms = 0.0`). The wide tile is a pure reschedule (same dp4a
products, same fp32 accumulation order) — so the loss is scheduling, not
semantics.

### 3.4 Fills inside the op

`ggml_moe_a8` does `Y.zero_()` on its output before the GEMM: w1 `[M*topk,192]`
fp16 = 27 us (575 GB/s), w2 `[M*topk,2560]` fp16 = 281 us (745 GB/s) at M=4096.
Per layer 0.31 ms, x48 = **14.8 ms = 0.6 % of the 2455 ms prefill**. Confirmed
not a factor (the 98 %-fill trace was the 2-layer dummy, §5).

## 4. Decision

**Do not wire the wide tile for Q8_0.** No e2e A/B was run (lead's rule: no win
on the probe => no engine time), nothing was committed, and the patch in
`scratch/wt-moerepack` stays a default-OFF, unmerged record: it adds
`VLLM_GFX906_MOE_PREFILL_TOKEN_TILE` = `0`/unset (legacy), `32`/`64` (force), or
`auto` (density rule: the largest tile whose expected padding
`(tile/2)/(routed_tokens/experts)` stays under `_MOE_WIDE_TILE_PAD_BUDGET`;
`_MOE_WIDE_TILE_CHOICES = (64, 32)`, so M=512 keeps legacy, M=2048 -> 32,
M=4096 -> 64). It is correct (bitwise) and it runs, but it is slower, so it
should not be enabled even in `auto` form. The only scenario where `64` paid was
64-hot-expert routing, which the model's router does not produce at 4k tokens.

## 5. Retracted leads (do not re-chase)

* **"The wide token tile is the prefill lever."** Measured: 1.11x-1.43x slower
  at every M on Q8_0, bitwise identical. The kernel's cost is activation
  staging/inner-loop, not weight bytes. (This note's own hypothesis, kept for
  the record.)
* **PR #21698's two-phase `load_tiles_q8_0`** (MI50 pp512 +28.6 % etc.) targets
  a loader our repacked path does not use: `mmq_mi50.cuh` already loads
  VRAM -> registers (`pw_lo/pw_hi/pw_d` in `load_w`) then registers -> LDS
  (`store_stage`), with the next tile prefetched between the syncs. The
  single-phase `load_tiles_q8_0` (`vecdotq.cuh:1035`) is used by the *canonical*
  dense MMQ and by the MoE prefill kernels — so re-expressing the two-phase
  pattern there is still a legitimate (small) MoE-side lever for the 350 ms of
  bandwidth headroom, but it is a 25 %-of-prefill axis, not the main one.
* **The "fills dominate prefill" trace** (`/tmp/p8d`) is the `qwen4exp-dummy`
  model: 2 layers, hidden 256, 4 experts, `--load-format dummy`, TP2,
  max-num-batched-tokens 512 (`logs/dummy4exp2.out`). Its 268 MB x 244 FillFunc
  bursts cannot be real-model buffers; the real-model traces on disk
  (`/tmp/prof`, TP1xPP8, 48-layer config) contain zero FillFunc kernels.
  Real-path zeroing priced above is 0.6 % of prefill.

## 6. What is left / where the 4k gap actually is

Measured prefill budget for the 2455 ms / 4096-token step (per rank):

| component | time | share | source |
|---|---:|---:|---|
| expert MoE chain (w1+w2+silu+reduce+align) | 601 ms | 24.5 % | this probe, 12.52 ms/layer x 48 |
| dense Q8_0 prefill GEMMs | ~250 ms | ~10 % | notes/13 (1948 ms TP1 / 8) cross-checked by the repack arm: +3.57 % e2e at +37 % kernel gain => 9.6 % share |
| attention (QSA) + GDN chunked prefill + PLE + HC + collectives + launches | ~1.6 s | ~65 % | residual; not yet decomposed per op |
| fills | 15 ms | 0.6 % | measured §3.4 |

Implications, in value order for the 1668 -> 2190 t/s gap:
1. **Decompose the 65 %.** A per-op prefill profile of this exact config (one
   torch-profiler boot with CPU activities, or cheap per-family CUDA-event
   timers) is now the highest-value measurement; the expert GEMM cannot move
   the number more than ~+12 % even at 2x.
2. The MoE-side residual is bandwidth inefficiency, not the tile: 45-48 % of
   the 769 GB/s roof, ~350 ms headroom (<= +14 % prefill). A canonical-layout
   two-phase load (PR #21698 shaped, §5) is the contained experiment.
3. `w2` (the down projection, K=96) is the worse half (349 GB/s, 192 ms): only
   3 K-blocks per row, so per-tile overhead dominates. If anyone revisits the
   MoE GEMM, split the tile choice per projection (w1 vs w2) instead of a
   single token tile.

## 7. Remediation / reproduction

```bash
# probe (one GPU, ~2.5 min, no engine): lease -> run -> release
bash kernels/gfx906_moe/run_prefill_probe.sh                     # M=512,2048,4096
M=4096 REPS=3 ROUTING=skew64 bash kernels/gfx906_moe/run_prefill_probe.sh
# CPU-only plan (no GPU): the exact routing/padding/grid the run will see
./infra/drun.sh --gpus none -- bash -c 'cd .../ && /opt/venv/bin/python \
  kernels/gfx906_moe/prefill_tile_probe.py --dry'
```

The dispatch patch (default OFF, unmerged) is in `scratch/wt-moerepack` as
`git diff`; it needs no rebuild because `ggml_moe_prefill_kernel<32|64, *, 8>`
is present in the shipped `_C.abi3.so` (verified with `nm`), but it is not to be
enabled: the kernel is slower.

## 8. Attacking the 65 % residual (the redirect; Phase 2)

### 8.1 The measured prefill ledger so far (per rank, 4096-token step, 2455 ms)

| component | ms | share | source |
|---|---:|---:|---|
| expert MoE chain (w1+w2+silu+reduce+align) | 601 | 24.5 % | measured L1 probe, §3 |
| dense Q8_0 prefill GEMMs (TP-sharded) | ~240 | 9.8 % | notes/13 TP1 aggregate 1948 ms / 8, cross-checked by the dense-repack arm's +3.57 % at +37 % kernel gain |
| **HC fp16 replicated GEMMs (96 mixes)** | **~250-400 (roofline 200)** | **10-16 %** | 5.3 TFLOP/rank at 26.4 TFLOPS peak, 50-100 % efficiency; **not covered by the Q8 dense-repack arm**; to be confirmed from P4 `rocblas/Cijk` |
| fills (`Y.zero_` etc.) | 15 | 0.6 % | measured L1 probe |
| **unattributed residual** | **~1200-1350** | **~50-55 %** | 2455 minus the above |

Dense breakdown at M=4096 (measured, `results/kernel/mmq/2026-12-13/agg_M4096.csv`,
TP1 canonical): GDN projections 2560x10240 x37 472.6 ms; 6144x2560 x48 351.0 ms;
2560x12288 (QSA q) 189.5 ms; shared expert 117 ms; PLE 215+54 GFLOP inside the
37/1 rows; lm_head 40.2 ms; and the HC Q8 shapes 10240x320 x96 + 320x10240 x96
+ 10240x4 x96 = 311.4 + 200.1 + 148.2 ms.

**Correction (important): the HC numbers above are NOT what the engine runs at
prefill.** The HC projections are constructed as *unquantized* vLLM Linears
(`MergedColumnParallelLinear(..., quant_config=None)` and
`input_mix_weight_up = ReplicatedLinear(...)`), and the GGUF loader expands
their checkpoint Q8_0 blocks to **fp16**; `_hc_q8_enabled()` defaults to
`VLLM_QWEN4EXP_HC_Q8=0`, so the packed-Q8 path is decode-only (hc-opt's work)
and the Q8 shapes in the aggregate above are hypothetical for prefill. With
`disable_tp=True` the HC weights are **replicated on every rank**, and prefill
runs, per mix, `[4096,10240] x [10240,336]` (down+inject merged, padded 324->336)
plus `[4096,320] x [320,10240]` (up): **5.3 TFLOP per rank per prefill** — the
single largest per-rank GEMM family, ahead of the expert MoE (2.9 TFLOP) and the
TP-sharded Q8 dense set (3.9 TFLOP). Roofline at the 26.4 TFLOPS fp16 peak is
~200 ms/rank; 50 % efficiency gives ~400 ms, i.e. this is a 8-16 %-of-prefill
suspect that the dense-repack arm could not touch (that arm only covers Q8_0
MMQ tensors). It must show up in P4 as `rocblas/Cijk` kernels; confirm there.
The latent Q8 inject pathology (N=4 at 0.22 TFLOPS) only becomes a prefill cost
if/when `VLLM_QWEN4EXP_HC_Q8=1` is enabled for prefill (hc-opt's decision).

### 8.2 The residual's suspects, with real shapes and FLOP bounds

Model config from the GGUF metadata (`scratch/gguf_reader.py meta`): 48 layers
= **36 GDN + 12 QSA** (pattern 3+1), hidden 2560; GDN: `ssm.inner_size=6144`,
`state_size=128`, `group_count=16`, `time_step_rank=48`, conv kernel 4, qkv
output 10240 (=2x2048 q/k + 6144 v); QSA: 24 heads x 256, kv 2 x 256, indexer
4 x 128 with top_k 2048 / compress 4, q output 12288 (=q+gate), attn_output
6144->2560; HC: count 4, low_rank 320 (hyper hidden 10240, down/up/inject as
above); PLE: one layer (`ple.layers=[1]`), ngram 3, 8 heads/ngram, embed 160,
54.4 GB host table.

FLOP bounds per rank per prefill (order of magnitude, to rank the suspects):
* **GDN chunked delta rule** (36 layers): ~18 GFLOP/layer (chunk 64; kkt, w/u,
  state h, fwd_o) = ~660 GFLOP; TP-sharded heads (48 -> 6) => ~83 GFLOP/rank.
  At a sane 5-10 TFLOPS that is 8-17 ms/rank — **cannot explain 1.6 s unless the
  Triton kernels run 20-100x off their roof**, which this stack has form for
  (notes/20/21: FLA autotune storm, conv launch hazard).
* **QSA sparse attention + indexer** (12 layers): causal T^2/2 x 24 heads x 256
  = ~103 GFLOP/layer TP1 => ~155 GFLOP/rank sharded; 30-80 ms at 2-5 TFLOPS.
* **HC non-GEMM Triton chain** (96 mixes): norms/silu/gate-mix/combine; ~4
  passes x 4096 x 10240 fp16 = ~32 GB traffic => ~42 ms at the byte roof.
* **Collectives**: 96 all-reduces x [4096,2560] fp16 = 21 MB each => 2 GB/rank
  per prefill; 10-50 GB/s PCIe => 40-200 ms (the wide unknown).
* **Launch/elementwise/index/copy**: decode measured ~11 us/launch; prefill
  kernel count is several thousand => tens of ms, not seconds.
* **PLE host gather**: 4096 tokens x 160 x 2 B = 1.3 MB => negligible.

So the arithmetic bounds say: none of the families' *FLOPs or bytes* can add up
to 1.6 s at plausible efficiency; the residual is therefore either (a) Triton
kernels running far off their roofs (GDN/QSA/HC chains), (b) collective/host
stalls, or (c) kernel-count/launch overhead. That is a measurement question, and
it is being answered by `profile-decode`'s P4 trace: one 4096-token prefill,
CUDA activities, all 8 ranks.

### 8.3 Tooling built for the 65 % (CPU, no engine)

* `bench/analyze_prefill_profile.py` — family classifier + burst picker for the
  P4 trace: fill/zero, allreduce/nccl, collective/p2p, expert moe, gguf
  gemm/gemv, rocblas gemm, triton matmul, qsa attention, qsa indexer, gdn
  chunked, gdn conv/scan, ple, hc, norm, rope, elementwise/copy, sampling,
  other; prints calls/GPU-ms/share/calls-per-layer and **GPU busy vs span**
  (the span−busy gap is the host/launch/stall component). `--burst auto` picks
  the burst with the most non-allreduce GPU time and prints a map of all bursts
  first (needed when the profiler window contains warmup requests); verified
  end-to-end on an old trace. This turns P4 into the ranked table asked for,
  with no extra boot.
* `kernels/gfx906_moe/hc_prefill_probe.py` + `run_hc_probe.sh` — the HC
  fp16-vs-Q8 prefill probe (M=512/2048/4096): fp16 merged down+inject
  `[M,10240]x[10240,336]`, split 320/4, up `[M,320]x[320,10240]`, the four
  elementwise HC ops, and the latent Q8 arms through the shipped
  `ggml_mul_mat_a8` (canonical Q8_0 `[N,K/32*34]`, N=324 and padded 336, inject
  4, up [10240,340]) — each with TFLOP/s, GB/s, % of the 26.4 TFLOPS fp16
  roofline and the x96 extrapolation vs 2455 ms. Roofline for the live fp16
  pair: 2.08 ms/mix -> 200 ms/rank (8.2 % of prefill) at 100 % peak. Written,
  dry-run clean; first GPU run segfaulted at device init with the full
  `import vllm` in a single-visible-GPU container (extension-only import chain
  passes CPU-only), so the wrapper now runs extension-only arms first under the
  engine-proven `--gpus all` + in-process device selection. Awaiting a probe
  gap (QM sequencing; not urgent vs P4).
* A working way to drive the real model modules standalone on one GPU without
  the engine: in a bare container `import vllm` works, and
  `vllm.model_executor.layers.fla.ops.chunk`, `...qwen4_exp.amd.ple_layer`,
  `...amd.qsa`, `...amd.hyperconnection` all import (verified CPU-only with a
  sys.modules stub for `vllm` if needed), so per-family L1 probes at
  [4096-token] shapes can be written without a 188 GB load. (The earlier
  segfault was specific to importing `...fused_moe.moe_align_block_size` after
  preloading `_C`; the model/ops modules themselves are fine.)
* `torch.ops._rocm_C.qwen4exp_hc_mix` / `qwen4exp_hc_mix_q8` and
  `torch.ops._C.ggml_mul_mat_a8` are directly drivable for the HC and dense
  families.

### 8.4 Ranked next actions

1. **P4 trace attribution** (profile-decode, in flight): family ms/share +
   busy-vs-span. If `gdn chunked` (or any family) > 300 ms, L1-probe exactly
   that function next; the analyzer hands over the exact kernel names.
2. **HC inject GEMM** (148 ms at TP1 = 18.5 ms/rank, 0.22 TFLOPS): 96 calls of
   N=4 K=10240 per prefill — a measured pathology independent of the trace;
   candidates are fusing it into the HC mix or a GEMV-style kernel.
3. **MoE bandwidth residual** (601 ms at 45-48 % of roof): two-phase
   `load_tiles_q8_0` re-expression (PR #21698 shaped) is the contained
   experiment, worth up to +14 % prefill if the 45-48 % can be recovered —
   third priority per lead.

### 8.4b MEASURED: the HC prefill chain is 335.9 ms = 13.7 % of the step

Probe: `kernels/gfx906_moe/hc_prefill_probe.py`, one MI50 probe lane, M=4096,
median of 5, raw `results/kernel/moe/hc-prefill-20261214-2356/hc_prefill_probe_M4096_core.csv`.
fp16 = the engine's live path (the GGUF loader expands the checkpoint Q8_0 HC
tensors to fp16; `VLLM_QWEN4EXP_HC_Q8` is off and decode-only); Q8 = the same
shapes through the shipped `torch.ops._C.ggml_mul_mat_a8` on canonical Q8_0
`[N, K/32*34]` weights.

| arm | per call | TF | % fp16 roof | x96 mixes / prefill |
|---|---:|---:|---:|---:|
| fp16 down+inject merged `[4096,10240]x[10240,336]` | 2115.7 us | 13.3 | 50 % | 203.1 ms |
| fp16 up `[4096,320]x[320,10240]` | 1383.2 us | 19.4 | 74 % | 132.8 ms |
| **fp16 pair (engine path today)** | **3498.9 us** | — | **60 %** | **335.9 ms = 13.7 %** |
| fp16 split down `/ inject` (320 / 4) | 2207.4 / 1375.4 us | 12.2 / 0.2 | 46 / 1 % | splitting is strictly worse than merged |
| Q8 MMQ merged 324 / padded 336 | 3998.1 / 3988.5 us | 6.8 | 26 % | padding 324->336 costs nothing |
| Q8 MMQ inject alone N=4 / up | 2302.1 / 2202.2 us | 0.1 / 12.2 | 1 / 46 % | — |
| **Q8 MMQ pair (if prefill used packed Q8)** | **6200.3 us** | — | — | **595.2 ms = 24.2 % (1.77x SLOWER than fp16)** |

Consequences:
* The live HC prefill chain is **336 ms of the 2455 ms step (13.7 %)**, at 60 %
  of the fp16 roofline (200 ms at 100 %) — so at most ~136 ms (5.5 %) of *kernel*
  headroom remains in the HC GEMMs even with a perfect kernel, before the
  elementwise chain (byte-traffic estimate ~90-105 ms, not measured; the full
  `import vllm` elementwise harness segfaults in a plain GPU container).
* **Q8 prefill is a pessimisation through the shipped MMQ path** (595 vs 336 ms,
  +10.5 % prefill). hc-opt's Q8 lever stays decode-only unless a fresh prefill
  dp4a kernel beats the fp16 pair's 13.3 / 19.4 TF. The earlier "10240x4 inject
  at 0.22 TFLOPS, 148 ms" claim applies only to the *split* form; the engine's
  merged 336-wide down+inject absorbs it (merged 2116 us vs 2207+1375 split).
* Decision (hc-opt, on this table): **no prefill MMQ reroute** — its
  `VLLM_QWEN4EXP_HC_PREFILL_Q8` arm is dropped from the patch; Q8 stays
  decode-only. The fp16 pair (13.3 / 19.4 TFLOPS, 60 % of roof) is the prefill
  ceiling cited for the HC family. The four HC elementwise ops remain
  unmeasured (~90-105 ms by byte traffic); the full-`import vllm` harness
  segfaults in a plain GPU container, so that needs a boot-like environment.
* Budget update: expert MoE 601 (24.5 %) + HC fp16 measured 336 (13.7 %) +
  Q8 dense ~240 (9.8 %) + fills 15 (0.6 %) = ~1192 ms (48.6 %), leaving
  ~1260 ms (~51 %) for GDN chunked / QSA / collectives / other elementwise /
  launch overhead — to be attributed by the P4 trace.

### 8.5 Addendum — replicated-HC work is a throughput term, not a c1-TTFT term

(as corrected by `shard-strategy`; fold into notes/44)

The HC prefill GEMMs are replicated per TP rank (§8 above): 96 mixes x 55 GFLOP
at M=4096 = **5.28 TFLOP per rank per 4096-token pass when a rank owns all 48
layers**, i.e. 200 ms at 100 % of the 26.4 TFLOPS fp16 peak, 270-400 ms at
50-75 %.  Under PP the same arithmetic is a **system-aggregate** effect, not a
single-request TTFT effect:

* TP8: 8 ranks x 5.28 = **42.2 TFLOP** of replicated HC work per prefill pass.
* TP2xPP4: 8 ranks x 1.32 = **10.6 TFLOP** (4x less aggregate).
* But one request traverses the 4 PP stages serially: per-rank critical path
  = 4 x (1.32 + D) = 5.28 + 4D, where D is the per-rank TP-sharded dense work
  per stage (12 layers x 1/2 = 48 layers x 1/8, i.e. the same D as TP8). So at
  **c1 the HC term is a wash (5.28 either way) and the sharded-dense term is 4x
  worse** — single-stream prefill TTFT should get worse, not better.
* The 4x HC reduction shows up as **prefill throughput** only when
  `max_concurrent_batches = pp_size = 4` batches are in flight (the aggregate
  replicated work per pass drops 4x). It is a c8 / concurrent-prefill metric.

So any layout claim must say "aggregate replicated-HC work per prefill pass
drops 4x (a throughput term); c1 TTFT does not benefit because PP serialises
the stages". A follow-up concurrent-prefill measurement on the winning layout is
the way to cash it in.

## 9. P4 measured prefill family table (the ranked answer to "what is the 65 %")

Source: `profile-decode`'s P4 trace — one 4096-token prefill (1 output token) on
the adopted two-flag env (`VLLM_GFX906_Q8_MULTIVEC=1` +
`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`), `.so` `b4fe2226cb37`, rank0:
`results/2026-12-14/decode_profile/P4_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1797268061719909580.pt.trace.json.gz`
(8 ranks in `/tmp/pd`). Unprofiled 4096-token TTFT control, same boot:
**2452.8 ms**. Trace: 3519 kernels on ONE stream, no overlap; busy_sum 2782.3 =
busy_union 2782.2 ms; span 3109.0 ms; profiled TTFT 3114.3 ms.

### 9.1 How to read the trace (two corrections that matter)

* **The 99-collective long tail is peer-arrival skew, not transport.** 68 calls
  are 0.31-2.8 ms (median 2.24, total 142.4 ms); 31 calls are 3.4-34.0 ms
  (total 418.2 ms) and are interleaved per-layer ARs whose duration includes
  waiting for the slowest rank under profiler-induced launch jitter.
  Proof (profile-decode): replacing all 99 collectives by the 2.24 ms median
  gives 2782.3 - 560.6 + 99*2.24 = **2443.6 ms ~= unprofiled TTFT 2452.8 (0.4 %)**.
  So the honest AR share is **~222 ms (9.1 %)**, not 560.6 ms, and the honest
  device time of the step is **~2444 ms**. (This also explains busy_sum > TTFT:
  the AR kernel durations absorb the skew; it is not kernel inflation.)
* Family shares below are against the **2444 ms** honest device time; the raw
  trace GPU ms are given so the two views are both auditable. Reconciliation
  with profile-decode's `pd_breakdown.py`: cross-tab in `/tmp/pd/prefill_reconcile.txt`;
  expert-moe 630.1 vs L1 601 ms agrees within 5 %; fill 19.1 vs 15 ms agrees.

### 9.2 The ranked table (4096-token prefill, per rank, measured)

| # | family | trace GPU ms | honest ms | share | calls | key kernels (calls x ms) | efficiency vs own roof |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | **expert MoE** | 630.1 | 630 | **25.8 %** | 674 | `moe_q8_0<true>` 48x7.30=350.3; `moe_q8_0<false>` 48x3.65=175.2; `moe_weighted_sum` 21.6; `silu_and_mul_quantize` 18.3; `quantize_q8_1` 56.6 (shared with dense); align/topk 6.5 | w1+w2 45-48 % of 769 GB/s byte roof; L1 601 ms |
| 2 | **rocblas fp16 GEMMs** | 610.0 | 610 | **25.0 %** | 337 | **HC down+inject 354.7 (97x3.66) + HC up 145.1 (96x1.51) = 499.8 (20.4 %)**; router 46.3 (48x0.96); GDN out_proj (fp16) 40.8 (48x0.85); shared-expert fp16 23.1 (48x0.48) | HC down 7.7 TF vs L1 13.3 TF; HC up 17.8 TF (67 % roof); router 11.1 TF |
| 3 | **QSA attention** | 312.7 | 313 | **12.8 %** | 98 | **`_qsa_sparse_paged_gqa_splitk` 12x24.65 = 295.8**; `_qsa_mqa_paged_rows` 12x1.03=12.4; indexer/prepare ~4.5 | **0.78 TF useful / 1.08 TF padded per GPU (19.34 GFLOP/layer useful, 25.8 all-pairs) = 3-4 % of fp16 peak; issue efficiency ~17 % — spill+latency bound** (prefill-attn: 256 VGPR + 968 B spill + 32 KB LDS -> 4 wavefronts/CU; 2124 instr/warp-tile, 272 spill reloads). **2nd worst efficiency; single biggest kernel in prefill** |
| 4 | **Q8 dense MMQ (gguf)** | 313.1 | 313 | **12.8 %** | 292 | `mul_mat_q8_0<false>` 217x1.30=283.1; `<true>` 72x0.41=29.7 | ~12.6 TF avg = 73-84 % of the measured 15-17 TF MMQ -> near own roof |
| 5 | **all-reduce** | 560.6 | **222** | **9.1 %** | 99 | `ncclDevKernel_Generic_4`; 21 MB payload per AR x 96 | ~6-8 GB/s ring; structural (TP8, 2/layer); skew-corrected |
| 6 | **GDN chunked** | 213.2 | 213 | **8.7 %** | 312 | `chunk_gated_delta_rule_fwd_kernel_h` 36x4.14=149.0; `recompute_w_u` 36x0.78=28.2; `chunk_fwd_kernel_o` 36x0.49=17.5; `merge_16x16` 5.2; `kkt` 4.6; `scalar_sigmoid_mul` 6.3 | ~0.4 TF/GPU (~1 % peak) — 2nd worst |
| 7 | **HC elementwise** | 94.0 | 94 | **3.8 %** | 290 | `_hc_combine_norm` 95x0.70=66.8; `_hc_gate_mix` 97x0.26=25.3; `_hc_silu` 1.6 | combine_norm ~480 GB/s (62 % roof) |
| 8 | fill/zero | 19.1 | 19 | **0.8 %** | 517 | `FillFunctor<half>` 470x39 us=18.5; no big `FillFunc<int>` | retracts the 2.9 % estimate |
| 9 | elementwise/copy | 18.6 | 19 | 0.8 % | 683 | copy/index/vec | |
| 10 | gdn conv/scan | 4.8 | 5 | 0.2 % | 73 | causal_conv1d 2.8, post_conv 2.0 | |
| 11 | PLE | 2.9 | 3 | 0.1 % | 6 | `_ple_conv` 1.9, `_ple_gate` 0.7, lookup 0.2; its `ple_key` GEMM 16.8 ms sits in the Q8-dense row -> PLE layer 1 total ~21 ms (0.9 %) | |
| — | norm/rope/sampling/other | 3.3 | 3 | 0.1 % | ~86 | | |
| | **total** | 2782.3 | **2444** | 100 % | 3519 | | |

The 65 % residual is therefore **not one thing**: after the measured MoE (25.8 %)
and Q8 dense (12.8 %) + HC fp16 (20.4 %) + the other fp16 GEMMs (4.6 %), it is
**QSA sparse attention 12.8 % + all-reduce 9.1 % + GDN chunked 8.7 % + HC
elementwise 3.8 % + fills/elementwise/conv/ple ~2.4 %**.

### 9.3 Ratio-to-own-roof, ranked (who is furthest off -> next target)

| target | measured | own roof | ratio | headroom |
|---|---:|---|---:|---|
| **QSA sparse attention splitk** | 295.8 ms / 12 = 24.65 ms/layer | 19.34 GFLOP/rank/layer useful (25.8 all-pairs) => 0.78 / 1.08 TF vs 26.4 fp16 | **~3-4 %** (issue efficiency ~17 %) | up to ~250 ms; prefill-attn: 256 VGPR + 968 B scratch spill + 32 KB LDS, 272 spill reloads/warp-tile; `block_n=16` narrow-tile rule only covers group_size 8/12, TP8 group_size=3 falls through to bn=64/2 warps |
| **GDN chunked (chunk_h 149 + recompute 28 + fwd_o 17.5)** | 194 ms / 36 = 5.4 ms/layer | ~83 GFLOP/rank total => ~0.4 TF | **~1 %** | up to ~190 ms |
| **HC down+inject call-form gap** | 3.66 ms/mix x96 = 354.7 | L1 same FLOPs 2.12 ms/mix (13.3 TF, 50 % of fp16 roof) => 203 ms | **57 %** | **~147 ms (6.0 % prefill) for a GEMM call/layout fix, no new kernel** |
| MoE expert w1/w2 | 525.5 ms (48+48) | 45-48 % of byte roof | ~47 % | up to ~+14 % prefill (two-phase loader) |
| HC up | 1.51 ms/mix | L1 1.38 (19.4 TF, 74 % roof) | 92 % | ~12 ms |
| GDN out_proj / shared-expert fp16 | 40.8 + 23.1 | unknown, probably near roof | — | small |
| router F32 | 46.3 ms (48x0.96 = 11.1 TF) | ~fp32 peak if truly F32 | ~high | **not a prefill lever (1.9 %)** — its 240 MiB/token cost is a decode problem |
| fills | 19.1 ms | — | — | **not a lever (0.8 %)** |

### 9.4 Actionable conclusions

1. **HC down+inject GEMM call form: ~147 ms (6.0 % prefill) reclaimable without a
   new kernel.** The engine's `F.linear(xn, W[336,10240])` runs rocBLAS
   `MT128x64x16_SN` at 3.66 ms/mix; the identical FLOPs with a row-major
   `[10240,336]` operand (`torch.matmul` in the L1 probe) run at 2.12 ms/mix
   (13.3 TF, 50 % of fp16 roof). The up GEMM is close to its L1 best (1.51 vs
   1.38). Fix is a weight-layout/call-form change in the HC down projection
   (`notes/42`/`hyperconnection.py`, hc-opt) — needs a 30 s L1 A/B of
   `F.linear(x, W[336,10240])` vs `x @ W.T.contiguous()` / pre-transposed
   weight. (Note: `profile-decode`'s message labels the 354.7 ms `MT128x64x16`
   call as "HC up" and the 145.1 ms `MT128x128x32` as "HC down+inject"; the
   kernel order in the trace is `_hc_combine_norm` -> **Cijk MT128x64x16** ->
   `_hc_silu` -> **Cijk MT128x128x32** -> `_hc_gate_mix`, and the prefill code
   is down+inject before silu and up after, so 3.66 = down+inject (K=10240,
   N=336) and 1.51 = up (K=320, N=10240). That makes the L1 gap 1.73x on
   down+inject, not 2.6x on up.)
2. **QSA sparse attention is the largest kernel in prefill** (295.8 ms, 12.8 %,
   24.65 ms per QSA layer, 0.78 TF useful / 1.08 TF padded = 3-4 % of peak).
   prefill-attn's diagnosis: 256 VGPR + 968 B spill + 32 KB LDS -> 4
   wavefronts/CU; 2124 static instr/warp-tile (512 v_dot2, 272 spill reloads,
   305 s_waitcnt); 430M wave-instr/layer = 4.2 ms at 100 % issue vs 24.65 ms ->
   ~17 % issue efficiency, spill+latency bound. Per-rank shapes: q
   [4096,3,256], kv 1 head replicated 4x, no split-K at prefill (grid dims
   rows=4096, kv_heads=1, splits=1); `block_n=16` narrow-tile rule covers
   group_size 8/12 only, so TP8 group_size=3 falls through to block_n=64/2
   warps. Fix is in prefill-attn's hands (owner); not a dispatch tweak.
3. **GDN chunked** (213 ms, 8.7 %) is the second efficiency hole (chunk_h
   4.14 ms/layer at ~0.4 TF).
4. **All-reduce is 9.1 % honestly** (222 ms, 96 x 21 MB); the 20.1 % raw figure
   is profiling skew and must not be quoted. Layout (TP2xPP4: 2-rank rings,
   21 MB/rank vs 36.75 MB/rank, 24 AR/stage) or overlap are the levers.
5. **MoE**: 25.8 %, at 45-48 % of byte roof; the only MoE-side lever left is the
   canonical load pipeline (~+14 % prefill ceiling, not attempted).
6. **Not levers**: fills 0.8 %, router 1.9 % (prefill), PLE 0.9 %, HC elementwise
   3.8 % (at 60 % of roof).

## 10. GDN chunked diagnosis (213 ms = 8.7 % of prefill; launched with 24 CTAs of 128 threads)

### 10.1 What the engine actually launches (from the P4 trace args)

Shapes at TP8 (from checkpoint metadata + trace grids): GDN `attn_qkv` out
10240 = q 2048 + k 2048 + v 6144 at TP1, TP-sharded to q 256 (Hg=2 key heads),
k 256 (Hg=2), v 768 (H=6 value heads), head dim K=V=128, BT=64, 36 GDN layers,
T=4096 -> NT=64 chunks. The trace's kernel `grid`/`block` args (rank0, P4):

| kernel | calls | grid | block | CTAs | ms/call | total ms |
|---|---:|---|---|---:|---:|---:|
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 36 | **(4, 6, 1)** | (128,1,1) | **24** | 3.76-4.14 | **149.0** |
| `recompute_w_u_fwd_kernel` | 36 | (64, 6, 1) | (256,1,1) | 384 | 0.49-1.04 | 28.2 |
| `chunk_fwd_kernel_o` | 36 | (4, 64, 6) | (128,1,1) | 1536 | 0.46-0.52 | 17.5 |
| `merge_16x16_to_64x64_inverse` | 36 | (64, 6, 1) | (128,1,1) | 384 | 0.12-0.17 | 5.2 |
| `chunk_scaled_dot_kkt_fwd` | 36 | (64, 6, 1) | (128,1,1) | 384 | 0.10-0.16 | 4.6 |
| `chunk_local_cumsum_scalar` | 36 | (64, 6, 1) | (64,1,1) | 384 | ~0.00 | 0.3 |
| `scalar_sigmoid_mul_kernel` | 48 | (4096, 10, 1) | (256,1,1) | 40960 | 0.13 | 6.3 |

The h-kernel grid is `(cdiv(V, BV), N*H)` with the autotuner's chosen **BV=32,
num_warps=2, num_stages=2** (block 128 = 2 ROCm warps; the tuner only searches
BV in {32,64}, num_warps in {2,4}, num_stages 2-4, with stages=2 forced on
gfx906 by `_prune_chunk_delta_h_configs`). With 6 value heads at TP8 that is
**4 x 6 = 24 CTAs on a 60-CU GPU = 40 % of the CUs, one wave**, and each CTA
walks the **64 chunks serially** (`for i_t in range(NT)` in the kernel; the
state recurrence h_i = a_i h_{i-1} + k_i^T (u_i - w_i h_{i-1}) is sequential in
chunk index by construction).

### 10.2 The arithmetic

Per (value-head, V-tile) per chunk, the h-kernel does:
* `v_new = u - w @ h` : [64,128] x [128,BV] = 2*64*128*BV FLOP
* `h += k^T @ v_new`  : [128,64] x [64,BV] = 2*128*64*BV FLOP
so per layer: `NT * H * 2 * (2*BT*K*V) = 64 * 6 * 2 * 2*64*128*128 =
1.61 GFLOP` -> x36 = **58 GFLOP/rank** for the h kernel alone. Whole chunk
chain (kkt + solve + recompute_w_u + h + o) ~**3.6 GFLOP/layer** -> ~130 GFLOP
rank per prefill. At the 26.4-TFLOPS fp16 peak that is **4.9 ms**; the trace
measures **213 ms** -> **~0.6 TFLOPS = 2.3 % of peak** for the chain, and the
h kernel alone is 1.61 GFLOP / 4.14 ms = **0.39 TFLOPS = 1.5 % of peak**.
Per CTA: 67 MFLOP in 4.1 ms = **16 GFLOPS = 4 % of one CU's 440 GFLOPS**.

So the h-kernel is ~25x off the fp16 roof and runs with 36 of 60 CUs idle.
Two candidate mechanisms, which the L1 probe separates:
1. **Serial latency (not parallelisable by CTA count)**: 24 CTAs already fit in
   one wave; wall = per-CTA time = 64 sequential chunk steps x ~65 us per step.
   Then BV=16 (48 CTAs) / BV=8 (96 CTAs) would not reduce wall time (each CTA
   still walks 64 chunks), and H=24/48 would scale linearly with work; the only
   recovery is a different algorithm (two-pass chunk scan) or hiding behind
   other work.
2. **Per-CTA throughput / geometry**: if per-chunk cost scales with BV and the
   tl.dot shapes are too small to use the matrix cores well, then BV=16 halves
   per-CTA work at 2x the CTAs -> wall halves; or more warps per CTA help.
   Recovery = config change (BV/warps) -> cheap.

Head-count scaling (H=12/24/48 at fixed BV=32 -> grid 48/96/192) separates
"per-CTA serial latency" from "occupancy": if time(H) grows sub-linearly in H
(e.g. H=24 = 4x work takes ~2x time because 96 CTAs = 1.6 waves), the serial
loop dominates; if time is ~constant from H=6 to H=12, the 24-CTA one-wave
regime is latency-bound.

### 10.3 What the probe measures (kernels/gfx906_moe/gdn_prefill_probe.py)

At exact TP8 shapes (T=4096, H=6, Hg=2, K=V=128, BT=64), 1 GPU, no engine:
`chain_H6` = full `chunk_gated_delta_rule_fwd`; `h_H6_bv{32,16,8,64}w{2,4}` =
the h kernel under forced configs; `h_H{6,12,24,48}` = head-count scaling at
BV=32, w=2. Outputs: ms/layer, TFLOPS, % roof, CTAs/waves, x36 extrapolation vs
the trace's 149.0 / 213.2 ms. Wrapper `run_gdn_probe.sh` (1 GPU, lease,
`TRITON_LIBHIP_PATH` set like the engine launcher). Results appended below
when run (see s10.4).

### 9.5 HC down+inject / up GEMM call-form A/B — measured (the 147 ms fix is real; mechanism pinned)

Probe `kernels/gfx906_moe/hc_down_gemm_probe.py` (1 GPU, 01:46:05-01:46:10,
M=4096, 5 reps, 12 arms; raw `results/kernel/moe/hc-gemm-ab-0146/hc_down_gemm_probe.csv`).
Each arm also records the rocBLAS/Tensile `Cijk_*` kernel the profiler sees.

| arm | ms/mix | TF | % fp16 roof | Cijk kernel selected |
|---|---:|---:|---:|---|
| **D_linear_336** `F.linear(x, W[336,10240])` = engine today | **3.768** | 7.5 | 28 % | `Alik_Bljk_HHS_BH_MT128x64x16_SE` |
| D_matmul_T_336 `torch.matmul(x, W.T)` (non-contiguous B) | 3.778 | 7.5 | 28 % | same slow `Alik_Bljk...MT128x64x16_SE` |
| D_tcontig_336 `x @ W.t().contiguous()` | 2.477 | 11.4 | 43 % | `Ailk_Bljk_HHS_BH_MT128x128x16_SE` |
| **D_preWT_336** `x @ WT` (pre-allocated row-major `[10240,336]`) | **2.133** | **13.2** | **50 %** | `Ailk_Bljk_HHS_BH_MT128x128x16_SE` |
| D_linear_324 / D_preWT_324 (no padding) | 3.740 / 2.125 | 7.3 / 12.8 | — | padding 324->336 costs nothing |
| D_copy_WT `W.t().contiguous()` alone | **0.362** | — | — | torch strided transpose copy ~38 GB/s |
| **U_linear** `F.linear(lowrank, Wup[10240,320])` = engine today | **1.544** | 17.4 | 66 % | `Alik_Bljk_HHS_BH_MT128x128x32_SN` |
| U_matmul_T `torch.matmul(lowrank, Wup.T)` | 1.643 | 16.3 | 62 % | same `Alik_Bljk...MT128x128x32_SN` |
| U_tcontig `lowrank @ Wup.t().contiguous()` | 1.571 | 17.1 | 65 % | `Ailk_Bljk...MT64x64x16_SN` |
| **U_preWT** `lowrank @ WupT` row-major `[320,10240]` | **1.433** | **18.7** | **71 %** | `Ailk_Bljk...MT64x64x16_SN` |
| U_copy_WT alone | **0.167** | — | — | |

**Mechanism pinned:** it is the **B-operand memory layout / rocBLAS transpose
selection** — not M, not the 336 padding, not `F.linear` per se. Both
`F.linear(x, W)` and `torch.matmul(x, W.T)` present a non-contiguous `[K,N]`
operand and rocBLAS picks the `MT128x64x16` tile (7.5 TF); a contiguous
row-major `[K,N]` operand picks `MT128x128x16` (13.2 TF, 1.77x). 324 vs 336
changes nothing (3.740/2.125 vs 3.768/2.133).

**Per-mix pair (x96 = prefill):** engine today 5.312 ms -> **509.9 ms**;
pre-transposed both 3.566 ms -> **342.3 ms (saving 167.6 ms = 6.8 %)**;
per-call tcontig both 4.048 ms -> 388.6 ms (saving 121.3 ms; copy cost
0.529 ms/mix = 50.8 ms/prefill).

**Options handed to hc-opt (owner of `hyperconnection.py`; Python-only, default-OFF flag):**
* **(A) per-call `x @ W.t().contiguous()` for down only, up stays `F.linear`**:
  **net -123.9 ms (5.0 % prefill), zero extra memory, one expression** — the
  recommendation for the first patch (per-call tcontig makes up slightly
  slower: 1.571 vs 1.544).
* **(B) cached pre-transposed WT for down only** (+661 MB/rank replicated:
  6.88 MB x 96 mixes): **-157.0 ms (6.4 %)**; cached up WT adds +629 MB for only
  -10.7 ms (skip). Needs the memory check against the KV pool.
* (C) both cached: -167.6 ms (6.8 %) for +1.29 GB/rank — not worth it vs (B).
* Do not use non-contiguous `torch.matmul(x, W.T)` — same slow tile as
  `F.linear`; the fix needs a *contiguous row-major* `[K,N]` operand.
* L1 vs P4 consistency: trace down 3.66 / up 1.51 = 5.17 ms/mix vs L1 control
  3.768/1.544 = 5.31 (+2.7 % contention/profiler), so in-engine saving from (A)
  ~ (3.66 - 2.4) x 96 ~ 120 ms. Acceptance prefill_4096 >= 1700 t/s needs
  only -49 ms, so (A) should clear it.

### 10.4 MEASURED: the pinned FLA config is the slowest one — BV=16/w=4 is 6-7x faster and bitwise identical

Root cause found in `vllm/model_executor/layers/fla/ops/gfx906_pin.py`: an
earlier compile-time workaround (default **ON**, `VLLM_GFX906_FLA_SINGLE_CONFIG=1`)
pins the FLA chunk-prefill autotune config sets to `configs[:1]` because a full
autotune first call compiled 36+27+12+16+16+12+4+6 variants (>120 s host CPU,
GPU idle). `configs[:1]` is the **first** entry of each search list, and for
`chunk_gated_delta_rule_fwd_kernel_h_blockdim64` that is BV=32, num_warps=2,
num_stages=2 — which the sweep shows is the *slowest* option. The engine's
trace (block=(128,1,1) = 2 ROCm warps, grid=(4,6)) is exactly this pinned
config; the pin works as designed, it just pins a bad tile.

Probe `kernels/gfx906_moe/gdn_prefill_probe.py` (1 GPU, M/T=4096, H=6, Hg=2,
K=V=128, BT=64, 5 reps, `--gpus all` + in-process `--dev`; raw
`results/kernel/moe/gdn-prefill-20261215-0148/` and `-0149/`). Forcing one
config at a time through the inner `Autotuner`:

| config | ms/layer | TF | % fp16 roof | x36 | numeric vs pinned |
|---|---:|---:|---:|---:|---|
| **BV=32, w=2** (pinned today; trace 4.14 ms) | **4.078** | 0.395 | 1.5 % | **146.8 ms** | reference |
| BV=32, w=4 | 1.546 | 1.04 | 3.9 % | 55.7 ms | — |
| BV=16, w=2 | 1.708 | 0.94 | 3.6 % | 61.5 ms | — |
| **BV=16, w=4** | **0.582-0.668** | 2.4-2.8 | 9-10 % | **21.0-24.0 ms** | **bitwise identical** (h, v_new, final_state: maxabs=0, rms=0) |
| BV=8, w=4 | 1.115 | 1.44 | 5.5 % | 40.1 ms | — |
| BV=8, w=8 | 1.078 | 1.49 | 5.7 % | 38.8 ms | — |
| BV=16, w=8 | 0.951 | 1.69 | 6.4 % | 34.2 ms | — |
| BV=64, w=4 | 4.518 | 0.36 | 1.4 % | 162.6 ms | — |

`h` ring of the table is the `chunk_gated_delta_rule_fwd_h` kernel alone.
Full chain `chunk_gated_delta_rule_fwd` at TP8 with the pinned config =
**5.462 ms/layer** (x36 = 196.6 ms; trace GDN chunked = 213.2 ms including
6.3 ms `scalar_sigmoid_mul` + a little contention); with chunk_h at
0.58-0.67 ms the chain is ~2.0-2.1 ms/layer -> **x36 ~= 72-75 ms vs trace 213
-> in-engine saving ~= 125 ms = 5.1 % of the 2455 ms prefill**.
Head-count scaling at the pinned BV=32/w=2: H=6 4.07, H=12 5.15, H=24 9.82,
H=48 20.16 ms -> per-head cost drops 1.6x from H=6 to H=12+ (24 CTAs is one
wave of 60 CUs, so occupancy is a secondary factor); the dominant defect is
the 2-warp pinned config. The other pinned kernels are `chunk_fwd_kernel_o`
(pinned BK=32/BV=32/w=2; 0.49 ms/layer, 17.5 ms), `chunk_scaled_dot_kkt`
(pinned BK=32/w=2; 4.6 ms), `solve_tril` merges (5.2 ms) and
`chunk_local_cumsum` (~0) — same `configs[:1]` pin, so a quick sweep may find
smaller wins (17.5 + 4.6 + 5.2 ms at stake, plan: `gdn_pin_sweep_probe.py`).
`recompute_w_u` is NOT in the pin list; its autotuner runs and picks BV=64/w=4
(0.78 ms/layer).

**Infra note (`HSA_TOOLS_LIB=0`):** the full-`import vllm` segfault seen in
earlier bare-container probe attempts (my HC elementwise harness) is caused by
`HSA_TOOLS_LIB` being unset. The engine launcher sets `HSA_TOOLS_LIB=0`; with
`--env HSA_TOOLS_LIB=0` passed to `drun`, `import vllm` and the FLA Triton
kernels run fine in the plain probe container. The GDN probes above all ran
that way (`run_gdn_probe.sh` passes the engine envs).

## 11. The GDN fix (staged): override the pinned chunk_h tile, env `VLLM_GFX906_FLA_CHUNK_H_TILE`

Patch (Python-only, no build, ~25 lines; `vllm/model_executor/layers/fla/ops/gfx906_pin.py`):
an override table keyed by kernel name; `VLLM_GFX906_FLA_CHUNK_H_TILE=<BV>x<warps>`
pins `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` to
`triton.Config({"BV": BV}, num_warps=warps, num_stages=2)` instead of
`configs[:1]`. Unset/empty = current first-config pin (unchanged behaviour);
no autotune re-enable (the pin exists for the >120 s compile storm).
`VLLM_GFX906_FLA_CHUNK_H_TILE=16x4` is the measured best config.
Expected with only the flag: chunk_h 149 -> ~22 ms, **prefill_4096 1666.5 ->
~1757 t/s**; on the combined `hc-mmq` boot (with
`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` = -123.9 ms and
`VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` decode-only) expect **~1840-1850 t/s**;
with prefill-attn's QSA narrow-tile flag too, the three prefill levers could
reach ~1950-2000 t/s (llama.cpp 2190). Acceptance: prefill_4096 >= 1700 t/s
with the flag, c1/c8 unchanged; numerics bitwise-identical for chunk_h by
construction (same per-tile work, different CTA partition -> verified maxabs=0
in the probe). Sweep of the other pinned kernels (`gdn_pin_sweep_probe.py`)
pending a 1-GPU slot; extend the override map only if a config wins.

## 12. E2E validation of the prefill levers: combined `hc-mmq` boot (2026-12-15 02:22-02:31)

Boot owner: moerepack (this note). Command:
`MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --label hc-mmq --extra-env 'VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64;VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1;VLLM_GFX906_QSA_PREFILL_NARROW=1;VLLM_GFX906_FLA_CHUNK_H_TILE=16x4'`
on the adopted two-flag base (+`Q8_MULTIVEC=1`, `GDN_GROUPED_MMVQ=1`) with flags
`[1..8]`; tree HEAD `a303164a7b` (docs drift; engine sources unchanged),
`.so` `b4fe2226cb37`, `env_sha=0f74af27`, KV 589,491, capture `[1,2,3,4,5,6,7,8]`,
`bin_stale=0`, `csrc_dirty_since_build=0`, dirty=0, `allreduce=[]`.

| row | c1 ms | c8 ms | agg c8 t/s | prefill_4096 t/s | TTFT@512 ms | TTFT@4096 ms |
|---|---:|---:|---:|---:|---:|---:|
| boot 18:25:34 (first call) | 23.19 | 55.97 | 142.9 | **908** | 540.5 | **4510.7** |
| attach 18:26:23 (2nd pass) | 23.20 | 55.90 | 143.1 | **2014.5** | 526.1 | **2033.25** |
| attach 18:28:18 (3rd pass) | 23.21 | 55.85 | 143.2 | **2017.1** | 528.9 | **2030.64** |
| reference: `kfusion-gdn` (two-flag base) | 21.43 | 55.58 | 143.94 | 1666.5 | 492.6 | 2458 |

* **Prefill: -427 ms / +20.9 % (2458 -> 2031 ms) — meets and slightly beats the
  additive L1 sum** (HC -124 + QSA -141..149 + FLA -125 = -390..-398 ms ->
  ~2060-2068 ms / ~1990 t/s). The boot row's 908 t/s / 4510.7 ms is the
  **first-call cold JIT** (a Triton specialization compiles during the first
  4096-token prefill; the next two passes are stable at 2033.25/2030.64 ms).
  Report the attach rows, never the boot row, for prefill on a fresh boot.
* **`VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64`: NO WIN** -> c8 55.85-55.97 vs 55.58
  baseline (+0.3 ms, expected -2..-3.5). Drop from the final env.
* **c1 +1.77 ms (21.43 -> 23.20), TTFT@512 +33-36 ms** on all passes: **HC
  prefill-layout leaking into decode**, not the other flags. Under
  `cudagraph_mode=FULL_DECODE_ONLY` the native fused HC op is not selected
  (`_use_native_decode_mix` requires `CUDAGraphMode.FULL`), so the decode graph
  runs the 5-kernel Triton HC chain and `_hc_project_down` took the per-call
  `x @ W.t().contiguous()` path: ~0.53 ms/mix x 96 = 34.8 ms of transpose copy,
  which at M=512 is net +36 ms (the GEMM saving is only ~1/8 of the M=4096
  saving) and at decode rows=1/8 ~+1.7 ms. Not MMQ=64 (at c1 `x.shape[0]=1 < 5`
  in both configs -> same path), not QSA narrow (decode gate `base_programs <=
  512` -> None), not FLA chunk_h (prefill only), not cold JIT (3 identical
  passes), not tree/grid (gdn-outproj's no-flag boot on the same tree/grid gives
  c1 17.952). Fixed by hc-opt's M-gate commit `e0098e0562`
  (`_HC_PREFILL_LAYOUT_MIN_ROWS = 2048`; break-even ~1300 tokens).
* **Numerics caveat (measured on this boot, `logs/reval2/numerics-hc-mmq.json`)**:
  prompt_ppl (teacher-forced) 1.21870 vs 1.23188 baseline (**-1.07 %**, consistent
  with HC-layout + QSA-narrow fp16 reordering; chunk_h is bitwise identical by
  construction); batch1 decode ppl 1.18983 vs 1.16792 (+1.9 %); **batch8 decode
  ppl median 3.538 vs 1.15 (streams 2.9, 92.0, 6.2, 3.3, 8.3, 3.2, 1.2, 3.7) and
  c8 first-divergence vs batch1 ref 1-3 tokens vs 4-49 baseline** -> the c8
  decode numerics changed materially. Attribution: (a) MMQ->vec MoE path switch
  at c8 from `MMQ_MIN_TOKENS=64` (now dropped) and (b) HC layout leak at rows=8
  (now M-gated). Both are removed in the final env, so the final-matrix numerics
  gate must verify baseline c8 decode ppl / first-divergence is restored before
  the combined env is declared shippable.

**Final env recommendation (for the matrix, if lead adopts):** two-flag base +
split grid `[1..8]` + GDN out_proj commit `6cf14c8377` + `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`
(M-gated by `e0098e0562`) + `VLLM_GFX906_QSA_PREFILL_NARROW=1` +
`VLLM_GFX906_FLA_CHUNK_H_TILE=16x4`; **without** `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64`.
Expected: prefill 2458 -> ~2031 ms (-17.3 % TTFT@4k, +20.9 % throughput),
c1 17.95 / c8 52.31 (from the gdn-out_proj boot), prefill numerics within the
observed fp16-reorder band, c8 decode ppl/first-div restored to baseline.

## 13. POSTMORTEM: the combined-boot "numerics red flag" was a build#2 `.so` bug, not the prefill flags

After the `hc-mmq` boot (§12) showed garbage batch-8 decode output, a 4-boot
isolation series established the cause and the fix:

| boot | config (on pre-fix build#2 `.so` `b4fe2226cb37`) | batch8 result |
|---|---|---|
| `hc-mmq` (02:22) | two-flag base + MMQ=64 + HC layout + QSA narrow + FLA chunk_h, `[1..8]` | garbage: ppl median 3.54, streams 2.9-92, first_div 1-3 |
| `iso-legacy` (02:49) | two-flag base only, **legacy grid `[1,2,4,8]`**, no extra env | **garbage** (ppl [4.03, 32.94, 2.54, 6.54, 3.60, 11.33, 2.77, 1.67]) -> grid exonerated |
| `iso-fix` (02:55) | + `95bee55420` (grouped-split revert, GDN in-proj M=1 only), `[1..8]` | **garbage** (ppl median 3.14) -> those two Python paths exonerated |
| `iso-nogdn` (03:01) | two-flag base **minus GDN_GROUPED** (MULTIVEC only), `[1..8]` | **garbage** (ppl [3.20, 90.62, 2.66, 3.09, 11.68, 4.20, 2.52, 1.23]) -> GDN_GROUPED exonerated |
| **`iso-revert`** (03:15) | **rebuilt binary** with engine commit `d8c175c0f0` (csrc grouped-multivec arm reverted; `.so` `ff25938d2c7d2b38…`, 131,145,368 B), two-flag base + `[1..8]`, no extra env | **CLEAN**: prompt_ppl 1.231880, batch1_ppl 1.167915, **batch8_ppl [1.11, 1.13, 1.13, 1.27, 1.23, 1.15, 1.16, 1.18] (median 1.151875 = arm3 exact)**, first_div [49,27,49,4,27,4,4,4], coherent texts ("Continuous batching…", SPDX headers, "assistant <think> Now I have everything…") |

Root cause: **build#2's `.so` had an unguarded grouped-multivec arm that
corrupts sharded same-type Q8 decode at rows 5-8** — env-independent (not
MULTIVEC/GDN_GROUPED env flags), grid-independent, and unrelated to the prefill
levers. Fixed by the csrc revert + rebuild (`d8c175c0f0`, `.so`
`ff25938d2c7d2b38…`, `vllm-0.1.dev12580+gd8c175c0f.rocm714`); tree HEAD at the
control boot `60e6e66ce5`, `bin_stale=0`, `csrc_dirty_since_build=0`.

Fixed-binary control timings (two-flag base + `[1..8]`, no extra env):
boot c1 **21.48** / c8 **56.66** / agg 141.2 / prefill **1665 t/s** / TTFT@512
**493.2** / KV 584,168; attach c1 21.48 / c8 56.64 / prefill 1668 / TTFT 491.3.
Exactly build#1 level (old 54.5-56.5 c8 band must be re-baselined; the grouped
c8 win is withdrawn with the buggy arm).

**Corrections to §12 and to the earlier flag verdicts:**
* §12's "batch8 decode numerics changed materially" is **this build#2 bug**, not
  MMQ=64 or the HC layout. The prefill numbers in §12 stand (attach 2014.5/2017.1
  t/s; −427 ms); only the numerics attribution changes.
* `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` is dropped for **no timing win** (+0.3 ms c8
  vs expected −2..−3.5), not for numerics.
* The `hc-mmq` c1 +1.77 ms / TTFT@512 +33-36 ms remains the separate **HC layout
  leak**, fixed by hc-opt's `e0098e0562` `_HC_PREFILL_LAYOUT_MIN_ROWS = 2048`.
* All pre-fix build#2 timing rows are **c8-void** and must be re-measured on
  `.so ff25938d…`; c1/prefill timing on those rows is unaffected by the bug.

**Lesson recorded (for notes/46/99):** an engine-only A/B must run the batch-8
numerics gate *before* spending e2e time; here the "flag bundle" was falsely
implicated for ~50 minutes until a control row on the shipped binary (no extra
env) + a rebuilt binary isolated the `.so`, not the flags.

## 14. Final matrix (fixed binary) — the shipped-config numbers

Final matrix boot `tp8final` on the rebuilt `.so` `ff25938d2c7d2b38…` (engine
`d8c175c0f0`: grouped-multivec arm reverted), HEAD `60e6e66ce5`-era, canonical
env = two-flag base + `Q8_MULTIVEC=1` + `GDN_GROUPED_MMVQ=1` + fixed-grid
`[1..8]`, plus the adopted levers: GDN out_proj row-GEMV, HC prefill layout
(M≥2048 gate), QSA prefill narrow tile, FLA chunk_h tile `16x4`. Batch-8
numerics gate **GREEN** on this binary (prompt_ppl 1.231880 / batch1 1.167915 /
batch8 median 1.151875, coherent; `logs/reval2/numerics-iso-revert.json` and
the final-matrix numerics).

| row (fixed binary) | c1 ms | c8 ms | agg c8 t/s | prefill_4096 t/s | TTFT@512 ms |
|---|---:|---:|---:|---:|---:|
| **control** `iso-revert` (base + `[1..8]`, no levers) | 21.48 | 56.66 | 141.2 | 1665-1668 | 491-493 |
| **final** `tp8final` attach (all levers) | **17.867** | **52.195** | **153.271** | **2004.677** | **462.017** |
| delta vs control attach (21.484 / 56.642 / 141.238 / 1668.265 / 491.314) | **-3.62 ms (-16.8 %)** | **-4.45 ms (-7.9 %)** | **+8.5 %** | **+20.2 % (-427 ms TTFT@4k)** | **-29.3 ms (-6.0 %)** |

My FLA `chunk_h` lever (`VLLM_GFX906_FLA_CHUNK_H_TILE=16x4`, commit
`226718843d`/`7b1e003872`) contributes **-125 ms of the prefill delta**
(chunk_h 149 -> ~22 ms at the TP8 prefill shape, bitwise-identical outputs), on
top of HC layout (-124 ms) and QSA narrow (-141..149 ms).

All pre-fix build#2 (`b4fe2226cb37`) rows are **c8-void** (batch-8 `.so` bug,
§13) and must not be compared; the control row above is the re-based reference.

## 15. Sweep of the other gfx906-pinned FLA kernels: only chunk_o wins, and only 3.3 ms

`gfx906_pin.py` pins every FLA chunk-prefill autotune set to `configs[:1]`.
After chunk_h (BV=32/w=2 -> BV=16/w=4, -125 ms, s10.4/s11), the remaining pinned
kernels were swept at the TP8 prefill shape (T=4096, H=6 value heads, Hg=2,
K=V=128, BT=64) with `kernels/gfx906_moe/gdn_pin_sweep_probe.py` (1 GPU,
05:25:30-05:27:16; raw `results/kernel/moe/gdn-sweep-20261215-0526/` and
`-0527/`). Chain = full `chunk_gated_delta_rule_fwd` with chunk_h on the
16x4 override as baseline; each arm changes ONE other kernel's pinned config.

Method/CV: the first baseline arm in a process is cold (1.91-1.97 ms/layer,
CV 4-8 %); a baseline repeat after the sweep is stable (1.664 / 1.721 ms,
CV 0.1 %). Deltas below are vs the steady baseline; the winner reproduced in
both runs (-0.089 and -0.095 ms/layer). Current per-kernel ms/layer are from
the P4 trace (s9.2).

| kernel | pinned default | best candidate | chain delta | kernel now -> best | speedup | x36 saving | numerics |
|---|---|---|---:|---|---:|---:|---|
| **chunk_o** | BK=32,BV=32,w=2,ns=2 | **`{"BK":64,"BV":64}, num_warps=4, num_stages=2`** | **-0.089..-0.095 ms/layer** (1.664->1.575; 1.721->1.626) | 0.486 -> 0.39 ms | **1.23x (19 %)** | **-3.3 ms** | **bitwise identical** (o, final maxabs=0) |
| chunk_o (2nd) | " | BK=32,BV=64,w=4 | -0.039 ms | 0.486 -> 0.447 | 1.09x | -1.4 ms | maxabs=0 |
| kkt | BK=32,w=2,ns=2 | all 5 alternatives slower: BK=64,w=2 +0.09..+0.23; BK=128,w=2 +0.36..+0.61; w=4 variants +0.05..+0.30 | no win | - | - | - | maxabs=0 |
| merge64 | w=2,ns=2 | w=4 +0.27, w=8 +0.39 ms/layer | no win | - | - | - | 3.8e-6 (accumulation order) |
| solve16 | w=1,ns=2 | w=2/4/8 identical to baseline (1.661-1.663) | no win (kernel ~0 time) | - | - | - | maxabs=0 |
| (chunk_h check) | BV=16,w=4 (override) | BV=32,w=2 chain 5.468 vs 1.664 = +3.80 ms/layer | - | - | - | **+125..137 ms** | bitwise identical |

**Verdict:** the notes/37 estimate of "~27 ms at stake" in the other pinned FLA
kernels does **not** materialize. Only `chunk_o` improves: -3.3 ms per
4096-token prefill = **+0.16 % (2004.7 -> ~2008 t/s)**, which is below e2e row
noise -> not worth a dedicated boot; it is safe to fold into a boot that runs
anyway (`VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4`, bit-identical, no risk).
`kkt`, `solve_tril` merge and `solve_tril_16x16` are already at their best
pinned config; the pinned-FLA line closes with ~3.3 ms recovered and the 125 ms
chunk_h win already banked.

**Override shape (staged, `scratch/gdn_pin/gfx906_pin.py.v2`):** `_OVERRIDES`
generalized to `kernel -> (default kwargs dict, env)`; env value is one
`x`-separated integer per kwargs key in dict order then num_warps:
`VLLM_GFX906_FLA_CHUNK_H_TILE=16x4` -> `Config({"BV":16}, w=4, ns=2)` (unchanged
behaviour); `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4` -> `Config({"BK":64,"BV":64},
w=4, ns=2)`; `1`/`on` selects the defaults; unset/empty keeps the current pin.

## 16. Round-4: MoE two-phase loader (the §5/§6 two-phase lever) — L1 win, w1 −19..−21 %

**Motivation.** After the dense-repack round the canonical line is `tp8repack`
(prefill_4096 2090.69 t/s, 0.955x llama.cpp's 2190; ~55 ms gap). The P4 map
still has expert MoE at 25.8 % (630.1 ms) of which w1+w2 = 525.5 ms at 45-48 %
of the 769 GB/s byte roof (§9.2); the wide-token-tile route is closed (§3-§4),
so the remaining MoE lever is the **two-phase loader** of PR #21698: the dense
repacked MMQ already uses it (`mmq_mi50.cuh`), the MoE prefill kernels still
use the single-phase loader.

**Code read (05:50-06:00).** Prefill dispatches `ggml_moe_a8` -> `moe_q8_0`
(`csrc/quantization/gguf/moe.cuh` + `moe_common.cuh`): tile `MOE_X=8` tokens x
`MOE_Y=128` rows, 256 threads (block=(32,8)), trace grids 2x5568 (w1) and
20x5568 (w2). `load_tiles_q8_0` is **single-phase**: VRAM -> LDS inside the K
loop, then `__syncthreads()` -> dp4a loop -> `__syncthreads()`; global weight
loads and compute are serialized. `mmq_mi50.cuh` instead does
`load_w/load_x` (VRAM -> **registers** for chunk n+1) before `compute_stage`
of chunk n, and `store_stage` (registers -> LDS) at the top of the next
iteration. Byte accounting with padded rows/tokens: w1 actually reads ~3.7 GB
per layer (256 row-loads x 2720 B x 5355 token-blocks) -> ~489 GB/s = 64 % of
roof (useful-bytes view: 367 GB/s = 48 %); w2 reads 1.40 GB -> 349 GB/s =
45 %. So w1 has <=~1.3-1.5x headroom if the loader is the limiter; w2's limit
is more likely per-block latency (3 K-blocks, 1 load phase, 111k tiny blocks).

**Standalone probe** `scratch/moe_two_phase/moe_tp_probe.cu` (hipcc, no
torch/engine, 1 GPU: device 1, 06:01:01-06:01:03 and repeat 06:03:10-06:03:14;
raw `results/kernel/moe/moe-two-phase-20261215-0601/{probe.log,moe_tp_probe.cu}`):
kernel copies at the real shapes w1 [512,192,2560] Q8_0 (80 blocks/row,
522,240 B/expert), w2 [512,2560,96] Q8_0 (3 blocks/row, 261,120 B/expert),
routing M=4096 x topk=10 over E=512 (nblocks 5354 -> grids 2x5354 / 20x5354);
valid random Q8_0 weights (d=0.01) and q8_1 activations; 5 reps hipEvent;
arms = current, two-phase, loader-only (same loads/syncs, no dp4a),
current-repeat. Numerics: two-phase vs current elementwise, and current vs a
host dequant fp32 reference.

| arm | w1 ms/layer (CV) | w2 ms/layer (CV) |
|---|---:|---:|
| current `moe_q8_0` (single-phase) | 8.57-8.75 (CV 1.0-1.2 %, rep drift +0.17..0.19) | 3.684-3.697 (CV 0.4-0.8 %) |
| **two-phase** | **6.90-7.05** (CV 0.9-1.0 %) | **3.520-3.527** (CV 0.0-0.2 %) |
| delta vs current-repeat | **-1.83 ms/layer = -20.9..-21.0 %** (-19.2..-19.4 % vs first current) | **-0.167..-0.170 ms = -4.5..-4.6 %** |
| loader-only (no dot) | 4.326-4.328 ms = **50 %** of current | 1.978-1.983 ms = **54 %** |
| compute+sync remainder | ~4.41 ms | ~1.71 ms |
| pair w1+w2 | current 12.43 -> two-phase 10.57 ms/layer = **-15.0 %** | |

**Numerics:** two-phase vs current **BITWISE IDENTICAL** in both runs
(0 / 7,864,320 and 0 / 104,857,600 half elements); current vs host dequant
reference max|rel| 4.8e-4 (w1) / 4.4e-4 (w2) = fp16 rounding only.

**Mechanism:** the loader is ~half the kernel time; register staging + one
chunk lookahead hides ~40 % of w1's load time (-1.83 of 4.33 ms). w2 has a
single K chunk (K=96 -> 3 blocks < 4 per iteration), so only the register
staging applies there -> -4.5 %.

**Probe-baseline caveat (SUPERSEDED by §16.1 — read that first):** the in-probe
`current` copy ran w1 at 8.57-8.75 ms, but the engine's actual current kernel
runs w1 at **7.59 ms** (in-engine op A/B, §16.1); the probe's two-phase
(6.90-7.05) agrees with the engine's two-phase (7.08). So the probe's
**relative** deltas above (-19.4 %/-4.5 %, pair -15 %) are inflated by a slow
baseline copy and must NOT be used; the authoritative in-engine kernel delta is
**w1 -6.7 %, w2 -2.0 %, chain -4.75 % = -28.4 ms per 48 layers** (§16.1), and
the measured e2e row is **+0.91 % prefill / -13.3 ms S2 / -537 ms P1** (§16.2).
Lesson: an L1 probe's "current" arm must be the engine binary's own op
(`torch.ops._C`), not a copied kernel; otherwise the baseline error is charged
to the optimization.

**Engine patch (committed `a1b7c9e9da` on `8ff8970557`; `scratch/moe_two_phase/engine/moe.cuh.patch`, 233
lines, csrc-only, 1 file):** new `moe_q8_0_twophase<scalar_t, need_check>`
kernel in `csrc/quantization/gguf/moe.cuh` (drop-in from the probe) +
dispatch in `ggml_moe_q8_0_q8_1_cuda` behind `VLLM_GFX906_MOE_TWO_PHASE=1`
(`std::getenv`, read once, default OFF = legacy kernel). Tile, LDS (20.2 KB /
block) and weights are unchanged -> **0 VRAM impact**; c1 unchanged (decode
<=4 tokens uses `ggml_moe_a8_vec`); c8 decode hits `ggml_moe_a8` only if it
takes the MMQ path -> bitwise identical and equal/faster. Isolation compile
`test_moe_tp.cu` (ggml-common + vecdotq + moe_common + the new kernel, half +
float instantiations, both need_check branches) passes clean. Because it is
csrc, adoption needs a `_C` rebuild + new `.so` + manifest and a fresh boot
(`tp8moe`: FINAL_ENV + HC `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1` +
`VLLM_GFX906_MOE_TWO_PHASE=1`) with the batch-8 gate first (bitwise
identical -> GREEN expected) and S2/P1 vs `tp8repack` (2090.69 / 1959.16 /
1957.9 / 68137.96) and `tp8hc`.

### 16.1 In-engine op A/B (authoritative kernel delta) — why the probe over-stated the win

`kernels/gfx906_moe/prefill_tile_probe.py --dev 0 --m 4096 --tiles 0 --reps 3
--routing uniform`, 1 GPU (lease `…86ad97ea`, released; 06:28:27-06:28:34), on
the **new binary** `_C.abi3.so` `66b8fb133cef` (engine `a1b7c9e9da`), the same
`torch.ops._C.ggml_moe_a8` the prefill calls (`_gguf_moe_use_mmq(Q8_0,4096)` ->
`block_size=token_tile(0)` -> `ggml_moe_q8_0_q8_1_cuda` -> `std::getenv` ->
`moe_q8_0_twophase`; env witness in the container confirms the flag; the new
`.so` carries the `moe_q8_0_twophase` symbols), `VLLM_GFX906_MOE_TWO_PHASE=0`
vs `=1`:

| arm (same binary) | w1 µs | w2 µs | w1+w2 chain µs | 48L |
|---|---:|---:|---:|---:|
| env=0 (legacy `moe_q8_0`) | 7592.8 | 3983.4 | 12462.5 | 598.2 ms |
| env=1 (two-phase) | **7082.7 (−510.1, −6.7 %)** | **3903.0 (−80.4, −2.0 %)** | **11870.7 (−591.8, −4.75 %)** | **569.8 ms (−28.4 ms)** |
| delta | −6.7 % | −2.0 % | −4.75 % | **−28.4 ms/48L** |

So the true in-engine kernel gain is **−6.7 % w1, −2.0 % w2, −4.75 % chain
(−28.4 ms per 4096-token prefill)**, not the probe's −19.4 %/−4.5 %: the
probe's *current* copy ran w1 8.57-8.75 ms vs the engine's 7.59 ms (the
probe's two-phase 6.90-7.05 ≈ engine's 7.08 — the two-phase absolute agrees;
the baseline was ~13 % slow, and w2 was the opposite sign: probe 3.69 vs
engine 3.98). Two-phase fires for all 48 layers at prefill; w2 has one K chunk
(K=96) so only register staging applies there. Practical consequence: the
hardware ceiling of this lever is **~−28 ms**, not −76 ms; `notes/37` rev 5.23
projections (0.994× / 1.007× parity) were corrected to the measured 0.976×.

### 16.2 `tp8moe` e2e row (gate GREEN; acceptance hairline miss)

Build: commit `a1b7c9e9da` (on `8ff8970557`), `./infra/build_vllm_gfx906.sh
--build`, log `logs/moe_build_061053.log`, rc 0; installed
`vllm-0.1.dev12632+ga1b7c9e9d.rocm714`; new `_C.abi3.so`
`66b8fb133cefd6a080ef9763378ad6b32b6eee561c897aa2ad1cbf41b3b5bb92` (131,265,920
B); manifest `scratch/build_manifest_a1b7c9e9da.txt`. `_rocm_C` hash changed
(`ff928eb5…`, 40,690,056 B vs `6997287e…`, 40,685,960 B): full editable rebuild
is not bit-reproducible (all 7 `.so` hashes change every build; `_rocm_C`
sources unchanged; prior builds did the same). Boot `tp8moe` :8100, env =
16-var `tp8hc` env + `VLLM_GFX906_MOE_TWO_PHASE=1` (17 vars), FINAL_FLAGS,
`HEAD e621d34947` (engine `a1b7c9e9da` + docs), KV 536,707, `dirty=0`,
`bin_stale=0`, `csrc_dirty_since_build=0`, env_sha `bf1e8d4a`, `capture [1..8]`;
`logs/tp8moe/`.

| row | tp8repack | tp8hc (HC) | **tp8moe (HC+MoE)** | Δ vs tp8hc |
|---|---:|---:|---:|---:|
| c1 ms | 17.956 | 17.89 | **17.915** | +0.02 |
| c8 ms (agg) | 52.382 (153.27) | 52.476 (152.5) | **51.633 (154.94)** | −0.84 (see below) |
| prefill_4096 t/s | 2090.69 | 2118.71 | **2137.91** | **+19.2 (+0.91 %)** |
| TTFT@4096 ms | 1959.16 | 1933.25 | **1915.89** | **−17.36** |
| TTFT@512 ms | 447.91 | 445.60 | **438.73** | −6.9 |
| S2 TTFT ms | 1957.9 | 1927.4 | **1914.15** | **−13.25** |
| P1 ms | 68137.96 | 67115.1 | **66577.8** | **−537.3 (−0.80 %)** |
| ratio vs llama 2190 | 0.955× | 0.968× | **0.976× attach / 0.977× S2 (2140.0 t/s)** | |

Gate GREEN (first measurement, 06:22:46; `--dir logs/reval2 --tag moe`):
prompt_ppl 1.231880, batch1 [1.11947, 1.11947] repeat-identical, batch8 16 vals
1.072-1.251 (median 1.1646), first_div [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61],
8/8 coherent (bitwise-identical MoE -> expected).

**Acceptance:** pre-registered `prefill_4096 >= 2140` or `S2 <= 1905` ->
**MISSED by a hair**: 2137.91 (−2.1 t/s) and 1914.15 (+9.2 ms). Positives are
consistent across all three e2e rows (TTFT@4096 −17.4, S2 −13.3, P1 −537 over
32 chunks = −16.8/chunk) and the in-engine op delta is −28.4 ms; e2e transfer
is ~50-60 % of the op-level delta, and note `tp8hc` was measured on the old
`.so` `ff25938d` while `tp8moe` is on the rebuilt `66b8fb13` (sources = same +
`moe.cuh` only) — the row delta mixes flag + full-rebuild codegen drift (a
flag-OFF control on the new `.so` would separate them; not run).

**c8 −0.84 ms is NOT two-phase:** c8 decode does take `ggml_moe_a8`
(8 >= mmq-min 5 -> mmq path) so the new kernel runs there too, but c8 MoE is
only ~144 w1 blocks + ~1440 w2 blocks -> expected ~10-20 µs; the 0.84 ms is
rebuild/noise within the 51.6-52.5 c8 row spread; c1 flat (+0.02).

**Adoption status — ADOPTED (lead decision 06:35, hairline miss waived; canonical row `tp8moe`).**
The 2140/1905 gate was pre-registered on the inflated L1 projection; the
in-engine truth (−6.7 % w1 / −2.0 % w2 / −28.4 ms per 48L, chain −4.75 %) and
the consistent e2e gains (TTFT@4096 −17.4 ms, S2 −13.3 ms, P1 −537 ms, both
reps; bitwise identical; gate GREEN; c1 flat; 0 VRAM) make this a real,
zero-risk gain, and binary/tree/env are already aligned (reverting to strict
`tp8hc` would need a revert + rebuild + re-verify boot). **Canonical `tp8moe` =
17-var env (16-var `tp8hc` env + `VLLM_GFX906_MOE_TWO_PHASE=1`), FINAL_FLAGS,
`.so 66b8fb133cef`, engine `a1b7c9e9da` (csrc diff vs `8ff8970557` = `moe.cuh`
only), KV 536,707, env_sha `bf1e8d4a`.** c8 51.633 is recorded as "unchanged
within rebuild noise (51.63-52.48 across the three rows), NOT a two-phase
effect". Parity: **2137.91 attach / 2140.0 S2 vs llama.cpp 2190 = 0.976x
(attach) / 0.977x (S2)**; remaining gap ~52 t/s (~2.4 %).

## 17. Round-5: GDN chunked prefill — recompute_w_u BK=BV=32 + chunk_o 64x64x4 (−12.06 ms/×36; adopted)

**Target.** GDN has **36 layers** (48-layer model = 36 GDN + 12 QSA, s9.2); trace
GDN-chunked 86.3 ms = `chunk_h` 0.617 + `recompute_w_u` 0.783 + `chunk_fwd_o`
0.486 + `merge64` 0.144 + `kkt` 0.128 + `scalar_sigmoid_mul` 0.175 + `cumsum`
0.008 + ~0.06 ms/layer. Per-prefill saving = per-layer delta x **36**.

**Harness (1 GPU, no engine, scratch only):** `scratch/gdn_r5/gdn_r5_probe.py`
(single-pass config sweep) and `scratch/gdn_r5/gdn_r5_paired.py` (paired A/B,
8 alternating (base, candidate) rounds x 3 reps, round-median + CV, numerics
vs base); chain = `chunk_gated_delta_rule_fwd` at T=4096, H=6 value heads, Hg=2,
K=V=128, BT=64 (one GDN layer). Raw `results/kernel/moe/gdn-r5-20261215-0720/`
(`full.{csv,log}`, `paired.{csv,log}`, `validate.csv`). Lease `…b9a46ea6`
(dev 0-1) acquired 07:07:03, released 07:14:07; rocm 0 %; no containers.

**What the kernels actually are (code read):**
* `recompute_w_u_fwd_kernel`: `@triton.autotune` varies only `num_warps` in
  {2,4,8} x `num_stages` in {2,3,4} (9 configs, `configs=[Config({}, ...)]` with
  **empty kwargs**); **BK=64 and BV=64 are hardcoded call arguments** in
  `wy_fast.recompute_w_u_fwd` and are NOT autotuned. The autotuner picks 4
  warps (trace block=(256,1,1) = 4x64) — no per-call autotune overhead (the
  0.59-0.78 ms is GPU kernel time). Grid = (NT=64, B*H=6) = 384 programs, each
  doing 4 `tl.dot`s of 64x64; bytes ~24 MB/layer (memory roof ~31 us) vs
  0.36-0.78 ms -> not memory bound.
* `chunk_fwd_o`: autotune BK/BV in {32,64} x warps {2,4,8} x stages {2,3,4};
  pinned first config BK=32,BV=32,w=2.
* `chunk_h`: override BV=16/w=4/ns=2; BV in {32,64} autotune set, warps
  {2,4,16} pre-prune, s3/s4 exceed LDS (64 KiB).
* `scalar_sigmoid_mul` is the C++ `SigmoidAndMul` (`torch.sigmoid(gate)*x`,
  qwen2_moe gate path), not a config-tunable GDN Triton kernel -> no lever.
* A split-N variant of recompute (grid (NT, B*H, 4), one program per u/w
  64-slice; 4x programs, same dots, bitwise identical) was tested and is
  **not faster** (chain 1.696 vs 1.671 ms -> +0.03 ms/layer): 384 programs is
  not fixed by more blocks; BK=BV=32 wins by pipelining narrower dots inside
  the same program.

**Single-pass sweep caveat:** `full.csv` had clock/thermal drift (baseline
1.666 ms at start -> 1.877 ms at end, +13 %), so its per-arm deltas are
unreliable (e.g. the early `rec_32x32` arms looked like -0.21 ms, the late
`chunk_h` arms inflated). **The paired A/B is the L1 record** (round-CV 1-2 %):

| arm (vs base: chunk_h 16x4, pinned others, autotuned recompute) | paired delta/layer | x36 = per prefill | round-CV | numerics vs base |
|---|---:|---:|---:|---|
| **rec32**: recompute BK=32,BV=32,w=4,s=2 | −0.2298 ms | **−8.27 ms** | 2 % | bitwise identical (o 0/3,145,728; final 0/98,304) |
| **o64**: chunk_o BK=64,BV=64,w=4,s=2 | −0.1018 ms | **−3.66 ms** | 5 % | bitwise identical |
| **rec32+o64 (combined)** | **−0.3350 ms** | **−12.06 ms** | **1 %** | **bitwise identical** (rounds −0.331…−0.341; base 1.690±0.2 %, cand 1.356±0.3 %) |
| rec32s3+o64 | −0.3194 ms | −11.50 ms | 2 % | bitwise identical |
| rec64w4s4+o64 | −0.1266 ms | −4.56 ms | 6 % | bitwise identical |

Additive ✓ (−8.27 + −3.66 = −11.93 ≈ −12.06). Direct recompute alone (synthetic
A): 0.357 ms/layer (64x64,w4) -> 0.191 ms/layer (32x32,w4). Config space swept:
w2/w8 and BK/BV in {128x64, 64x128, 128x128, 32x64, 64x32} all worse; chunk_o
BK/BV=128 (+0.3…+2.4 ms/layer), warps 8, stages 1/3 all worse; chunk_h only
BV=16/w=4/ns2 is best (s3/s4 out of LDS; BV 8/32, w2/w8, s1 worse). **No
further config win in kkt/merge64/solve16** (s15) or chunk_h.

**Implementation (Python-only, no rebuild, `_C` stays `66b8fb13`):**
* `vllm/model_executor/layers/fla/ops/wy_fast.py`: `recompute_w_u_fwd` reads
  `VLLM_GFX906_FLA_RECOMPUTE_TILE` ("BKxBV" or "BKxBVxwarps", e.g. `32x32` /
  `32x32x4`) -> BK/BV call args; unset = 64x64 + full autotune (unchanged).
* `vllm/model_executor/layers/fla/ops/gfx906_pin.py`: `_OVERRIDES` generalized
  (`{kwargs}, env`, value = x-separated kwargs values + warps): chunk_h
  `16x4` (unchanged) + chunk_o `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4` ->
  `Config({"BK":64,"BV":64}, w=4, ns=2)`; when the recompute env is set the
  module pins `recompute_w_u_fwd_kernel` to `Config({}, w=4, ns=2)` (avoids a
  9-config autotune on the new (BK,BV) key) and logs
  `gfx906: FLA pin overrides active: …` (startup witness); unset = byte-for-byte
  current behaviour. CPU parser test: 19/19 checks OK (env unset -> None;
  "16x4"/"64x64x4"/"32x32"/"32x32x4"/"on"/bad inputs).
* Boot `tp8gdn`: tp8moe 17-var env + `VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32` +
  `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4` = **19 vars**, FINAL_FLAGS.

**Projection (100 % transfer):** TTFT@4096 1915.89 -> ~1903.8 ms (~2151.5 t/s);
S2 1914.15 -> ~1902.1 ms; P1 66577.8 -> ~66192 ms; c1/c8 unchanged.
Acceptance: prefill >= 2150 t/s or S2 <= 1908 ms — predicted to pass on both
legs by a hair (prefill margin ~1.5 t/s, S2 margin ~6 ms vs +-10-15 ms e2e
noise); 0.982-0.983x llama. e2e row below when the boot lands.

### 17.1 `tp8gdn` e2e row (ADOPTED — both acceptance legs pass; canonical)

Boot `tp8gdn` :8100, **19-var env** = tp8moe 17-var FINAL_ENV +
`VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32` + `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4`;
FINAL_FLAGS; tree `07f9ce3d1c` (clean; `git diff 9853e3df85..07f9ce3d1c -- csrc
vllm tests` = `wy_fast.py` + `gfx906_pin.py` only); **`.so 66b8fb133cef`
unchanged (Python-only, no rebuild)**; env_sha `17f12669`; KV 539,812 (2.06x);
boot 07:17:26 -> 07:20:01; `dirty=0`, `bin_stale=0`, `csrc_dirty_since_build=0`.
Startup witness in the server log: `gfx906: FLA pin overrides active:
chunk_fwd_kernel_o=BK=64,BV=64,w=4,ns=2
chunk_gated_delta_rule_fwd_kernel_h_blockdim64=BV=16,w=4,ns=2
recompute_w_u_fwd_kernel=BK32xBV32,w=4,ns=2` + `(8 kernels)`; env witness 19
vars. Logs `logs/tp8gdn/` (`gate.out`, `quick_probe.log`, `numerics-gdn.json`,
`s2.log`, `p1.log`), trace
`results/quick_probe/20261214T232252154570-attach-07f9ce3d1c30.json`,
scoreboard row `2026-12-14T23:22:52Z` (note updated with the gate waiver story).

| cell | tp8moe | **tp8gdn** | delta |
|---|---:|---:|---:|
| c1 ms (t/s) | 17.915 (55.8) | **17.957 (55.7)** | +0.04 (flat) |
| c8 ms / agg | 51.633 / 154.94 | **51.532 / 155.24** | -0.10 / +0.30 (flat) |
| prefill_4096 t/s | 2137.908 | **2160.066** | **+22.16 (+1.04 %)** |
| TTFT@4096 ms | 1915.892 | **1896.239** | **-19.65** |
| TTFT@512 ms | 438.727 | **438.257** | -0.47 |
| S2 ms (t/s) | 1914.15 (2140.0) | **1895.6** (1894.9/1896.3; 2160.8 t/s) | **-18.55 (-0.97 %)** |
| P1 ms (t/s) | 66 577.8 (1969.3) | **66 009.6** (65 973.6/66 045.6; 1985.7 t/s) | **-568.2 (-0.85 %)** |

Caveat: KV 539,812 vs tp8moe 536,707 = +0.6 % boot spread (recorded, not a
regression; both in the 537-540k repack-family band, notes/38 s11).
vs tp8repack: prefill +69.4 t/s (+3.32 %), TTFT@4096 -62.9 ms, S2 -62.3 ms,
P1 -2128 ms. **Acceptance: prefill_4096 >= 2150 -> 2160.07 (+10.1) AND
S2 <= 1908 -> 1895.6 (-12.4): both legs pass -> ADOPTED; canonical `tp8gdn`
(19-var env, `.so 66b8fb13`, tree `07f9ce3d1c`).**

**Transfer >100 % (transfer band 1.0-1.5x for small config deltas):** the paired
L1 predicted -12.06 ms; e2e measured -19.65 ms TTFT@4096 / -18.55 ms S2 /
-568 ms P1 = ~150 %. Same direction as HC (L1 -24.9 ms -> S2 -30.5 ms = 123 %);
MoE was 50-60 % (L1 -28.4 ms/48L -> e2e -13..-17 ms). The probe chain covers
the GDN chunked kernels; e2e also carries the non-chain per-layer work (and
this boot had NO rebuild drift: same `.so`, same env + 2 flags) -> clean flag
effect. Honest band: **1.0-1.5x**, not a point estimate.

**Parity:** attach 2160.07 / 2190 = **0.986x**; S2 1895.6 ms vs the 4096/2190 =
1870.3 ms basis = **0.987x**; vs the older 1902 ms yardstick = **1.003x**
(1895.6 ms is 6.4 ms faster); P1 1985.7 vs 1728 = 1.149x; c1 55.7 vs 46.2 =
1.21x. Progression: tp8repack 0.955x -> tp8hc 0.968x -> tp8moe 0.976x ->
**tp8gdn 0.986x (attach) / 0.987x (S2)**; remaining ~30 t/s / 1.4 % on the
attach-4096 cell, S2 parity crossed vs the 1902 yardstick.

**c1/c8 flat within noise:** c1 17.957 vs 17.915 (+0.04 ms), c8 51.532 vs
51.633 (-0.10 ms), agg 155.24 vs 154.94 (+0.30) — prefill-only lever; decode
path untouched (the overrides touch chunk_o/recompute only; c8 is trusted only
after the s11 gate, and this row's gate is GREEN).

**D-band flake (waived by lead; tooling fixed in s17.2):** the dedicated gate
run `logs/tp8gdn/gate.out` was **GREEN at 07:21:07**: prompt_ppl 1.231880,
batch1 [1.1195, 1.1195] repeat-identical, batch8 1.072-1.251 (median 1.1646),
first_div [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61], 8/8 coherent. The
attach's own auto-gate attempt-1 (`logs/quick_probe/gate-20261214T232107Z-tp8gdn`,
`numerics-quick.json`) flagged **D-only**: first_div
[4,4,4,4,4,24,27,27,27,27,27,27,27,61,61,66] — one sample at 66 vs the 64 cap;
min 4, no 1-3 corruption signature; A/B/C/E/G GREEN; quick_probe rc=7. The
`--no-strict` retry re-ran the gate
(`logs/quick_probe/gate-20261214T232153Z-tp8gdn`) -> **GREEN**; row appended
`gate=GREEN`. Lead waived: late tie-flip class (same as MTP's D-only 69),
config-only prefill override is bitwise identical and does not touch decode.
The old "3-64" band was too tight at the upper end; see s17.2.

### 17.2 D-band tooling fix (`scratch/numerics_gate.py`; notes/38 s11)

D criterion changed from "every first divergence in [3, 64]" to **fail only if
any first divergence < 3** (the build#2 corruption signature: rows 5-8
scrambled -> 1-3); **values > 64 are now a recorded warning** ("late tie-flip",
seen 66 on the healthy round-5 boot and 69 on MTP). The message string and the
`notes/38` s11 line are updated ("fail on <3; >64 = late tie-flip warning").
Verified on existing logs: dedicated tp8gdn GREEN; `tp8moe`/`tp8gdn` GREEN;
the round-5 flake dir (D 66) -> GREEN + warning; corrupt `iso-fix`/`iso-nogdn`
still RED (D-low [1,1,1,1,1,2,2,3] + C/E) — i.e. the corruption signature is
still caught by D (and C/E), the upper band no longer flakes. `scratch/` is not
a git repo (tooling file edited in place); the notes/38 change is in the docs
mirror commit.

## 18. Round-6 negatives: T1 GDN `chunk_h` rewrite + T4 decode glue fusion (closed; no boot of their own)

**Round-6 window (2026-12-15 07:53–09:08, +08):** kernel-rewrite phase, four parallel
engine-free L1 lanes on disjoint GPU pairs — **T1 `moerepack` GDN `chunk_h`** (dev 0–1),
T2 `prefill-attn` QSA fulltail (2–3), T3 `port-moe` MoE w2 expert-loop (4–5), T4
`kernel-fusion` decode glue (6–7); engine lane only after the lead's GO (hard stop 08:40
for L1). Rules: no csrc/`vllm` edits in L1 except the one owner file, no rebuild/boot in
L1, HIP candidates allowed **standalone in `scratch/`** (`hipcc --shared`) with the engine
op from the unchanged `.so` as the same-process current arm. Hygiene: 0 engine containers
during L1, disjoint leases, `rocm-smi` 0 % between runs, tree `30f0771429` and `.so
66b8fb13` untouched through L1. The two adopted wins of the round are T3 (MoE w2
expert-loop + M-gate, **§19**, canonical row `tp8k6f`) and T2 (QSA fulltail, `f5582a8af1`,
`notes/49` §8.2); T3's production change and the round-6 e2e boots are recorded in §19 and
`notes/50`, the round-6 overview. **T1 and T4 closed negative — no boot was spent on
either.** Sources: `scratch/k6_chunkh/result.md` (T1), `scratch/k6_glue/{result.md,
for_report.md,census.csv,probe.py,cat_q8.cu}` (T4).

### 18.1 T1 — GDN `chunk_h` rewrite: 0 ms recovered (closed; GDN residual ≈74 ms is kernel-redesign-only)

**Target:** `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` — the largest GDN chunked
piece, **22.2 ms/36L = 0.617 ms/layer** (trace), residual GDN ≈74 ms. Harness:
`scratch/k6_chunkh/chunkh_probe{,2,3}.py` (chain `chunk_gated_delta_rule_fwd` at T=4096,
H=6, Hg=2, K=V=128, BT=64, with the `tp8gdn` pins active: chunk_h 16x4, chunk_o 64x64x4,
recompute 32x32+w4s2) and `chunkh_diag.py` (direct kernel timing + feature/dot switches);
paired A/B, 8 alternating rounds × 3 reps, per-round median delta + CV. Raw:
`results/kernel/moe/gdn-r6-chunkh-20261215-0800/` (probe/probe2/probe3/diag logs + CSVs),
leases `…5972a643` (07:54:13–07:58:15) and `…abc00864` (07:59:57–08:00:12), both released
(rocm 0 % ×8 after each; no container/boot); tree/`.so` untouched.

**Baseline measured:** chain 1.356–1.360 ms/layer; **`chunk_h` alone 0.557–0.569 ms/layer
steady** (×36 = 20.1–20.5 ms; first two post-warmup medians 0.630–0.633; trace 0.617/22.2 —
consistent). 48 programs (`V/16=8` × `H=6`) on 60 CUs, 64 sequential chunks, **1 block/CU**
(2-stage LDS already 43–56 KB; 3 stages OOM: "Required 67584, Hardware limit 65536"). So
there is ≤1.25× CU-fill headroom in any parallelism scheme.

| candidate (paired A/B, chain delta; ×36 = per prefill) | Δ ms/layer | ×36 | round-CV | numerics vs base |
|---|---:|---:|---:|---|
| configs vs pinned 16x4s2: s1 / w8 / w2 / BV8 / BV8w8 / BV32 / BV32w2 | +0.032 / +0.250 / +0.902 / +0.382 / +0.359 / +0.740 / +3.491 | +1…+126 ms | 1–44 % | — (all worse) |
| repeat arm (control) | 0.000 | 0.0 | — | — |
| **single-tile K=128** `h_v2` (2 dots instead of 4; `[K,BV]` state) 16x4s2 | **+0.031** | **+1.1** | 3–4 % | **bitwise identical** (o 0/3,145,728; final 0/98,304) |
| single-tile s1 / w8 / w2 / BV8 | +0.074 / +0.508 / +1.240 / +0.336 | +2.7 / +18.3 / +44.6 / +12.1 | | bitwise identical |
| **transposed state** `h_v3` (`[BV,K]`; dots N=64/128 instead of N=16) | **+0.281** | **+10.1** | 29 % | bitwise identical |
| transposed s1 / w8 / w2 | +0.229 / +0.379 / +0.776 | +8.3 / +13.6 / +27.9 | | bitwise identical |
| **fp32 dots** (b_w/b_k → fp32; f32/f16, f16/f32, f32/f32) | +0.510 / +0.612 / +1.307 | +18.4 / +22.0 / +47.1 | 8–14 % | maxabs 7.6e-6–1.0e-5 (state kept fp32 for the dot) |
| fp32 dots w8 | +2.59 / +3.46 | +93 / +125 | | | |

Config space is therefore exhausted (pinned 16x4s2 is the optimum of BV∈{8,16,32} ×
w∈{2,4,8} × s∈{1,2,3}); **halving the dot count, enlarging N, and fp32 dots all fail** →
the cost is proportional to the MACs, executed by Triton's fp16 `tl.dot` at low efficiency.

**Mechanism (the actionable finding):** an `h_dbg` copy of the kernel with
`DO_DOT1/DO_DOT2/DO_G` switches (16x4s2; copy 0.728 ms/layer, use ratios) gives
`no_dot1` 0.348, `no_dot2` 0.420, **`no_dots` 0.216**, `no_g` 0.585, `no_store` 0.582, so
**the two dependent `tl.dot` chains are ≈70 % of `chunk_h` (≈0.39 of 0.56 ms/layer)**;
loads/stores/g/loop ≈0.16–0.22. Dot throughput: 805 M MAC = 1.61 GFLOP/layer in ≈0.39 ms →
**≈4.1 TF ≈ 15 % of the 26.4 TF fp16 peak** (overall kernel 2.4–2.9 TF); the dots are
serialized (`w@h` → elementwise → `k^T@v` → next chunk). Feature decomposition via the
kernel's own flags (g=None / v_new=None / ht=None / h0=None) is drift-noise (±0.05–0.08 ms
unpaired); none is a lever.

**Two-level chunk scan — rejected on math + occupancy:** the recurrence is affine, not a
scalar decay: `H' = a·H + K^T D (u − W H) = (a I − K^T D W) H + K^T D u` with
`a = exp(g_last)`, `D = exp(g_last − g)`. Combining segments needs the K×K transition
`A_seg = Π (a_i I − C_i)`, `C_i = K_i^T D_i W_i` (rank ≤ BT=64): building C_i is
128·64·128 = 1.05 M MAC and each K×K product is 128³ = 2.1 M MAC ≈ **the whole per-chunk
work** (2.1 M MAC) → the combine adds ≥2× work, plus a second pass; the parallelism
headroom is 60/48 = **1.25×** (1 block/CU; more blocks do not raise occupancy) → 1.25× fill
vs ≥2–3× extra work = strictly worse. `h0 = 0` only removes the transition matrix for
segment 0; segments ≥1 still need `P_t·H_start` or a re-run. K-split is blocked by the
`w@H` coupling; V-split beyond 8 blocks (BV=8) is worse (+13–14 ms ×36).

**HIP candidate — assessed, not attempted (allowed but not funded):** the only remaining
path that attacks the 15 %-of-peak fp16 dots: 48 blocks × 256 threads; H fp32 8 KB + a
transposed fp16 copy 4 KB in LDS, w/k 16 KB each, v 2 KB (~46 KB, 1 block/CU); dot1 with
`v_dot2_f32_f16` inline asm (k-contiguous w, transposed fp16 H), dot2 with transposed
`b_v[c][j]`/`k[k][j]` (row padding vs 32-way bank conflicts). Expected ceiling:
`chunk_h` 0.56 → 0.27–0.38 ms/layer = **−0.18…−0.29 ms/layer = −6.5…−10.4 ms/36L**, i.e.
at/below the −10 ms gate even if it works, ~1.5–2 h with bounded (non-bitwise, fp16-dot2
accumulation) numerics. **Deprioritized**: the same 15 %-of-peak Triton-dot wall governs
recompute/chunk_o/kkt, so the GDN residual ≈74 ms is kernel-redesign-only and a HIP
`chunk_h` alone is marginal.

### 18.2 T4 — decode glue fusion: no single-slot fusion clears the gates (follow-up only)

**Window:** dev 0–1 (`t4-glue-fuse`), lease released 08:11; GPUs 0 %, no container/boot,
tree untouched. Artifacts `scratch/k6_glue/` (census 76 rows, 1996 c1 / 3003 c8 kernels).

**Budget correction (the key result):** `norm_elem` 3.39 ms over 811 c1 (5.75/1279 c8) is
**profiler kernel duration**; the **measured in-graph marginal of a glue launch in a dense
mixed graph is 1.96 µs** (1.81 µs back-to-back), not the 4.03–4.09 µs trace duration. So
all 811 c1 glue launches cost ≈1.6 ms of real stream time and the epilogue-able share is
≈0.9 ms — even absorbing every launch into a producer with zero work stays below the
−1.5 ms c1 gate.

**Measured prototype (bitwise-exact):** fused `torch.cat(2 HC chunks) + quantize_q8_1` at
the real c8 shape (`[4,2560]×2 → [8,2560]` fp16 + `[8,720]` int32 q8_1,
`scratch/k6_glue/cat_q8.cu`) vs the engine's own ops from the unchanged `.so 66b8fb13` in
the same process, paired alternating graph rounds ×10: **5.39 µs/chain (CV 4.4 %) →
2.17 µs (CV 1.8 %)**; in a dense mixed graph 6.52 → 2.21 µs/chain (**−4.31 µs**) →
**−0.405 ms/step c8** (93.9 chains/step; per layer 2× = −8.6 µs; ×48 = −0.414 ms) and
**c1 0**; numerics: fp16 cat bitwise-equal, q8_1 **byte-exact** (0 diff bytes). The best c1
epilogue (quantize into the `hc_up_gate` producer, 96 calls = 2/layer) is marginal 1.96 µs
minus ~0.3 µs work → **≈ −0.16 ms c1**, 0 c8 — below the −0.8 ms negative line and it needs
`skinny_gemms_llmm1.cu` + Python plumbing.

**Where the c8 glue money is:** the 4-row HC-chunk rejoin `torch.cat` — 328.9 calls/step,
1.558 ms raw trace (281.8 two-input chunk cats at ≈4.5 µs each for 40 KB — the
`CatArrayBatchedCopy` kernel, not the launch). They exist only because `_native_hc_mix`
chunks rows 5–8 into 2×4; the durable fix is the **HC 8-row template / HC-Q8 path** (HC
lane; `notes/42` §9; open item = up-gate parallelisation), which also halves HC kernel calls
at c8 (192 → 96). The cat+quantize fusion is the fallback if chunking stays: −0.41 ms c8.

**Round-7 follow-up price (measured marginals, 6–8 producer TUs, no HC-8row double count):**
quantize-into-`hc_up_gate` −0.16 c1; silu+quant into gate_up GEMV −0.16/−0.15; AR-copy into
producer epilogue −0.19/−0.17; residual-add into hc_norm −0.08; scalar_sigmoid_mul into
`_hc_gemv` −0.08; QSA chain fusion −0.15; fill removal −0.09/−0.25; cat+quantize −0.41 c8 →
**≈ −0.9…−1.0 ms c1, ≈ −1.5…−2.0 ms c8** — c1 below the gate, c8 only reachable with the
HC-chunking fix counted. **Recommendation: do not fund a glue-fusion rebuild; if round 7
wants one item, take the HC 8-row path (HC lane), not a T4 epilogue.**

### 18.3 Round-6 process/hygiene (for the record)

L1 was fully engine-free: four disjoint 2-GPU leases, no engine container, no boot, no
csrc/`vllm` edits except each track's pre-agreed owner file, no csrc rebuild; tree
`30f0771429` and `.so 66b8fb13` byte-identical through the window; `rocm-smi` 0 % ×8 on
every release. T1 and T4 both ran paired/same-process A/B against the engine's own op on
the unchanged `.so`, so their negatives are same-binary statements, not probe-baseline
claims (the round-4 lesson, §16.1/§19.2 of `notes/99`). T3 and T2 then used the engine lane
after the lead's GO: `tp8k6off`/`tp8k6` (b1 `.so a721d9e7`, c8 +2.1 ms w2-loop bug,
JIT-polluted first attach) are diagnostic; the canonical pair on `.so b2 45e121a9` is
`tp8k6fo` control → **`tp8k6f` treatment (21 vars) = canonical row** (c1 17.942 / c8 51.670
/ prefill_4096 2260.634 / TTFT@4096 1811.881 / S2 1813.25 / P1 63,230.2; ΔS2 −81.75 ms,
ΔP1 −2,805.3 ms, Δc8 +0.09 = noise; both gates GREEN; **prefill parity vs llama.cpp
crossed: pp4096 1.032×, S2 1.031×, P1 1.20×**). `.so` epochs/backups
`scratch/_C.abi3.so.{66b8fb13,a721d9e7,45e121a9}.bak`; builds
`logs/k6_moe_build.log` (b1) / `logs/k6_moe_build2.log` (b2); T3's op table, M-gate,
c8 attribution and JIT caveat are §19 (port-moe); T2's kernel/L1 and its e2e share are
`notes/49` §8.2/§9.

---

## 19. Round-6: MoE w2 expert-loop + M-gate (T3) — adopted; canonical `tp8k6f` (+ T2 QSA fulltail)

**Target.** MoE expert family = 630 ms of the 4096-token prefill (`notes/37` §6); w2 (down
projection, Q8_0 `[E=512, N=2560, K=96]` per rank at TP8 = 3 blocks/row, 261,120 B/expert) was
**3.90 ms/layer** in-engine = 1.40 GB load volume → 349 GB/s = **45 % of the 769 GB/s roof**, with
grid `(20, 5568)` = **111,360 blocks/layer**; the round-4 two-phase loader was already adopted
(§16). **Diagnosis** (probe `scratch/k6_moe/w2_probe.cu`, `results/kernel/moe/k6-w2-20261215/`;
same tile/body, 107,080 blocks = routed only, probe two-phase 3.516 ms vs engine 3.903): weight-load
phase **1.96 ms** + compute/sync **1.81 ms**; two wastes — each expert's 261 KB w2 is re-loaded
**~10.9×/layer** (1.40 GB load volume vs **134 MB unique**), and the K loop runs **4 dot calls for
3 real blocks** (25 % zero-padded dp4a). w2 is neither at the byte roof nor at the dp4a roof (5.2 TF
= 10 % of int8 peak): it is tiny-block latency + re-read bound. Probe's two-phase arm is 3.516 vs
the engine's 3.903 (11 % offset: probe grid 4 % smaller + skew/shared expert) → the design signal
is ratio-anchored, then settled by the in-engine op A/B below (round-4 probe-baseline lesson,
`notes/38` §13.1).

**Candidate `moe_q8_0_expert_loop`** (standalone HIP prototype first, `scratch/k6_moe/w2_probe.cu`):
one block = (128-row tile) × (a chunk of token blocks of ONE expert); the weight tile is loaded
**once** into the same LDS layout and the block walks CHUNK token blocks, reloading only the
0.9 KB activation tile per step; the K loop stops after the real 3 blocks. Table-free variant needs
only `grid.y = ceil(nblocks/CHUNK)` (reload the weight tile when `expert_ids` changes inside the
chunk). Probe (hipEvent median, 5–7 reps, two independent runs agree): two-phase 3.516/3.512 →
**CH16 2.166/2.169 ms/layer (−38.4 %, CV 0.1–0.2 %)**, CH8 2.291/2.292, CH4 2.421, CH8 no-table
2.348, CH8 no-KFIX 2.682 (KFIX alone −0.39 ms; weight amortization −0.83 ms); numerics **bitwise
identical** vs two-phase (0 / 104,857,600 half elements). Target ≤2.6 ms/layer and gate
≥−50 ms/48L both met on the probe; the absolute (ratio-anchored) projection 2.40 ms/layer =
−72.5 ms/48L over-predicted — see the in-engine numbers.

**In-engine op A/B** (`torch.ops._C.ggml_moe_a8` — the op the prefill calls — w2 [512,2560,96] Q8_0,
topk=10, uniform routing, `VLLM_GFX906_MOE_TWO_PHASE=1` in all arms, CUDA-event median of 10–15;
`scratch/k6_moe/inengine_w2_bitwise.py` (M=4096) and `inengine_w2_ab.py` (M=8/512/4096), CSV
`scratch/k6_moe/inengine_w2_ab.csv`). Same-binary kernel delta, **b2** (`45e121a97a8c`, M-gated):

| M (shape) | flag off µs/layer | `W2_LOOP=16` µs/layer | Δ | ×48L | output sha256 (both arms) |
|---|---:|---:|---:|---:|---|
| **8** (c8 decode tier, 80 routes) | **88.3** | **88.0** | 0 (loop gated off = old two-phase) | 0 | `2aeef882f8934cc9…` |
| 512 (TTFT@512 prefill, 5120 routes) | 664.5 (min 654.6) | 620.6 (min 587.4) | −43.9 µs (−6.6 %) | **−2.1 ms** | `f9e9f804e1dfeb18…` |
| 4096 (S2/P1 prefill, 40960 routes) | 3905.4 (min 3901.6) | **2726.6** (min 2722.7) | **−1178.8 µs (−30.2 %)** | **−56.6 ms** | `29b8c1449daafee9…` |

On **b1** (`a721d9e7`, un-gated) M=4096: off **3905.2** → CH8 **2779.4** (−28.8 %, −54.0 ms/48L)
→ CH16 **2725.4** (−30.2 %, −56.6 ms/48L), min 2722.5/max 2741.4, all arms sha256
`29b8c1449daafee9…` + sum −714241.0 identical → **bitwise identical**. Standard harness
(`kernels/gfx906_moe/prefill_tile_probe.py --m 4096 --tiles 0 --reps 3 --routing uniform`):
w1 7088.6 → 7087.8 (untouched; gate is w2-only), w2 3909.1 → 2750.6, chain 11916.0 → 10755.3 =
**−55.7 ms/48L** (W=8 chain −55.8).

**The c8 +2.10 ms regression and the M-gate (`428a312ace`).** The first treatment boot (`tp8k6`,
21-var env on b1) showed **c8 53.665 vs control 51.559 = +2.10 ms (+4.1 %)**, agg 149.1 vs 155.2;
reproduced on the warm re-attach (53.643) → not JIT/noise/routing. Mechanism: `_gguf_moe_use_mmq`
returns True for `num_tokens >= _gguf_moe_mmq_min_tokens()` = **5** (`gguf.py:1077`), so the **c8
decode tier (M=8) takes the MMQ `ggml_moe_a8` path** → `ggml_moe_q8_0_q8_1_cuda` → the un-gated w2
loop ran at M=8. Op-level on `a721d9e7` (`inengine_w2_ab.py`): **M=8 off 87.2 → CH16 121.6 µs/layer
= +34.4 µs/layer = +1.65 ms/48L**, output bitwise identical (`2aeef882…`); the loop's grid
collapses to `20 × ceil(76/16) = 5` = **100 programs** vs the two-phase's ~1480 → latency-bound.
**Fix**: loop only when `w2_loop > 0 && ncols_x <= 4*QK8_0 && (ncols_x % QK8_0) == 0 && ncols_y >=
1280` (2-line gate in `ggml_moe_q8_0_q8_1_cuda`); for the w2 call `ncols_y` = routed token slots =
M·topk = 10M → `>= 1280` ⇔ **M ≥ 128** at topk=10: prefill M=512/4096/131k take the loop; decode
tiers M≤8 (≤80 slots) and untested M=9–127 keep the two-phase kernel byte-for-byte; w1
(`ncols_x=2560`) excluded as before. Verified on b2: M=8 off 88.3 / CH16 88.0 µs/layer (gated off,
`2aeef882…`); M=512 664.5→620.6 (`f9e9f804…`); M=4096 3905.4→2726.6 (`29b8c144…`). b2 boots:
c8 **51.670 vs control 51.580 = +0.09 ms** (|Δ| ≤ 0.3 PASS).

**Production change / env semantics.** `csrc/quantization/gguf/moe.cuh`: `moe_q8_0_expert_loop`
kernel + dispatch, +180 lines (`807ee3a83a`), then the M-gate (`428a312ace`). Env
`VLLM_GFX906_MOE_W2_LOOP=<chunk>` — read in C++ only via `std::getenv` in a function-local static
in `ggml_moe_q8_0_q8_1_cuda` (parsed once at first w2 dispatch → must be in the boot env);
**`=16` recommended** (CH16; `=8` alt; `=1` maps to chunk 4; unset/0 = two-phase byte-for-byte).
No Python/`envs.py`/`gguf.py` wiring, no other env: it layers on the 19-var `tp8gdn` FINAL_ENV (w1
still `VLLM_GFX906_MOE_TWO_PHASE=1`). No new VRAM, LDS unchanged (20.2 KB), decode M≤8 untouched,
output bitwise identical. Commits on `gfx906-opt` (not pushed): **`807ee3a83a`** (w2 loop) →
**`f5582a8af1`** (T2 QSA fulltail, `notes/49`) → **`428a312ace`** (M-gate; = HEAD at the final
boots).

**Builds / epochs / anchors.** b1: `_C a721d9e7b09441e7…` 131,504,616 B 08:09:23 (`_rocm_C
772de2534a7fbe7f…`, `_C_stable cde6c8baf7e97196…`, `_moe_C 024db51226457757…`); build
`logs/k6_moe_build.log` (`BUILD_EXIT=0` 08:09:26, cold 125-target, `vllm-0.1.dev12648+g30f077142…`);
backup `scratch/_C.abi3.so.66b8fb13.bak`. b2: `_C 45e121a97a8c4779…` 131,500,568 B 08:47:51
(`_rocm_C db821bb446dcf082…`, `_C_stable 8ac5b949149dffae…`, `_moe_C cc3d65da65eb432d…`); build
`logs/k6_moe_build2.log` (`BUILD_EXIT=0` 08:48, `vllm-0.1.dev12651+g428a312ac.rocm714`); backup
`scratch/_C.abi3.so.a721d9e7.bak`. **`bin_stale` story**: b1 rows read `bin_stale=1
csrc_dirty_since_build=1` — a build-anchor artifact, not a content mismatch (anchor =
`30f0771429`, HEAD at link 08:09:23, while the built `moe.cuh` was committed 2 min later as
`807ee3a83a`; content matches: 0 csrc newer than `.so`, diff = `moe.cuh` only, new kernel proven
by the op A/B); **b2 rows read `bin_stale=0 csrc_dirty_since_build=0`** (anchor `428a312ace`
committed before the build; `moe.cuh` mtime 08:41:47 < link 08:47:51; 0 csrc newer) → the
commit-before-build rule (`notes/40`).

**Boots and rows** (engine lane only after the lead's GO; QM owns lease/container/teardown; all
gate-first + attach + S2 2 reps w1 + P1 2 reps w0; scripts `scratch/k6_moe/tp8k6_measure.sh`,
`k6_compare.py`; artifacts `results/kernel/moe/k6-w2-20261215/`, logs `logs/tp8k6*/`,
`logs/ab/server-tp8k6*.log`, `results/2026-12-15/l3/*tp8k6*`).

| cell | `tp8k6off` b1 ctrl (19v) | `tp8k6` b1 treat (21v) | `tp8k6fo` b2 ctrl (19v) | **`tp8k6f` b2 treat (21v) canonical** |
|---|---:|---:|---:|---:|
| c1 ms | 17.991 | 18.005 | 17.971 | **17.942** |
| c8 ms / agg | 51.559 / 155.2 | **53.665 / 149.1** ← ungated loop at M=8 | 51.580 / 155.1 | **51.670 / 154.8** |
| prefill_4096 t/s / TTFT@4096 | 2162.143 / 1894.4 | **1544.696 / 2651.66** (cold JIT) → warm **2267.821 / 1806.139** | 2158.765 / 1897.382 | **2260.634 / 1811.881** |
| TTFT@512 ms | 436.9 | 431.8 / 433.8 | 438.809 | **433.310** |
| S2 4096/256 ms | 1894.8/1895.6 → 1895.2 | 1810.2/1812.5 → 1811.35 | 1897.1/1892.9 → 1895.0 | **1813.4/1813.1 → 1813.25 (2258.9 t/s)** |
| P1 131072/1 ms | 65 972.7/66 037.6 → 66 005.15 | 63 153.0/63 222.8 → 63 187.9 | 66 009.3/66 061.7 → 66 035.5 | **63 201.7/63 258.7 → 63 230.2 (2073.0 t/s)** |
| gate | GREEN | GREEN | GREEN 08:53:27 | **GREEN 09:03:50** |
| env_sha / bin / bin_stale | 17f12669 / a721d9e7 / 1 | 56563a5d / a721d9e7 / 1 | 17f12669 / 45e121a9 / 0 | **56563a5d / 45e121a9 / 0** |

**Final same-binary comparison `k6_compare.py tp8k6fo tp8k6f`** (b2, 19 vs 21 vars; T2 `f5582a8af1`
is Python-only and in HEAD for both boots; control boot started at `807ee3a83a` and imported the
pre-T2 `qsa.py` with the QSA flag absent — its gate/timings are identical to `tp8gdn`):

| metric | control `tp8k6fo` | treatment `tp8k6f` | Δ | rule | verdict |
|---|---:|---:|---:|---|---|
| S2 ttft ms | 1895.0 | **1813.25** | **−81.75 (−4.31 %)** | ΔS2 ≤ −55 | **PASS** |
| c8 ms | 51.580 | 51.670 | **+0.09 (+0.17 %)** | \|Δc8\| ≤ 0.3 | **PASS** (restored; b1 +2.10) |
| P1 ttft ms | 66 035.5 | **63 230.2** | **−2 805.3 (−4.25 %)** | ΔP1 ≤ −1500 | **PASS** |
| c1 / TTFT@512 / prefill_4096 | 17.97 / 438.8 / 2159 | 17.94 / 433.3 / 2261 | −0.03 / −5.5 / +4.72 % | — | flat / T3 at M=512 / clean (warm-up) |

`ACCEPTANCE (ΔS2 ≤ −55 AND |Δc8| ≤ 0.3 AND ΔP1 ≤ −1500): PASS → ADOPT BOTH` → **canonical
`tp8k6f`** = 21-var env (19-var `tp8gdn` FINAL_ENV + `VLLM_GFX906_MOE_W2_LOOP=16` +
`VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`), `.so b2` `45e121a9…`, tree `428a312ace`, KV 536,707 (2.05×),
env_sha `56563a5d`. **Transfer**: T3 −56.6 + T2 −22.2 = −78.8 ms expected → measured −81.75 ms S2 /
−85.5 ms prefill_4096 = **104–108 %**; T3's share is the full −56.6 ms (the 4096 prefill is
T3-dominated; TTFT@512 −5.5 ms ≈ the M=512 op −2.1 ms + T2's small-share + noise). **vs `tp8gdn`**
(66b8fb13): prefill 2160.07 → 2260.63 (+4.65 %), TTFT@4096 1896.24 → 1811.88 (−84.4 ms), S2 1895.6
→ 1813.25 (−82.35 ms), P1 66 009.6 → 63 230.2 (−2 779.4 ms); c1/c8/agg within noise. **Parity
crossed**: prefill 2260.63/2190 = **1.032×**, S2 2258.9/2190 = **1.031×**, P1 2073.0/1728 = 1.20×
(`notes/37` rev 5.26).

**Attribution / caveats.**
* **Batch-8 PPL sets differ — NOT attributable (round-7 correction, `notes/38` §13.11)**: ctrl
  batch8 [1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15, 1.118] vs treat [1.077, 1.188, 1.052,
  1.11, 1.059, 1.064, 1.054, 1.181] — both healthy (1.00–1.35), D first-div ctrl [4…61] / treat
  [4…29] (all ≥3), coherent 8/8; **prompt_ppl 1.2318803027669676 and batch1 [1.119467, 1.119467]
  identical to the last digit**; w2 bitwise identical at M=8/512/4096. The round-6 reading of the
  set shift as QSA fulltail's 3e-5 numerics is **withdrawn**: the batch-8 PPL set is stochastic at
  near-tie tokens even for the same 21-var env (`tp8k6f` vs `tp8k7fo`; `notes/38` §13.11,
  `notes/51` §5, `notes/99` §19.2); deterministic anchors = prompt_ppl + batch1, and QSA's numeric
  case rests on the kernel-level max abs 3.05e-5. c1 unchanged (17.94 vs 17.97) — QSA fulltail is
  prefill-only.
* **JIT caveat**: a fresh process's **first >512-token prefill pays ≈757 ms** one-time Triton
  compile of `_qsa_ft_prefill_kernel` (the gate prefills ≤512-token prompts → narrow path). In
  `tp8k6`'s first attach the `prefill_4k` cell read 1544.696 t/s / 2651.66 ms; the warm re-attach
  gave 2267.821 t/s / 1806.139 ms; S2's discarded warmup absorbed it (rep0 1810.2 = rep1 1812.5).
  `tp8k6_measure.sh` now sends one 4096-token prefill (max_tokens=1) before the gate/attach →
  `tp8k6f` attach clean 2260.634 t/s / 1811.881 ms. Recorded as a round-6 process caveat
  (`notes/40`).
* **Rebuild drift: none.** b2 control ≡ `tp8gdn`: c1 +0.07 %, c8 +0.09 %, prefill −0.05 %, S2
  −0.03 %, P1 +0.04 %. b2 control c8 51.580 ≈ b1 control 51.559 ≈ tp8gdn 51.532 (baseline for the
  c8 check). The same-binary pair `tp8k6fo`/`tp8k6f` isolates both flags from drift.
* **Row chain**: `tp8gdn` → **`tp8k6f`** (canonical), with same-binary control `tp8k6fo`;
  b1 diagnostics `tp8k6off`/`tp8k6` kept (the first `tp8k6` attach row is JIT-polluted and its c8
  carries the un-gated-loop bug; the warm re-attach 08:39:51 is diagnostic only).
* **Limits**: w1 was not attempted (same pattern: K-chunk outer loop + CHUNK×4 fp32 accumulators
  per thread, 32 regs at CH8; w1 load volume 3.7 GB vs 267 MB unique, loader ≈50 % of 7.14 ms →
  estimated −50…−77 ms/48L, needs a separate kernel because a w1 row-tile is 320 KB > LDS;
  round-7 item, `notes/37` rev 5.26); M=9–127 prefills are untested with the loop (gated off);
  skew routing in e2e (not the uniform op probe) is covered by the boot rows only.

**Artifacts.** `scratch/k6_moe/{result.md, e2e_rows.csv, arms.csv, inengine_w2_ab.csv,
inengine_w2_ab.py, inengine_w2_bitwise.py, w2_probe.cu, tp8k6_measure.sh, k6_compare.py,
probe.log}` + copy under `results/kernel/moe/k6-w2-20261215/`; build logs `logs/k6_moe_build.log`
(b1), `logs/k6_moe_build2.log` (b2); boot logs `logs/tp8k6off/`, `logs/tp8k6/`, `logs/tp8k6fo/`,
`logs/tp8k6f/` and `logs/ab/server-tp8k6*-8100.log{,.meta.txt,.gate.json}`; L3 cells
`results/2026-12-15/l3/*tp8k6*`; backups `scratch/_C.abi3.so.{66b8fb13,a721d9e7,45e121a9}.bak`.

**Pointers.** Round-6 overview `notes/50` §2–§4; T2's kernel/L1 + e2e share `notes/49` §8.2/§9;
retro `notes/40` (commit-before-build, M-tier enumeration, warm-up-before-attach);
`notes/99` FINAL STATUS + §20 row 5 (w2 redesign → adopted as `tp8k6f`), `notes/37` §6/§7 rev 5.26
(ledger: w2 3.90 ms/45 % → 2.73 ms/layer op/66 % of the byte roof; parity 1.032×), `notes/29`
matrix (`tp8k6f` row), `notes/38` §13.1 (probe-baseline rule). This section is the T3
kernel/L1/M-gate/c8 record.

---

## 20. Round-7: MoE w1 expert-loop (T-A) — L1 win (−18…−25 %), e2e regression (+25–29 ms/4096), WITHHELD; op-vs-e2e reversal + round-8 plan

**Target.** w1 (gate+up, Q8_0 `[E=512, N=192, K=2560]` per rank at TP8 = 80 blocks/row, 2720 B/row,
522,240 B/expert, 267 MB/layer unique) was **7.08–7.11 ms/layer = 340 ms/48L** in-engine at M=4096
(`notes/33` §9.2: 48 × 7.30 = 350 ms trace; 19–20 % of the 4096-token prefill), i.e. 64 % of its byte
roof with only 48 % useful bytes. Two wastes: the 128-row tile computes **256 rows for 192 real rows**
(33 % wasted dot work, ×2 row-tiles) and re-loads a 128-row × 80-block tile (348 KB) per 8-token block
— **3.71 GB/layer load volume vs 267 MB unique** (~10.9× re-read). A w1 row tile does not fit LDS
(348 KB > 64 KB), so the w2 trick (whole-K tile in LDS) is not directly applicable.

**Kernel (L1, `scratch/k7_moe/w1_loop.cu`, probe `results/kernel/moe/k7-w1-20261215/`).**
`moe_q8_0_w1_loop<scalar_t, CHUNK>`: one block covers **all 192 rows** (6 rows/thread: `tx + 32*r`,
r=0..5; 1 token block of 8 tokens per `ty`) × a chunk of CHUNK consecutive token blocks; **K-chunk
outer loop** (20 chunks of 4 Q8_0 blocks = 128 values) so the per-K-chunk weight tile is **192 × 4
blocks = 26.1 KB in LDS**, loaded once per expert-run and reused across the chunk's token blocks
(table-free: chunk = 8 consecutive `expert_ids`; tile reloaded when `expert_ids[y]` changes; grid
`(1, ceil(block_num_y/CHUNK))`); per-token-block accumulators `sum[6][CHUNK]` in registers; activation
tile 8 tokens × 4 blocks = 1.15 KB per step; LDS 29.7 KB → 2 blocks/CU. Same per-output accumulation
order as the two-phase kernel (K-chunks 0..19, k=0,8,16,24, same `vec_dot_q8_0_q8_1_mul_mat`) →
**bitwise identical**. CHUNK ∈ {8,12,16}; `=8` recommended (CH12/CH16 within 0.5 % at M=4096 uniform;
CH8 best under skew: hot expert = 80 blocks → 10 chunks of 8 better tail balance); **CHUNK=4 was
pathological (155 ms/layer) and is not instantiated**; a vectorized `int4`/stride-36 LDS-dot variant
was **+22–32 % slower** (8.8 vs 5.8 ms/layer, bitwise) → reverted (kept the scalar 8×int path).
Env `VLLM_GFX906_MOE_W1_LOOP=<chunk>` read in C++ like W2 (default OFF; unset = current two-phase
byte-for-byte; w2 path untouched). Gate: `nrows_x == 192 && ncols_x >= 256 && ncols_x % 128 == 0 &&
ncols_y >= 2048` (w1 `ncols_y == M`); M=8/512/1024 must stay on the old path (ungated M=512 uniform
was **+21.9 %**, M=1024 +13 %/−9 %: at ~2–4 blocks/expert the loop exposes the tile-load latency;
M=2048 is the crossover).

**L1 in-engine op A/B** (`torch.ops._C.ggml_moe_a8` w1 call: w13 [512,192,2560] Q8_0, x1 [M,2560],
topk=10, block_size=0, `TWO_PHASE=1`; same tensors/process vs the scratch `.so`; median of 10;
`scratch/k7_moe/ab_final.jsonl`; all arms **bitwise identical**, mism 0, maxabs 0.0):

| M (routing) | engine µs/layer | CH8 | CH12 | CH16 | CH8 Δ | ×48L |
|---|---:|---:|---:|---:|---:|---:|
| 8 uniform | 178.2 | 170.8 (fallback) | — | — | −4.2 % (run-order) | 0 |
| 512 uniform | 1194.5 | 1192.3 (fallback) | — | — | −0.2 % | 0 |
| 1024 uniform | 1973.9 | 1974.4 (fallback) | — | — | +0.0 % | 0 |
| 2048 uniform | 3629.0 | 3261.8 | 3178.7 | 3466.1 | −10.1 % | −17.6 ms |
| 2048 skew64 | 3370.7 | 2692.2 | 2643.0 | 2967.6 | −20.1 % | −32.6 ms |
| **4096 uniform** | **7105.1** | **5799.3** | 5771.7 | 5776.6 | **−18.4 %** | **−62.7 ms** |
| **4096 skew64** | **6708.3** | **5033.8** | 5184.4 | 5178.6 | **−25.0 %** | **−80.4 ms** |

Target w1 ≤ 6.35–6.6 ms/layer → **5.80 (uniform) / 5.03 (skew)** ✓; L1 gate ≥ −40 ms/48L → **−62.7 /
−80.4** ✓. **Commit `a96adcbbb3`** (`perf(moe): w1 expert-loop — 192-row tile, K-chunked, token-block
batching (-18..-25 % w1, -63..-80 ms/48L)`): only `csrc/quantization/gguf/moe.cuh` (+169 lines;
`moe_q8_0_w1_loop` + dispatch; w2 untouched; default OFF; not pushed). Committed before the rebuild
on `e6369740d8` (lazy-AR, Python-only); isolation compile of the committed header passed
(`scratch/k7_moe/test_w1_prod.cu`: w1 loop, w1 M=8 fallback, w2 branch).

**b3 build** (`logs/k7_build.log`, `BUILD_EXIT=0` 10:09, anchor = committed HEAD `5e73433462` = w1 +
HC csrc + docs + lazy-AR; 7 files, +363/−41 since b2): `_C.abi3.so` **`bf98202199a5c66e…`**
131,716,624 B 10:08:37; `_rocm_C.abi3.so` `aff1dccc37c1dd13…` 40,855,160 B 10:06:27;
`_C_stable_libtorch.abi3.so` `91d6dec6cd888b24…`; `_moe_C_stable_libtorch.abi3.so`
`dcf94f2bbcdd67e3…`; version `0.1.dev12670+g5e7343346.rocm714`; `csrc` newer than `.so` = 0;
`moe.cuh` 09:58:24 / HC csrc 10:00:09 < links. b2 `45e121a9` backed up (`scratch/_C.abi3.so.45e121a9.bak`).

**b3 op A/B** (`scratch/k7_moe/inengine_w1_b3ab.py`, `b3_ab.jsonl`; same binary, `W1_LOOP=0` vs `8`,
same seed, median 10, sha+sum for bitwise): M=8 178.1→178.4 (gated), M=512 1194.2→1194.7 (gated),
M=2048 3629.0→3273.9 (−9.8 %, −17.0 ms/48L), **M=4096 uniform 7109.0→5820.8 (−18.1 %, −61.8 ms/48L)**,
**M=4096 skew64 6692.9→5047.0 (−24.6 %, −79.0 ms/48L)** — all bitwise identical, matches L1 within
1–2 %.

**e2e (same b3 binary; control `tp8k7fo` 21-var vs `tp8k7f` 23-var = +`W1_LOOP=8` +`HC_MIX_OUT=1`).**
`tp8k7fo` ≡ `tp8k6f` within ±0.5 % (c1 −0.18, c8 −0.02, prefill −0.16, S2 −0.07, P1 −0.13 %); gates
GREEN both (ppl 1.2318803027669676; batch-1 identical; D 21–29).

| cell | `tp8k7fo` control | `tp8k7f` (w1+HC) | Δ |
|---|---:|---:|---:|
| attach prefill_4k TTFT | 1814.45 ms (2257.4 t/s) | 1839.51 ms (2226.7 t/s) | **+25.06 ms (−1.36 %)** |
| S2 TTFT (4096/256) | 1811.95 (1812.6, 1811.3) | 1841.0 (1839.9, 1842.1) | **+29.05 ms (+1.60 %)** |
| P1 TTFT (131072/1) | 63,149.25 (63,126.8, 63,171.7) | 63,985.8 (63,961.8, 64,009.8) | **+836.55 ms (+1.32 %)** = 32 × 26.1 ms |
| warm-up 4096 | 1843.4 ms | 1863.7 ms | +20.3 ms |
| TTFT@512 | 432.85 ms | 435.18 ms | +2.33 ms (w1 gated off; noise) |
| c1 | 17.908 ms | 17.927 ms | +0.019 ms (flat) |
| c8 | 51.662 ms | 50.247 ms | **−1.415 ms → HC leg PASS** |

**Verdict: w1 leg FAILED in e2e** (needs ΔS2 ≤ −35 ms and/or ΔTTFT@4096 ≥ +60 t/s; got +29.05 ms and
−30.75 t/s) → **`VLLM_GFX906_MOE_W1_LOOP` withheld in round 7; commit `a96adcbbb3` stays in the tree
default-OFF.** Attribution: `HC_MIX_OUT` is decode-only in code — `_hc_mix_out_enabled()` is read only
in `_native_hc_mix`, reached only via `_native_mix` under `_use_native_decode_mix`, which rejects
rows > `_native_hc_mix_max_rows()` (= 8); prefill rows = 4096 take the old path; the b3 control binary
is clean → the prefill delta is attributable to `W1_LOOP=8`, 48 w1 calls per 4096-token prefill,
0 at M=512/c1/c8. `tp8k7f` stays as the w1 diagnostic row; **canonical = `tp8k7hc`** (22-var = 21-var
+ `HC_MIX_OUT=1`; c1 17.892 / c8 **49.889** (−1.773 ms vs control) / prefill 2260.3 / S2 1811.9 /
P1 63,184.95; gates GREEN; env_sha 836f9f04; HC leg PASS → adopted; see `notes/51` §5). The
optional `tp8k7ar` boot (24-var = 21 + HC + `CUSTOM_AR_PUSH=1` + `CUSTOM_AR_PUSH_LAZY=1`) **hung
before capture** — load witness normal 165.2 s (the lazy/load-safe fix itself worked: no 300 s cut),
and the 10:57:30 line `push-path buffers initialised on first use ... after the weight load` is
`logger.info_once(scope="global")` = **rank 0 only by construction**, so it means the deferred init
completed on all ranks (after both `all_gather_object` calls + `init_custom_ar` + `register_buffer`);
the hang is **after** the init — prime suspect the first-ever in-engine push-kernel execution
(rank-asymmetric all-reduce → `barrier_at_end` deadlock), then capture-context hazard, then gloo
`all_gather_object` under inference mode; `shm_broadcast` stalls at 10:58:29/10:59:29, not serving
at 10:59:46) → AR leg not measurable, **AR not adopted/skipped**; diagnosis and round-8 plan
(lockstep `force_ready()` from `load_model()`, `broadcast_object_list` instead of
`all_gather_object`, per-rank markers, `--enforce-eager` boot to separate kernel-vs-capture) in
`notes/45` §11.7/§11.8 (`4c17c21fc2`; `scratch/k7_ar/hang_analysis.md`).

### 20.1 The op-vs-e2e reversal: what is verified vs hypothesised

**Verified (positive):** the loop is faster in isolation under **every** routing shape tried, and the
routing explanation is excluded. `routing_stats.py` + b3 A/B, M=4096:

| routing | engine µs/layer | `W1_LOOP=8` | Δ | ×48L | expert-runs/8-block chunk | tile loads/layer | MB/layer |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 7109.0 | 5820.8 | −18.1 % | −61.8 ms | 1.67 | 22,360 | 584 |
| skew64 | 6692.9 | 5047.0 | −24.6 % | −79.0 ms | 1.08 | 13,960 | 365 |
| skew16 | 6636.0 | 4949.8 | −25.4 % | −82.0 ms | 1.02 | 13,060 | 341 |
| skew128 | 6720.9 | 5128.5 | −23.7 % | −75.8 ms | 1.18 | 15,220 | 397 |
| zipf (long tail) | 6634.6 | 5167.3 | −22.1 % | −70.4 ms | 1.03 | 13,280 | 347 |
| hot10 | — | — | — | — | 1.00 | 12,800 | 334 |

All bitwise identical. `nblocks = Σ ceil(c_e/8)` is *maximised* by uniform (5343; A/B 5355–5371) and
reduced by skew (5120–5176). Expert-runs per 8-block chunk cannot exceed ~2.1 on average: at most
512 blocks can be one-block (≤8-token) experts = 64 chunks × 8 runs; the other ≥ 580 chunks are
multi-block experts. Uniform is the worst realistic case (1.67 runs/chunk, 584 MB/layer) and the
loop is **−18 %** there; skew only helps. The sign flip would need a ~8× tile-reload factor, which
is structurally impossible with E=512 and 40,960 routes. Baseline load volume 3.71 GB/layer; loop
reads 334–584 MB/layer (1.6–2.2× unique 267 MB).

**Verified (call identity):** the engine call is `ggml_moe_a8(x, w13, sid, eid, tpp, 8, 192, 10, 4096,
block_size=0)` → `ggml_moe_q8_0_q8_1_cuda(ncols_x=2560, nrows_x=192, ncols_y=4096, nrows_y=2560,
nrows_dst=192, top_k=10, tokens_post_padded=44544)`; aligned block 8 (44544 = 40960 + 512×7),
`block_num_y = 5568`, `tpp[0]` → `nblocks ≈ 5343`; `sorted_token_ids`/`expert_ids` from the same
`_moe_C.moe_align_block_size` (ascending expert, -1 padding; same guards). The `nrows_x == 192` gate
matches no other prefill op (w2 `nrows_x = 2560`; the shared expert is dense fp16 in the rocblas
family, not `ggml_moe_a8`) → the loop ran exactly 48 times per prefill, 0 at M=512/c1/c8. `quant_x`:
the A/B passes pre-quantized q, the engine lets `ggml_moe_a8` quantize before the same kernel (~20 µs
launch, not the kernel).

**Arithmetic:** prefill honest ≈ 1812 ms = w1 341 (48×7.1) + w2 175 + other 1296. At the isolated
5.82 ms/layer the prefill would be ~1750 ms; measured 1841 → **+91 ms unaccounted (~+1.9 ms/layer
net)**. Either (a) the w1 kernel in-forward is ~7.6–11.3 ms/layer (loses its isolated advantage, up to
+60 % if the rest is unchanged), or (b) the loop is 5.82 and the rest of the prefill is ~7 % slower.
The data cannot yet separate (a) from (b).

**Hypothesis (not verified; decisive test needs a w1-ON boot with a trace — round 8):** the loop's
latency-hiding does not survive the forward context. The loop is load-latency exposed by
construction: per K-chunk per expert-run, load 26.1 KB tile → `__syncthreads` → compute 24 rows × 4
dp4a groups → `__syncthreads`, 20 K-chunks per token block, **no prefetch of the next K-chunk**; a
single-expert chunk reloads the tile once per K-chunk. The two-phase baseline hides the load:
register-prefetch of K-chunk n+1 while computing n, over 10,710 small blocks (2 row-tiles × 5,355)
that overlap each other's loads. In the isolated A/B one GPU runs the kernel back-to-back with an
idle memory system; in the forward the w1 phase sits inside a layer that also carries the previous
layer's TP8 MoE all-reduce (trace: 560 ms raw / ~222 ms honest over 96 calls, 21 MB payload) and the
next kernels. Second, weaker candidate: clock/power response to a more compute-dense phase (the loop
is ALU-bound, the baseline byte-bound) — but c1 is flat and the effect is confined to M ≥ 2048, so it
would have to be a prefill-only power phase; not favoured. A third, unexcluded possibility: the
production-TU compilation of the kernel differs from the scratch `.so` (register allocation /
inlining in the large `gguf_kernel.hip.o`); the scratch w2 probe matched production w2 to 0.05 % in
round 6, and the `vec_dot`/impl source is identical in both, so this is considered unlikely but is
cheap to check in a trace (kernel VGPR/spill).

**Round-8 plan (w1 default-OFF; no new csrc this round):**
1. **Localise**: one w1-ON boot with a trace → `moe_q8_0_w1_loop` ms/layer in the 4096-token
   prefill. ≈5.8 → the +26 ms is outside w1 (chase interaction: AR overlap / power / next kernel);
   ≈7.6–9 → in-forward latency of the loop, fix in the kernel.
2. **If latency: K-chunk register prefetch** — stage the next (expert, K-chunk) tile in registers
   (24 ints + 3 floats ≈ 27 VGPR; watch the 128-VGPR budget at `__launch_bounds__(256, 2)`; if it
   spills use CH12/16 or 1 block/CU with LDS double buffer, 2×26.1 KB + scales ≈ 65 KB → too big for
   2 blocks/CU, so register staging or a single-expert fast path).
3. **Alternative**: keep the 192-row no-padding tile (the 0.75× dot work is the real win) but as a
   *two-phase* kernel: 128-row + 64-row tiles with the baseline's register-prefetch K-loop, batching
   token blocks only when `blocks/expert ≥ CHUNK` so weight tiles are reused without reloads. Keeps
   the proven latency hiding and drops the row padding.
4. **Do not** re-tune the gate by routing shape: routing is excluded; an adaptive gate would not have
   caught this.

**Pointers.** Artifacts `scratch/k7_moe/` (`w1_loop.cu`, `inengine_w1_ab.py`, `inengine_w1_b3ab.py`,
`routing_stats.py`, `b3_ab.jsonl`, `ab_final.jsonl`, `result.md`, `tp8k7_measure.sh`,
`k7_decision.py`), probe copies `results/kernel/moe/k7-w1-20261215/`; rows `notes/51` §5; L1→e2e
transfer `notes/51` §2; retro rules `notes/40`; w2 loop `notes/33` §19 / `notes/50` §2–§4.

---

## 20.2 Round-8: the w1 in-forward trace + the 128+64 two-phase fix (adopted if the e2e pair passes)

**Trace pair (b3 `bf98202199a5`; 8 ranks; one traced 4096-token prefill each).** Control
`tp8k8trc` = 22-var `tp8k7hc` env only; treatment `tp8k8trw` = 23-var = +`VLLM_GFX906_MOE_W1_LOOP=8`.
Boots with `--profiler-config {"profiler":"torch","torch_profiler_dir":"/tmp/k8_trc|k8_trw",
"torch_profiler_activities":["CUDA"],"torch_profiler_with_stack":false}`; warm-up 4096 prefill;
`/start_profile` → one 4096-token code-prompt `max_tokens=1` → `/stop_profile`; traces
`logs/k8_trace/{control,treatment}/`; analysis `scratch/k8_w1_trace/analyze_trace.py` →
`trace_analysis.md`. Control's trace window holds 2× 4096 prefills (a stray duplicate request ran in
the same window: 6.87 and 6.82 ms/layer; split by 48-call groups); treatment has 1 clean prefill
(48 `moe_q8_0_w1_loop<half,8>`). Per-rank w1: control 649.0–657.1 ms / 2 prefills, treatment
355.2–368.9 ms / 1 prefill.

| | control (two-phase) | treatment (loop) | Δ |
|---|---:|---:|---:|
| w1 kernel per prefill | 328.6 ms → **6.85 ms/layer** (6.87, 6.82) | 367.3 ms → **7.65 ms/layer** | **+38.8 ms/pfill = +0.80 ms/layer; the loop is +12 % SLOWER in-forward** |
| vs isolated op-level | 7.11 → 6.85 (−4 %, no in-forward penalty) | 5.82 → **7.65 (+31 %)** | the loop loses its isolated advantage in-forward |
| rest of prefill (ms/pfill, ctrl→treat) | w2 115.6→116.6; moe_rest 103.1→101.7; QSA 136.1→135.7; HC 66.7→63.0; dense_other 265.9→263.7; GDN 52.8→52.7; AR/nccl 665.8→605.0 (profiler-skew trace duration) | | **flat** (±1–4 ms noise) |
| per-layer w1 | 6.84–6.96 | 7.58–7.80 | +0.78 on all 48 layers (not tail/skew) |
| streams/overlap | pid0/tid1 single stream; **nccl∩w1 overlap = 0 ms** | same | no AR contention |

**Verdict: the round-7 arithmetic's +91 ms/4096 unaccounted = the w1 kernel itself** (+38.8 ms/pfill
traced vs +25.06 ms TTFT@4096 / +29.05 ms S2 unprofiled — same sign/magnitude; the trace adds
profiler/AR-jitter sensitivity); the rest of the prefill is flat and there is no kernel-count or
overlap change. What the trace rules out: AR/NCCL overlap or SM contention (all 99 AR kernels are on
the same stream, zero overlap with w1); tail/skew (w1 uniform to ±1.5 % on every layer);
routing-shape invariants (bounded ≤ ~2.1 expert-runs/8-block chunk; 5 synthetic routings all
−18…−25 % isolated); call/shape differences (identical `ggml_moe_a8` args, alignment, tpp,
block_num_y). Consistent with: the loop's per-expert-run un-pipelined 26.1 KB tile loads
(load→sync→dot→sync, 20 K-chunks, no prefetch) losing to the two-phase register prefetch of the next
K-chunk, **and/or** a production-TU codegen difference of the 48-accumulator loop kernel vs the
scratch `.so` (the fix's production win −25 % vs scratch −29 % hints the production compile is
slightly less favourable; a 30-s `W1_LOOP=8` op-level run on b4 would separate the two — not run,
no free-GPU window; round-9 note).

**Fix: 128+64 two-phase split (`VLLM_GFX906_MOE_W1_LOOP>=100`, e.g. `=192`; default OFF).**
- rows 0..127: the existing production `moe_q8_0_twophase<scalar_t, false>` launched with grid
  `(1, block_num_y)` (`row_x_0=0`, `need_check=false`, rows 0..127; `nrows_x=192` only bounds the
  output write);
- rows 128..191: new `moe_q8_0_w1_tp64<scalar_t>` — same two-phase register-prefetch K-loop,
  64-row tile (8 rows/thread, 1 scale/thread, prefetch 8 ints + 1 float, `sum[2][1]`, LDS 10.5 KB →
  2 blocks/CU);
- total 128+64 = 192 rows → 0.75× dot work, 0.75× weight bytes (1.94+0.97 = 2.91 GB vs 3.71 GB);
  same accumulation order → **bitwise identical**. Gate unchanged (`ncols_y >= 2048`, w1 `ncols_y
  == M`): **M=8/512/1024 keep the plain two-phase path byte-for-byte**; w2 untouched; old loop
  (`1..99`) kept for A/B only.
- **Rejected candidate**: single 192-row two-phase tile (`moe_q8_0_w1_tp192`, 24-int prefetch + 6 acc
  + 24 rows/thread) — bitwise correct but **31.1 ms/layer (+349 %)** at M=4096 (spill/local-memory
  in the scratch build; 31.1 uniform, 29.2 skew64, 16.6 at M=2048; M=512 fallback fine).
- **M=512 note**: the split's scratch arm at M=512 is +7.0 % (1218→1304 µs/layer) — it is **gated
  out** at M<2048 in production (the arm was forced by the scratch launcher's explicit chunk=192);
  pp512/TTFT@512/c1/c8 stay on the old path byte-for-byte. M=1024 is also excluded (conservative;
  would need its own A/B).

**Scratch b3 A/B** (`w1_fix2.so`, free dev 6, median of 8, all bitwise): M=4096 uniform 6883.8 →
4894.3 µs/layer (−28.9 %, −95.5 ms/48L); skew64 6662.4 → 4765.4 (−28.5 %, −91.0); M=2048 3633.5 →
2601.6 (−28.4 %, −49.5); M=512 1218.5 → 1303.6 (+7.0 %, gated).

**Commit + b4.** `76172037d4` (`perf(moe): w1 128+64 two-phase split (no row padding) — round-8 fix
for the in-forward w1 regression`), parent `31fc68e03c`; `csrc/quantization/gguf/moe.cuh` only
(+173/−5); committed before rebuild. b4 (`logs/k8_build.log`, `BUILD_EXIT=0`; version
`0.1.dev12691+g76172037d.rocm714`; build anchor `76172037d`; HEAD `8dad02f63c` docs-only; tree clean;
`csrc newer than .so`=0): `_C.abi3.so` **`ca83e707ed7632ee…`** 131,757,272 B 11:46:31 (b3
`bf982021`); `_rocm_C.abi3.so` `3d4374b5842ae269…` 40,859,256 B 11:44:22; `_C_stable_libtorch`
`bdb6f3c403df9595…`; `_moe_C_stable_libtorch` `d890909aafda38b2…`; backups `scratch/_C.abi3.so.
{ca83e707,bf982021,45e121a9}.bak`. b4 = b3 + w1 fix csrc only (ar-fuse's `31fc68e03c` is
Python-only, in tree, no csrc).
**b4 op A/B** (`inengine_w1_b4ab.py`, free dev 7, median of 8, all sha_eq=True): M=4096 uniform
6883.3 → 5155.1 (**−25.1 %, −83.0 ms/48L**); skew64 6636.0 → 4991.8 (−24.8 %, −78.9); M=2048
3622.2 → 2741.8 (−24.3 %, −42.3); M=8 177.8→177.9, M=512 1197.5→1196.1, M=1024 1971.0→1972.1
(gated off, old path). Expected in-forward: control trace w1 6.85 × op ratio 0.749 ≈ 5.13 ms/layer
→ ΔS2 ≈ −80…−90 ms, prefill ~2360–2390 t/s, P1 ~60.5 s.

**e2e pair (b4, same binary; control `tp8k8w1fo` 22-var vs treatment `tp8k8w1f` 23-var = 22-var +
`VLLM_GFX906_MOE_W1_LOOP=192`)** — fill from the rows:

| row | env | c1 | c8 | agg | prefill@4096 (TTFT@4096) | TTFT@512 | S2 | P1 | gate | load | env_sha |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `tp8k8w1fo` control | 22-var `tp8k7hc` env only | 17.950 | 49.690 | 160.988 | 2261.0 (1811.6) | 434.26 | 1811.8 (1812.2, 1811.4) | 63,207.8 (63,169.5, 63,246.1) | GREEN 11:58:29 | 167.1 s | 836f9f04 |
| `tp8k8w1f` **treatment** | 23-var = 22-var + `VLLM_GFX906_MOE_W1_LOOP=192` | 17.980 | 50.041 | 159.9 | **2376.0 (1723.9)** | 433.4 | **1728.5 (1730.4, 1726.6)** | **60,489.5 (60,454.2, 60,524.8)** | GREEN 12:06:36 | 156.8 s | 5d997c40 |
| Δ (treat − ctrl) | only `MOE_W1_LOOP=192` | +0.03 | +0.35 | −1.1 | **+115.0 t/s / −87.7 ms** | −0.9 | **−83.3 ms (−4.60 %)** | **−2,718.3 ms (−4.30 %)** | both GREEN | — | — |

Both rows same b4 `.so ca83e707ed76` (anchor `76172037d4`); `dirty=0 bin_stale=1 csrc_dirty_since_build=1` = tree ahead
with unbuilt csrc (C `064d73d5fa` GDN DEC_V2, A+B `38336d9511` grouped multivec, QSA-HIP `3771e5c6ab` — all
default-OFF, not in b4); control boot sha `8dad02f63c`, treatment boot sha `3771e5c6ab`; both arms same binary. Warm-up
4096: control 1834.0 ms → treatment 1753.2 ms (−80.8 ms, independent confirmation). Control validity: ≡ `tp8k7hc`
within ±0.4 % on c1/c8/prefill/S2/P1. A first control attach (c1 18.52 / t512 456.1) was polluted by concurrent
lane CPU work (heavy compiles) and discarded (`logs/tp8k8w1fo_polluted/`); the clean re-run on the same boot is the
row (the "one full-8 boot owns the board" rule now applies to heavy host-CPU work too, not only GPU kernels).
Gate both rows: prompt_ppl 1.2318803027669676; batch-1 [1.119467, 1.119467]; batch-8 healthy; D ≥ 4; E/G pass.

**Verdict: w1 fix ADOPTED (pending the c8-guard note).** Legs: **ΔS2 −83.3 ms ≤ −35 PASS**; **ΔTTFT@4096
−87.7 ms / prefill +115.0 t/s ≥ +60 t/s PASS**; ΔP1 −2,718.3 ms. Guards: |Δc1| 0.03 ms PASS; TTFT@512 −0.9 ms
(w1 gated off) PASS; prefill not worse PASS; gates GREEN PASS. **Δc8 = +0.35 ms (+0.70 %) is marginally above
the +0.3 guard but is attach-cell noise, not w1**: the w1 branch is provably not executed at c8 (gate `ncols_y >=
2048`, M=8; M=8/512/1024 byte-for-byte old path — b4 op A/B M=8 177.8→177.9 µs sha equal, M=512 1197.5→1196.1,
M=1024 1971.0→1972.1); both arms same `.so`; the only env delta is `MOE_W1_LOOP=192`; attach-cell c8 history
51.662 / 50.247 / 49.889 / 49.690 / 50.041 (the HC-arm alone varied 49.889↔50.247 = +0.36 on identical c8 code);
treatment 50.041 = +0.30 % vs canonical `tp8k7hc` 49.889, control 49.690 = −0.40 %; both inside the re-pinned band
49.2–50.9; S2 tpot 18.41/18.44→18.37/18.41 flat/faster. **Canonical becomes the 23-var treatment row
`tp8k8w1f`** (`tp8k7hc` env + `VLLM_GFX906_MOE_W1_LOOP=192`, b4 `.so ca83e707ed76`, env_sha 5d997c40).
`tp8k8w1fo` = same-binary control; the polluted first attach is kept as DISCARD; the round-7 `tp8k7hc` row
remains the b3 baseline (`17.892 / 49.889 / 2260.3 / 1811.9 / 63,184.95`). `MOE_W1_LOOP=8` (round-7 loop) stays
available for A/B only and is NOT in the canonical env. **Round-9 candidates**: (a) 30-s `W1_LOOP=8` op-level
run on b4 to separate production-TU codegen vs forward context for the loop's −12 % in-forward (not run); (b) the
M=1024 point of the 128+64 split (gate is M≥2048; M=2048 is −28.4 % isolated; M=1024 untested); (c) b5 build
including C/A+B/QSA-HIP csrc; the w1 fix is csrc-independent of those. Artifacts: `scratch/k8_w1_trace/`
(`trace_analysis.md`, `trace_summary.md`), `scratch/k8_w1_fix/` (`w1_fix.cu`, `w1_fix2.cu`, `ab_fix2.jsonl`,
`b4_ab.jsonl`, `README.md`, `k8_compare.py`), `logs/k8_trace/{control,treatment}/`, `logs/tp8k8w1fo/`,
`logs/tp8k8w1f/`, `logs/ab/server-tp8k8w1{f o,f}-8100.log*`; result copies
`results/kernel/moe/k8-w1-fix-20261215/`.

### 20.3 Round-8b: b5 rebuild (w1 + C + A+B + QSA-HIP wiring + HC_FAST); decode flags measured then WITHHELD after a GDN memory fault (root cause OPEN — see §20.4); interim canonical 23-var `tp8k8df`; QSA-HIP blocked by 32-bit token bases → b6; HC pair `tp8k8fast`/`tp8k8fast2` → canonical 24-var `tp8k8fast2`

**b5 build** (r1 failed on the QSA TU — missing helpers — fixed by prefill-attn in `cc5d4abd27`;
r2 `logs/k8_build_b5_r2.log`, BUILD_EXIT=0 at 12:35:21; anchor `cc5d4abd27` = b4 + C `064d73d5fa` +
A+B `38336d9511` + QSA-HIP wiring `3771e5c6ab`/`9af60d70f2`/`cc5d4abd27` + hc-opt `HC_FAST`
`ad93e09ac2` inert + docs): `_C.abi3.so` **`b87f2ebbde25b258…`** 131,919,296 B 12:35:18 (backup
`scratch/_C.abi3.so.b87f2ebb.bak`); `_rocm_C 08a1f5cf…` 41,550,768 B 12:33:08; `_C_stable c2db22e5…`;
`_moe_C b3c5c9d7…`; version `vllm-0.1.dev12702+gcc5d4abd2.rocm714`; tree clean at build; `csrc newer
than .so` = 0. In-engine op A/B (kernel-fusion): C GDN recurrence T=8 89.74→11.57 µs/layer
(−2.814 ms/step; T=2 −2.30, T=4 −2.31; T=1 flat; state relL2 2.07e-8, out 4.25e-7); A GDN in-proj
4→1 rows=8 57.77→37.03 µs/layer (−0.745 ms GEMV; −0.987 full chain; bitwise 4/4); B QSA qkv 3-shard
66.70→36.67 µs/call (−0.360 ms/step; bitwise vs multivec); QSA-HIP 10.061→5.812 ms/layer at 4096
rows (1.731×; maxabs 4.657e-5).

**b5 pair (same `.so b87f2ebb`)**: control `tp8k8df` = 23-var canonical env (`tp8k8w1f` env: 22-var
`tp8k7hc` + `MOE_W1_LOOP=192`); treatment `tp8k8dall` = 27-var = 23-var + `GDN_DEC_V2_T8=1;
GDN_GROUPED_MV=1;QSA_QKV_MV=1;QSA_PREFILL_HIP=1` (env_sha 69882524; KV 536,707; tree `8f93355758`;
attach `dirty=1` = docs edit in flight, docs-only, `csrc_dirty_since_build=0`).

| row | env | c1 | c8 | agg | prefill@4096 (TTFT@4096) | TTFT@512 | S2 | P1 | gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tp8k8df` control | b5 + 23-var | 17.903 | 50.609 | 158.1 | 2373.18 (1726.1) | 432.07 | 1729.3 (1728.5, 1730.1) | 60,444.05 (60,409.7, 60,478.4) | GREEN (E red→retry) |
| `tp8k8dall` treatment | b5 + 27-var | 17.907 | **45.719** | 174.982 | 2375.76 (1724.08) | 430.83 | 1726.2 (1728.2, 1724.2) | 60,490.55 (60,461.5, 60,519.6) | GREEN |
| Δ | 4 flags | +0.004 | **−4.890 (−9.66 %)** | +10.69 % | +0.11 % (−1.87 ms) | −1.2 | −3.1 ms | +46.5 ms | — |

- **Decode leg PASS**: c8 50.609 → 45.719 = **−4.89 ms (−9.66 %)**; agg +10.69 %; c1 +0.004; t512
  −0.29 %; vs `tp8k7hc` 49.889 = −4.17 ms / −8.4 %; gate GREEN 12:52:36 (E coherent first try;
  D [4×14, 66, 66] late-tie warning; batch8 healthy).
- **Prefill leg flat** (ΔTTFT@4096 −1.87 ms; ΔS2 −3.1 ms; P1 +46.5 ms): **QSA-HIP was inactive** —
  the treatment boot's JIT list still contained `_qsa_ft_prefill_kernel`. Root causes: the worker
  never imports `vllm._rocm_C` (`hasattr(torch.ops, "_rocm_C")` false negative) AND the gate rejected
  the engine's canonicalized singleton KV stride / views; fixes `64729cd7fa` (gate + arg
  normalization), `f46c5e5c94` (lazy `import vllm._rocm_C` + gate diagnostic), `a93f11fa4c` (gate
  decision logging) — Python-only, no rebuild. `tp8k8hc6` (27-var + fixes, tree `f46c5e5c94`/
  `a93f11fa4c`) then **fired**: `QSA prefill: HIP kernel active (… rows=4096 k_strides=(2924544, 512,
  256, 1) …)`, JIT list shrank to `_compress_qsa_groups_kernel _expand_qsa_indices_kernel
  _qsa_select_ordered_groups` — **but the op's 32-bit token-base `TORCH_CHECK` crashed the warm-up on
  the engine's pooled KV (1199×448; `max_base ≈ 3.5e9` elements → ~7 GB > 4 GB window):
  `RuntimeError: qsa_prefill_hip: KV cache too large for the 32-bit token bases`** → all 8 ranks,
  engine shutdown; **failed boot, no row** (waiter's attempted measure got warm-up-pending → gate
  500s; `logs/tp8k8hc6/` + `logs/ab/server-tp8k8hc6-8100.log`). L1 op A/B used a 585×448 synthetic
  cache (`max_base ≈ 1.71e9` → passes) so the limit was never exercised → int64 token-base fix
  `130a16aefd`; **QSA-HIP deferred to round 9 / b6** (int64 + engine-geometry op A/B + pair
  `tp8k8qhipfo`/`tp8k8qhipf`; `QSA_PREFILL_HIP` not in canonical).
- **Fault — 26-var WITHHELD**: `tp8k8cmvf` (26-var = 23-var + `GDN_DEC_V2_T8=1;GDN_GROUPED_MV=1;
  QSA_QKV_MV=1`, no QSA-HIP; tree `fcadb71263`; boot 13:06:34→13:10:43, load 162.35 s, KV 536,707;
  warm-up 4096 = 2619 ms — anomalous, +870 ms; JIT of 4 prefill kernels at 05:10:56–57) then gate
  13:10:58: A `prompt_ppl 1.2318803027669676` ✓, B batch1 `[1.1195, 1.1195]` ✓, G token dump ✓,
  **C batch8 PPL only 2/16 `[1.173, 1.151]`, D `[4, 4]`, E 8/8 "too short (0 chars)"** → 05:11:28
  **`Memory access fault by GPU node-1 … Reason: Page not present or supervisor privilege` →
  `GPU coredump … failed` → `VllmWorker-3 died unexpectedly (exit code: None)` → `EngineDeadError`**
  with 6 requests running. **Faulting kernel: `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<
  c10::Half, float, int>`, grid `[1536, 6, 1]`, workgroup `[256,1,1]`, GPU idx 1/3/5** — C's new
  T=2..8 reuse (`064d73d5fa`, `t8_grid(kv_heads, tokens)`; plain decode `tokens` = active requests
  8→7→6 as 2 streams finished → **T=6 launch**), not A/B. `tp8k8dall` (same flags) had one healthy gate
  + clean S2/P1 → data/order-dependent fault; **one healthy boot is not safety** → **C/A/B withheld;
  canonical b5 = 23-var `tp8k8df`** (≡ `tp8k8w1f` b4: c1 −0.44 %, prefill −0.13 %, t512 −0.30 %,
  S2 +0.05 %, P1 −0.08 %; c8 +0.57 ms/+1.14 % = attach-cell boot spread 49.69–50.61; first attach
  E-red [5] ' '×12 + 6-gram ×28 → same-boot retry GREEN). **Root cause — OPEN (kernel-fusion audit `notes/46 §12`, amended `c969232dcd`; persistent-graph-pool
  reuse REFUTED by the safe probe `probe_graph_pool.py`: later captures in a shared pool do NOT clobber
  capture-allocated tensors, and captured fills restore on replay)**. Candidates: **(1) profiling
  throwaway pool** — `profile_cudagraph_memory` swaps `_global_graph_pool`/`manager.pool` to a throwaway
  pool and captures the 2 largest FULL graphs (T=8, T=7) there, then discards them and frees the pool
  before real KV alloc/capture → a per-T `t8_cu_seqlens`/`t8_num_accepted` table lazily created during
  that profiling capture would be freed/dangling in the real graphs (T=8 healthy so tables[8] probably
  eager; T=7 untested); or **(2) a T<8-specific engine input anomaly** (state_indices/na/cu/strides/out
  at the partial batch) not modelled by L1. Facts that stay: fault kernel `fused_sigmoid_gating_delta_
  rule_gfx906_mtp_v2_kernel<half,float,int>`, HSA `grid=[1536, 6, 1]` = `grid.x*block.x=6*256` ×
  `grid.y=6` = `t8_grid(kv_heads=6, tokens=6)` (T=6 launch; plain decode `tokens` = active requests
  8→7→6), GPU idx 1/3/5, 6 running; **A/B bounds audited — not implicated** (fault line names mtp_v2).
  **Fix (kernel untouched; capture guard)**: all-9 tables created eagerly at the first **non-capturing**
  decode call; if the first T8 call is inside a capture → T8 skipped for that call and tables are made on
  the next non-capturing call (real-capture warmup); T8 gate requires `tables_ready` (never graph-pool/
  throwaway tables; if no eager call ever → generic); narrow gate `GDN_DEC_V2_T8=1` → tokens==8 only
  (`=2` → 2..8 experimental); `GDN_DEC_V2_T8_DEBUG=1` per-T budgeted dump (`cap=`, state_slots/ptrs,
  cu/na/si, strides; D2H failure → `DEBUG_D2H_FAILED` & skip launch = safe diagnostic); L1 repro
  `scratch/k8_glue/{repro_c_t8.py,repro_c_t8b.py,probe_graph_pool.py}`; **b7 = b6 + fix**; **decisive =
  b7 debug boot `=2;DEBUG=1` + staggered 8→7→6→5**; round-9 re-adoption: capture + staggered-batch
  stress + single-flag bisect; C's e2e gain under `=1` (T=8 only) is smaller than the T=2..8 op numbers
  (C −2.81 ms/step was T=8; A −0.75 and B −0.36 are bitwise and stand on their own).
- **HC pair (`HC_MIX_FAST=1`; 24-var = 23-var + flag; clean 23-var base — HC_FAST not in the crashed
  boot)**:
| row | env | c1 | c8 | agg | prefill@4096 (TTFT@4096) | TTFT@512 | S2 | P1 | gate | env_sha |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `tp8k8fast` (1st boot) | b5 + 24-var | 17.896 | 45.484 | 175.886 | 2372.29 (1726.60) | 432.9 | 1727.6 (1729.7, 1725.5) | 63,682.05 (**rep0 66,858.7 outlier**, rep1 60,505.4) | GREEN (E red #2 → same-boot retry) | 5d544910 |
| `tp8k8fast2` **clean re-boot / b5 canonical** | b5 + 24-var (same) | 17.924 | **44.717** | **178.903** | 2372.24 (1726.64) | 431.78 | 1728.4 (1727.7, 1729.1) | **60,473.75 (60,449.1, 60,498.4)** | GREEN first try (E coherent) | 5d544910 |
| Δ `tp8k8fast2` vs `tp8k8df` (control, 23-var) | +`HC_MIX_FAST=1` | +0.021 | **−5.892 (−11.64 %)** | +13.18 % | −0.04 % (+0.68 ms) | −0.07 % | −0.05 % (−0.9 ms) | +0.05 % (+29.7 ms) | both GREEN | — |

`tp8k8fast` (first boot): c1 17.900, c8 45.484, agg 175.9, prefill 2372.0, t512 432.9, S2 1727.6, **P1 rep0
66,858.7 ms outlier (+6.45 s vs control rep0 60,409.7), rep1 60,505.4 (+0.10 %)**; E-red #2 (`[1] char run '
' x12` only, no n-gram repetition) → same-boot retry GREEN. Deltas vs `tp8k8df`: c1 −0.007 (17.900 = 17.900
exactly), c8 −5.13 ms (−10.14 %), prefill −0.04 %, t512 +0.19 %, S2 −0.10 %; P1 median +5.36 % (outlier).
`tp8k8fast2` (clean re-boot, same 24-var env, tree at boot `27442c24ce`; witness FULL sorted 24 vars incl
`HC_MIX_FAST=1` + `MOE_W1_LOOP=192`, local sha256[:8] `dcf025b8`): **P1 clean (60,449.1 / 60,498.4 →
60,473.75 = +0.05 % vs control)** → HC row valid; **c1 +0.021 (+0.12 %), c8 −5.892 ms (−11.64 %), agg
+13.18 %, prefill −0.04 %, TTFT@4096 +0.68 ms, t512 −0.07 %, S2 −0.05 %, P1 +0.05 %** → **HC decode leg
PASS (≤ −2.5), all flat guards PASS, gates GREEN; E coherent on first gate (no E red this boot)**.
Same-env c8 boot spread: 45.484 vs 44.720 = 0.77 ms; control side 49.69–50.61 → HC Δc8 = −5.1…−5.9 ms
across boots. `tp8k8fast2` attach `dirty=1` = my notes/38 §13.15/§13.16 docs edit in flight (docs-only;
committed `0f218126eb` 11 s after the attach); `csrc_dirty_since_build=1` = QSA int64 `130a16aefd`
tree-ahead, not in b5, flag off.
- **Verdict**: **HC_MIX_FAST ADOPTED** (clean re-boot `tp8k8fast2`: P1 clean, c8 −5.89 ms/−11.64 %, all other cells
flat, gate GREEN first try) → **b5 canonical = 24-var `tp8k8fast2`** = 22-var `tp8k7hc` env (already
includes `HC_MIX_OUT=1`) + `MOE_W1_LOOP=192` + `HC_MIX_FAST=1` (env_sha `5d544910`; b5 `.so b87f2ebb`; tree at
boot `27442c24ce`; `dirty=1` docs-only; `csrc_dirty=1` tree-ahead QSA int64, offline); `tp8k8fast` =
corroborating run (HC decode −5.13 ms; P1 rep0 transient outlier). **b4 adoption row `tp8k8w1f`
(23-var, b4 `ca83e707`) remains the b4 canonical; b5 = rebuild + HC**. **C/A/B/QSA_QKV_MV withheld**
(fault audit round 9); **QSA_PREFILL_HIP → b6 pair** (int64 `130a16aefd` + engine-geometry op A/B +
`tp8k8qhipfo`/`tp8k8qhipf`; adopted in §20.4).
- **E-coherence**: **2 of the 6 clean b5/b6 boots** (`tp8k8df`, `tp8k8fast`) had a first-attach E-red (both
  `char run ' ' x12`; df also 6-gram ×28) vs **0 in 6 b4/b3 boots** (w1fo, w1f, k7hc, k7fo, k7f, k6f);
  `tp8k8fast2`, `tp8k8dall`, `tp8k8qhipfo`, `tp8k8qhipf` were clean first attempts; anchors bitwise
  identical, C/D/PPL healthy; b5/b6 default paths = b4 source + flag-gated kernels → most likely chance
  / over-sensitive E (fast's 12-space run has no n-gram repetition — could be indentation);
  **round-9 check: N=20 fixed-prompt batch-8 coherence stress on b4 vs b5/b6** (compare distributions,
  tokens vary run-to-run via arrival jitter) + recalibrate E (require n-gram/word-run repetition or a
  longer run; or E as warning + retry loop); rule `notes/38 §13.12` stands.
- **数值约定**: 表内单元为 compare/row 圆整值；delta 全部用 exact row 计算（exact rows: w1fo 17.947 /
  49.693 / 2260.75 / 1811.788; w1f 17.980 / 50.041 / 2375.754 / 1724.084; df 17.903 / 50.609 / 2373.181 /
  1725.953; dall 17.907 / 45.719 / 2375.756 / 1724.083; fast 17.896 / 45.484 / 2372.29 / 1726.602; fast2
  17.924 / 44.717 / 2372.242 / 1726.636; qhipfo 17.922 / 45.009 / 2376.481 / 1723.557; qhipf 17.947 /
  44.911 / 2436.795 / 1680.90). TTFT@4096 = 4096 / prefill_tok_s × 1000.
- **Lessons**: `notes/38 §13.13` (`hasattr` false negative on lazily-imported extensions), §13.14
  (limit/overflow checks + op A/B at engine-max geometry; QSA 32-bit), §13.15 (GDN T=6 fault: root cause OPEN — persistent-pool reuse refuted; candidates
  profiling throwaway pool / T<8 input anomaly; A/B not implicated; fix = eager-outside-capture tables
  + capture guard + narrow T=8 gate + debug; b7 decides; one memory fault = disqualifying; E 2/6 vs 0/6),
  §13.16 (full sorted `VLLM_*` + hash witness, never a partial grep; no tracked-file edits during
  measured boots). Witness-grep incident: `tp8k8fast`'s partial witness grep omitted `HC_MIX_FAST` →
  hc-opt false alarm; `scratch/k7_moe/tp8k7_measure.sh` now prints FULL sorted `VLLM_*` (N vars +
  sha256[:8]); env verified from `env_sha` + full env list. `tp8k8cmvf` attach `dirty=1` = prefill-attn's
  uncommitted `csrc/rocm/qsa_prefill_hip.cu` (not compiled, flag off); `tp8k8dall` `dirty=1` =
  docs edit in flight (docs-only).
- **Artifacts**: `logs/tp8k8df/`, `logs/tp8k8dall/`, `logs/tp8k8hc6/` (failed-boot measure attempt),
  `logs/tp8k8cmvf/` (gate RED, stopped), `logs/tp8k8fast/`, `logs/tp8k8fast2/`,
  `logs/ab/server-tp8k8{df,dall,hc6,cmvf,fast,fast2}-8100.log*`; `scratch/k8_w1_fix/`
  (`b5_build.txt`, `k8x_compare.py`, `notes33_s203.md`); `results/kernel/moe/k8-b5-20261215/`;
  `notes/49_prefill_attn.md` §10 (QSA-HIP), `notes/46` §11.5 (b5 op A/B + pair).

### 20.3 addendum — round-9 C fix plan (2026-12-15 14:0x)

- **C/A/B withheld; 26-var never adopted.** `tp8k8cmvf` dead boot (GDN mtp_v2 T=6 HSA fault; notes/46 §12, notes/38
  §13.15/§13.17); `tp8k8dall` decode-leg evidence (−4.89 ms c8 same-binary / −4.32 vs canonical 23-var) recorded with
  fault caveat, not adopted. Canonical = b5 24-var `tp8k8fast2` (`_C b87f2ebb`).
- **b7 = b6 + C fix** (`csrc/mamba/gfx906_decode_kernels.cu` only, kernel untouched): eager one-time creation of all
  per-T `cu_seqlens`/`num_accepted` tables at the first decode call before any capture (root cause = lazy per-T
  creation inside capture → graph-pool reuse → dangling cu at T=2..7; T=8 last-captured safe), narrow gate
  `GDN_DEC_V2_T8=1` → tokens==8 only, `=2` → 2..8 experimental, `VLLM_GFX906_GDN_DEC_V2_T8_DEBUG=1` dump; patch
  `scratch/k8_glue/apply_c_t8_fix.py`, repro models `scratch/k8_glue/repro_c_t8{,b}.py`. Validation: capture-only L1
  repro + debug boot with `=2;DEBUG=1` + staggered 8→7→6→5 streams + clean pair (control 24-var vs `=1`, c8 −2.5 ms
  pre-reg; c1/prefill flat; gate GREEN). A/B (`GDN_GROUPED_MV + QSA_QKV_MV`) independent, can stand alone / ride b7.
- **b6 = QSA int64 only** (`130a16aefd`; `_C ba42c70e`, `_rocm_C 32862d76`; 24-var) → round-9 QSA pair `tp8k8qhipfo`
  (control) vs `tp8k8qhipf` (`QSA_PREFILL_HIP=1`): prefill leg ΔTTFT@4096/ΔS2 ≤ −40 ms pre-reg.

---

## 20.4 Round-9 (b6): QSA-HIP int64 + engine-geometry verification; `tp8k8qhipfo`/`tp8k8qhipf` pair → canonical 25-var `tp8k8qhipf`; GDN fault root-cause correction (graph-capture lifetime) + b7

**b6 build** (`logs/k8_build_b6.log`; full rebuild 13:41→13:45:47, rc=0; anchor `c2d3f60a7e` = b5 + QSA
int64 `130a16aefd` + docs): `_C.abi3.so` **`ba42c70efdfccf0f…`** 131,919,304 B 13:45:44 (relinked; `_C`
csrc unchanged from b5 — w1/C/A+B code identical); `_rocm_C.abi3.so` **`32862d76340eb204…`** 41,578,432 B
13:43:36 (QSA int64; b5 was `08a1f5cf`); `_C_stable 2221aaf7…`; `_moe_C acbad330…`; version
`vllm-0.1.dev12714+gc2d3f60a7.rocm714`; tree clean; `csrc newer than .so` = 0; backups
`scratch/_C.abi3.so.ba42c70e.bak`, `scratch/_rocm_C.abi3.so.32862d76.bak` (b5 backups intact).
Built-binary QSA-HIP evidence (prefill-attn; `scratch/k8_glue/inengine_qsa_hip_b6.json`,
`scratch/k8_qsa_h2/logs/{engine_geom_b6.json,gate_proof_b6.log}`): in-engine H 5.890 vs T 10.069 ms/layer
= 1.709× (−4.179 ms/layer; H vs T 2.441e-4, vs ref 4.658e-5 both); **engine-geometry op** (1199×448,
stride 2,924,544, base 3.50e9 > int32): H 5.859 vs T 10.048 = 1.715×, H vs ref 7.044e-05 = Triton;
self-checks green.

| row | env | c1 | c8 | agg | prefill@4096 (TTFT@4096) | TTFT@512 | S2 | P1 | gate | binary / tree |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `tp8k8qhipfo` b6 control | 24-var canonical (`tp8k8fast2` env) | 17.922 | 45.009 | 177.742 | 2376.48 (1723.56) | 429.71 | 1727.25 (1728.4, 1726.1) | 60,510.1 (60,480.8, 60,539.4) | GREEN 13:52:01 first try (E coherent) | `_C ba42c70e` / `_rocm_C 32862d76`; tree `ec447350fe`; `dirty=0 bin_stale=0 csrc_dirty=0` |
| `tp8k8qhipf` **canonical** | 25-var = 24-var + `QSA_PREFILL_HIP=1` | 17.947 | 44.911 | 178.13 | 2436.80 (1680.90) | 430.47 | 1683.15 (1679.8, 1686.5) | 58,762.35 (58,717.8, 58,806.9) | GREEN 14:00:14 first try (E coherent) | `_C ba42c70e` / `_rocm_C 32862d76`; tree `92875c16ce`; `dirty=0 bin_stale=0 csrc_dirty=0`; env_sha `b5a6ec11`; 25-var witness (local hash `85c44752`); KV 537,151 |
| Δ (qhipf − qhipfo) | +`QSA_PREFILL_HIP=1` | +0.025 (+0.14 %) | −0.098 (−0.22 %) | +0.22 % | **+60.3 t/s (+2.54 %)** | +0.18 % | **−44.10 ms (−2.55 %)** | **−1,747.75 ms (−2.89 %)** | — | — |

- **b6 control ≡ `tp8k8fast2` (b5, same 24-var env)**: c1 −0.01 % (17.922 vs 17.924), c8 +0.65 % (45.009
  vs 44.717; c8 boot spread 0.72/0.76 ms, band 43.8–45.6), agg −0.65 %, prefill +0.18 %, t512 −0.48 %,
  S2 −0.07 %, P1 +0.06 % → **no b5→b6 build drift** (c8 spread noted); `tp8k8qhipfo` vs `tp8k8df`:
  c8 50.609→45.009 = −5.60 ms (−11.07 %), agg +12.40 %, prefill +0.13 %, S2 −0.12 %, P1 +0.11 % →
  HC leg confirmed on b6. Clean row (`dirty=0/bin_stale=0/csrc_dirty=0`); tree at boot `ec447350fe`
  (docs on `c2d3f60a7e`; `.so` b6).
- **QSA-HIP leg — PASS (both legs) vs `tp8k8qhipfo` (same b6 binary, 24-var)**: prefill 2376.48→2436.80
  (+2.54 %); **TTFT@4096 1723.56→1680.90 = −42.66 ms** (≤ −40 PASS, margin 2.7 ms); **S2 1727.25→1683.15
  = −44.10 ms** (≤ −40 PASS); c1 17.922→17.947 = +0.025 ms (+0.14 %, ≤ 0.3); c8 45.009→44.911 = −0.098 ms
  (−0.22 %, ≤ +0.2, flat); t512 429.71→430.47 (+0.18 %, ≤ ±1 %); gates GREEN both; **P1 60,510.1→58,762.35
  = −1,747.75 ms (−2.89 %)** = 32×4096-row chunks × 12 layers × ~−4.2 ms/layer ✓; firing:
  `hip_active_lines=8`, `fallback_lines=0`, `jit_qsa_ft_warn=0`, warm-up 4096 `status=ok` at 1707.15 ms
  (vs 1745.4; int64 engine-geometry test survived, no `KV cache too large`), P1 reps 58.72/58.81 s normal;
  A ppl 1.2318803027669676, B [1.1195, 1.1195] bitwise, C 1.102–1.225 healthy, D [4,4,4,4,22,22,24,24,
  27,27,27,27,27,27,66,66] (all ≥3; the two 66s are late-tie warnings). vs `tp8k8df` (b5 23-var): c8
  50.609→44.911 = **−5.698 ms (−11.26 %)**, agg 158.075→178.13 (+12.67 %), prefill 2373.18→2436.80
  (+2.68 %), TTFT@4096 1725.95→1680.90 = **−45.05 ms**, S2 1729.3→1683.15 = **−46.15 ms (−2.67 %)**, P1
  60,444.05→58,762.35 = **−1,681.7 ms (−2.78 %)**, c1 +0.044 (+0.25 %), t512 −0.37 % → **both legs PASS**.
- **Verdict**: **QSA-HIP ADOPTED (int64 `130a16aefd` + engine-geometry verified); canonical = b6 25-var
  `tp8k8qhipf`** = 22-var `tp8k7hc` env (already includes `HC_MIX_OUT=1`) + `MOE_W1_LOOP=192` +
  `HC_MIX_FAST=1` + `QSA_PREFILL_HIP=1` (env_sha `b5a6ec11`; `_C ba42c70e` / `_rocm_C 32862d76`; tree at
  boot `92875c16ce`; clean row `dirty=0 bin_stale=0 csrc_dirty=0`; 25-var witness, local hash
  `85c44752`; KV 537,151). **b5 canonical `tp8k8fast2` (24-var) remains the b5 row; b4 `tp8k8w1f`
  (23-var).** C/A/B/QSA_QKV_MV still withheld (b7 = b6 + lifetime fix; round-9 re-adoption).
- **GDN fault root cause — OPEN (persistent-pool reuse REFUTED)** (kernel-fusion audit `notes/46 §12`,
  amended `c969232dcd`): persistent-graph-pool reuse of capture-allocated tables is refuted by the safe
  probe (later captures do not clobber; captured fills restore on replay). Candidates: **(1) profiling
  throwaway pool** — `profile_cudagraph_memory` captures the 2 largest FULL graphs (T=8, T=7) in a
  throwaway pool that is freed before the real KV alloc/capture → a per-T table created during that
  profiling capture would be freed/dangling in the real graphs (T=8 healthy → tables[8] probably eager;
  T=7 untested); **(2) T<8-specific engine input anomaly** (state_indices/na/cu/strides/out at the
  partial batch) not modelled by L1. Facts: fault kernel `mtp_v2` `grid=[1536,6,1]` = `grid.x*block.x=
  6*256` × `grid.y=6` = `t8_grid(kv_heads=6, tokens=6)` (T=6 launch); A/B bounds audited — not
  implicated. Fix (kernel untouched; capture guard): all-9 tables created eagerly at the first
  **non-capturing** decode call; if the first T8 call is inside a capture → T8 skipped for that call and
  tables made on the next non-capturing call; T8 gate requires `tables_ready`; narrow gate
  `GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8); `GDN_DEC_V2_T8_DEBUG=1` per-T budgeted dump (D2H
  failure → `DEBUG_D2H_FAILED` & skip launch); **b7 = b6 + fix**; **decisive = b7 debug boot
  `=2;DEBUG=1` + staggered 8→7→6→5**; round-9 re-adoption: capture + staggered-batch stress +
  single-flag bisect; C's e2e gain under `=1` (T=8 only) is smaller than the T=2..8 op numbers (A
  −0.75, B −0.36 bitwise stand alone). "op harness must sweep every T" (`notes/38 §13.15`) stays as a
  lesser lesson; the primary new rule: **lazy static device tensors must not be created inside
  capture/profiling pools; eager op A/B cannot catch this — run capture+replay + staggered-batch stress
  and the b7 debug boot at engine level.**- **E-coherence**: `tp8k8qhipfo` + `tp8k8qhipf` both E coherent first try (b6); instances so far: 2 of 6
  clean b5/b6 boots (`tp8k8df`, `tp8k8fast`, both b5; 0 of 2 b6) vs 0 of 6 b4/b3 boots; all `' '×12` (df
  also 6-gram ×28); retry-once rule GREEN in both; round-9 N=20 b4-vs-b5/b6 stress + recalibration.
- **Artifacts**: `logs/tp8k8qhipfo/`, `logs/tp8k8qhipf/`, `logs/ab/server-tp8k8qhip{f o,f}-8100.log*`,
  `scratch/k8_w1_fix/{b6_build.txt,k8x_compare.py}`, `results/kernel/moe/k8-b6-20261215/`, `notes/46
  §12` (audit), `notes/49 §10` (QSA-HIP); `tp8k8mtp` → `logs/tp8k8mtp/` + notes (profile row only, no
  scoreboard row).
