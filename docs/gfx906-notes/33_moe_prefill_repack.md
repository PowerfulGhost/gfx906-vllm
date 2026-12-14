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
