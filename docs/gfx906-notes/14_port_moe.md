# 14 — Port-MOE: Q8_0 MoE decode GEMV ladder, router top-k by rank, thin-GEMV ladder

Owner: port-moe. Base: `ttdxq/gfx906-vllm` @ `gfx906/main` (`2d34adc8c`), tree
`/home/powerfulghost/dsh_inference_optimize/gfx906-vllm`, branch `gfx906-opt`, editable install.
Measurements: one MI50 (gfx906), 512 experts, hidden 2560, expert-inter 640, top-11, unless stated.
Harness: `kernels/gfx906_moe/bench/` (runs the **in-tree** kernels through `torch.ops._C`, so an
A/B is the same dispatch the model uses). Raw data: `results/kernel/moe/{l1-moe,l1-full,l1-final}/`.

---

## 0. Verdicts

| port | mechanism | measured | verdict |
|---|---|---|---|
| **A1** MoE GEMV geometry ladder | `moe_vec_q` LANES/ROWS ∈ {64,32,16}×{1,2,4,8}, chosen by (K, N) | down **+10.2 / +12.0 / +16.2 / +7.1%** at 1/2/4/16 tokens; up best at the old mapping (others −5…−57%) | **SHIP** (auto rule: 640-wide rows → 16×8) |
| **A1e2e** 48-layer MoE-only decode pass | one token, real routing, real Q8_0 weights | **+2.72 / +3.63 / +3.39%** synthetic, **+3.37 / +3.98%** real blk.0 weights; 522 → 545 GB/s | **SHIP**, clears the +3% L2 gate |
| **A2** dense GEMV row-tile plan | row_tile<1/2/4> for rows 128..2048 | **regression**: −8…−44% on every shape it newly covered | **REVERTED** to the historical rule + one narrow-K exception (`col <= 1024` → generic, +14% on shexp-down at M=1) |
| **B** router top-k by rank | one pass of 512 ordered-bit compares, softmax over the k winners only | **bitwise identical** (weights/ids/source-rows) on 8 cases; **−25.1 / −25.4 / −24.7%** at M=1/4/16; +12% at M=64 → gated to ≤16 tokens | **SHIP** |
| **C** thin-GEMV ladder | `BLOCK_K=min(1024,next_pow2(K))` + K loop, (N,K)→warps | HC down M≤4: **+19.6 / +39.2 / +37.5%**; M≥8: the blocked form is 55–111% *worse* (register spill) → wide rows keep the original kernel. **No decode-step effect** (see §3) | **SHIP** for 1..4 rows; negative result for the decode step |

Decode is MoE-weight-bandwidth-bound: one token streams **≈ 2.76 GB** of routed-expert Q8_0 bytes
(48 layers × 11 routes × 5.22 MB), ~60% of the ~4.6 GB/token total, so these three ports all target
the same 3.4 ms/token weight floor (803 GB/s copy ceiling, `notes/01_runtime.md`).

---

## 1. Port A — Q8_0 decode GEMV shape ladder

### 1.1 What the MoE decode path is (as built, not assumed)

`ggml_moe_decode_silu` (Q8_0, tokens ≤ 4) is five launches per layer:
`quantize_row_q8_1` → `ggml_moe_q8_vec(W1 = up‖gate, [tokens·11, 1280])` →
`silu_and_mul + quantize` → `ggml_moe_q8_vec(W2 = down, [tokens·11, 2560])` → `moe_weighted_sum`.
So llama.cpp's T1.3 (fused up/gate matvec) and T1.7 (fused down + weighted reduce) **already exist**
here; what was missing is the T1.6 idea applied to this kernel — a shape→mapping choice.

Before: `moe_vec_q<..., LANES=64>` = **one wavefront per output row, 2 rows per block**, grid
`(N/2, 1, routes)`, one block per (2 rows, route). Every shape got that.

### 1.2 The ladder

`LANES` lanes cooperate on one row, so `64/LANES` rows share a wavefront and a block covers `ROWS`
rows of one routed expert (`moe_vec.cuh`, `launch_moe_vec_plan`). `LANES` only changes the *partition*
of the K loop, never the arithmetic per block, so modes differ by ≤ 5e-4 against a dequantised fp32
reference (fp16 output rounding), i.e. they are equivalent, not bitwise, which is expected and allowed
(`rel < 2e-3`).

| mode | LANES×ROWS | rows/wave | Q8_0 blocks per lane-iteration |
|---|---|---|---|
| 0 | 64×2 (historical) | 1 | 16 |
| 1 | 32×2 | 2 | 8 |
| 2 | 32×4 | 2 | 8 |
| 3 | 16×4 | 4 | 4 |
| 4 | 16×8 | 4 | 4 |
| 5 | 64×1 | 1 | 16 |
| 6 | 16×2 | 4 | 4 |
| 7 / 8 / 9 | 64×4 / 64×8 / 32×8 | 1 / 1 / 2 | 16 / 16 / 8 |

Kill switch `VLLM_GFX906_Q8_GEMV_LADDER=0` (restores mode 0 everywhere); bisection override
`VLLM_GFX906_Q8_GEMV_MODE=0..9`.

### 1.3 Measured — MoE matvec, µs per layer (CUDA-graph replay, `results/kernel/moe/l1-full`)

`up+gate`: K=2560, N=1280, 38.32 MB for 11 routes. `down`: K=640, N=2560, 19.16 MB.

| mode | down m=1 | m=2 | m=4 | m=16 | up m=1 | m=2 | m=4 | m=16 |
|---|---|---|---|---|---|---|---|---|
| 0 (64×2) | 39.9 | 69.9 | 143.7 | 589.1 | **66.9** | **119.2** | **220.8** | **957.9** |
| 1 (32×2) | 36.4 | 69.7 | 136.3 | 567.7 | 97.5 | 133.5 | 237.9 | 968.1 |
| 2 (32×4) | 38.5 | 64.0 | 127.0 | 554.1 | 71.3 | 127.9 | 222.0 | 1004.1 |
| 3 (16×4) | 45.5 | 72.4 | 131.0 | 577.5 | 85.6 | 142.2 | 239.3 | 1052.0 |
| **4 (16×8)** | **35.8** | **61.5** | **120.5** | **547.2** | 70.5 | 133.8 | 235.9 | 1065.0 |
| 5 (64×1) | 68.1 | 133.7 | 265.0 | 1052.6 | 77.5 | 128.3 | 231.2 | 992.8 |
| 6 (16×2) | 41.8 | 77.0 | 152.2 | 638.8 | 104.9 | 161.5 | 290.1 | 1221.2 |
| 7 (64×4) | 37.8 | — | — | — | 94.1 | — | — | — |
| 8 (64×8) | 63.8 | — | — | — | 138.3 | — | — | — |
| 9 (32×8) | 128.0 | — | — | — | 239.7 | — | — | — |
| **auto** | 36.8 | 61.5 | 122.7 | 542.9 | 66.9 | 122.2 | 220.7 | 994.8 |

**Why mode 4 wins on the down projection but loses on up+gate.** A 640-wide expert row is 20 Q8_0
blocks: the 64-lane mapping covers 16 blocks per iteration, so iteration 2 runs at 4/16 lane
occupancy (25%). 16 lanes cover 4 blocks per iteration, so 20 blocks tile exactly in 5 iterations.
The same reasoning would favour 16 lanes on *every* shape, but a 16-lane group reads only 136
contiguous bytes per row per iteration (4 blocks) instead of 544 B, and 4 such segments per
wavefront: on the 2560-wide rows (80 blocks, no tail waste at any width) the wider contiguous
access wins by 5–13%. Measured, not assumed — mode 3 (16×4) is 14% *worse* on the down projection
than mode 4 (16×8) at M=1, so rows-per-block matters independently of lanes-per-row.

Auto rule (`gfx906_q8_moe_gemv_auto_mode`): `blocks_per_row ∈ [16,32] && %4 == 0` → mode 4, else
mode 0. For our model that is exactly "down → 16×8, up+gate → 64×2".

At M=1: up 573 GB/s, down 480 → **535 GB/s** (mode 4), roofline 803 GB/s copy. The up projection is
within 29% of the copy ceiling and no mapping in the family improves it; the remaining gap is the
canonical 34-byte block layout (four lanes re-read each block's 2-byte scale, 544 B segments not
aligned to 128 B), which is the repack work port-mmq owns, not a geometry question.

### 1.4 Measured — 48-layer MoE-only decode pass (the L2 gate)

One token, 11 routes/layer, 48 layers, `ggml_moe_decode_silu` per layer, interleaved A/B, medians of
5-7 event-timed graph replays of 20-25 passes:

| run | baseline (ladder off) | ladder on | delta | GB/s |
|---|---|---|---|---|
| synthetic, pair b | 5281.03 µs | 5089.34 µs | **+3.63%** | 522 → 542 |
| synthetic, pair c | 5286.68 µs | 5107.84 µs | **+3.39%** | 522 → 540 |
| synthetic, first run | 5190.65 µs | 5049.66 µs | +2.72% | 531 → 546 |
| **real Q8_0 weights** (blk.0 gate/up/down, 16 experts) | 5270.90 µs | 5060.92 µs | **+3.98%** | 523 → 545 |
| real weights, first run | 5245.81 µs | 5068.81 µs | +3.37% | 526 → 544 |

Median across pairs: **+3.4% synthetic, +3.7% real weights**; the spread of the paired deltas is
0.24 pp, so the effect is real and above the 2% L2 gate. The pass reaches 545 GB/s of Q8_0 weight
bytes against the 803 GB/s copy ceiling (68%), with the same ~25-30% geometry/alignment loss the
dense Q8_0 GEMV shows (q8ops measures 550-660 GB/s on the dense shapes).

### 1.5 Port A2 — dense GEMV: a measured negative result

The hypothesis (llama.cpp T1.6 lite) was that `mul_mat_vec_q8_0_q8_1_row_tile<4>` should be extended
from `rows ≥ 2048` down to rows 128..2048, which would cover shexp up/gate (640×2560), shexp down
(2560×640), hc_down (320×10240), hc_up (10240×320) and the router (512×2560). Measured (graph
timing, `results/kernel/moe/l1-full`), the row-tile kernel is **worse on every one of those**:

| shape (K×N) | generic (µs) | row_tile<2> | row_tile<4> | result |
|---|---|---|---|---|
| 2560×640 shexp up/gate, M=1 | **5.94** | 6.61 (−11%) | 6.95 (−17%) | generic wins |
| 640×2560 shexp down, M=1 | **5.94** | 6.61 (−11%) | 6.95 (−17%) | generic wins |
| 10240×320 hc_up, M=1 | **8.1** | 14.6 (−80%) | 23.0 (−184%) | generic wins |
| 320×10240 hc_down, M=1 | **15.0** | 16.3 (−9%) | 17.6 (−17%) | generic wins |
| 2560×512 router, M=1 | **5.0** | 5.6 (−12%) | 7.8 (−56%) | generic wins |
| 2560×248320 lm_head, M=1 | 1080.5 | 1004.4 | **1003.0 (+7.2%)** | row_tile wins |

The row-tile kernel gives each wavefront a *serial* group of R rows while the generic kernel gives it
2 independent waves; that only pays when `rows/R` still leaves thousands of waves in flight
(lm_head: 62k). At rows ≤ 5120 the wave count collapses (hc_up: 2560 waves → 640 with R=4) and the
kernel becomes latency-bound. The auto rule therefore stays at the historical
`rows >= 2048 → row_tile`, with one measured exception: **narrow rows (`col <= 1024`, ≤ 32 Q8_0
blocks) keep the generic kernel at every row count**, which recovers **+14%** on shexp-down at M=1
(5.84 vs 6.95 µs, `l1-final` dense-auto) — 48 × 1.7 MB/token, ~1.8% of the token bytes. At M=4
row_tile<2> would be 8% better there, but decode is the priority, and the delta is 0.05% of a token.

Kill switch: `VLLM_GFX906_Q8_GEMV_LADDER=0` (historical behaviour) / `VLLM_GFX906_Q8_DENSE_MODE=0|1|2|4`.

---

## 2. Port B — router top-k by rank

Current kernel on our shape (512 experts, k=11, wave64): `topkGating`, one row per wave, `k`
dependent argmax butterflies (6 shuffle rounds each, 3 values per round) plus a rescan of the
lane-local 8 values per round.

`topkRank<512|256>` (`csrc/moe/topk_softmax_kernels.cu` **and** its mirrored copy
`csrc/libtorch_stable/moe/topk_softmax_kernels.cu`, which is the one compiled into `_moe_C`): one row
per block, 512 threads, one expert per thread, keys as **ordered float bits** in LDS; expert i's rank
is `#{j : key_j > key_i or (key_j == key_i and j < i)}`, so selection is one pass of independent
compares, independent of `n_expert_used`. Softmax is applied only to the k winners (monotonicity +
top-k renormalisation cancels the denominator).

**The score arithmetic replicates `topkGating` exactly** — same 64-lane column layout
(`TopkConstants<EXPERTS,16,64,InputType>`), same butterfly max/sum, same `expf(x-max)*1/sum`, same
NaN/Inf clamp, same `scale/selected_sum` winner scaling and the same `source_rows` layout. The L0 gate
proves it:

```
$ python topk_l1.py --arm compare --ref rank0.pt --new rank1.pt
router512_f32      weights_bitwise=True ids_bitwise=True src_bitwise=True max|dw|=0.000e+00
router512_f32_m64  ... (8 cases: 1/64 tokens, renormalize on/off, forced duplicate logits,
fp16 logits, 256 experts k=8, k=32, wide dynamic range)
TOPK_BITWISE_OK
```

So ids and weights are **bit-identical**, not merely equivalent — stronger than the mission's
requirement (it expected 1-ulp weight drift and near-tie id swaps).

Timing (48 top-k launches under CUDA-graph replay, one launch per layer; µs/launch):

| M | insertion/butterfly (`VLLM_GFX906_TOPK_RANK=0`) | rank (`=1`) | delta |
|---|---|---|---|
| 1 | 16.07 | **12.03** | **−25.1%** |
| 4 | 16.16 | **12.06** | **−25.4%** |
| 16 | 16.13 | **12.14** | **−24.7%** |
| 64 | **16.28** | 16.30 (gated off → old kernel) | 0 |

At M=64 the one-expert-per-thread block spends 8 waves on 512 compares where the butterfly kernel
spends 11 dependent rounds on 4 rows, so the rank path is gated to `num_tokens <= 16` (decode and
MTP verify are 1..16) and wide batches keep the existing kernel. End-to-end value: 48 × 4.04 µs =
**≈ 194 µs/token**, i.e. ~3% of a 6.5 ms roofline decode step. This is the same mechanism and
comparable magnitude as the fork's T8 (−31.9% kernel, +1.24% e2e at their much slower token time).

Kill switch `VLLM_GFX906_TOPK_RANK=0`. Applicability: `n_expert ∈ {256,512}` with one row per
wavefront (16-bit routers with 256 experts pack two rows per wave in the reference layout and keep
the old kernel), `k ∈ (0,64]`, no bias, full expert range, packed rows, tokens ≤ 16.

---

## 3. Port C — thin-GEMV ladder (mostly a negative result)

### 3.1 What changed

`low_latency_gemm.py::_hc_gemv`:
* `BLOCK_K = min(1024, next_pow2(K))` + `tl.static_range` K loop + a 2-D `(NUM_M, BLOCK_K)`
  accumulator for 1..4 rows. At K=10240 this replaces a single 16384-wide masked load (37% waste,
  whole row converted to fp32 in registers) with 10 streamed 1024-wide blocks.
* `(N, K) → num_warps` ladder (4 warps for row ≥ 2048, 2 for ≥ 512, 1 below).
* **For > 4 rows the original kernel is kept**: the blocked form's 2-D accumulator spills
  (`NUM_M × BLOCK_K` fp32), which is a 55–111% regression at 8/16 rows, and the token-outer form I
  also measured is 55-111% worse there too because the weight row no longer stays in registers.
* `_THIN_GEMV_SHAPES` + `VLLM_QWEN4EXP_THIN_GEMV` (default on) extend coverage to the HC up
  projection (10240×320) and the router shape when its weight is fp16.

Standalone A/B of the two Triton kernels (`kernels/gfx906_moe/bench/thin_gemv_l1.py`, graph timing,
fp32 accumulate, `enable_fp_fusion=False`, maxrel vs fp32 reference ≤ 3.5e-4):

| shape | m | old | new (blocked) | delta |
|---|---|---|---|---|
| HC down 336×10240 (6.88 MB) | 1 | 13.79 µs | **11.08 µs** | **+19.6%** (621 GB/s) |
| | 2 | 19.12 | **11.63** | **+39.2%** |
| | 4 | 28.92 | **18.09** | **+37.5%** |
| | 8 | 43.39 | 67.52 | −55.6% → wide kernel used |
| | 16 | 79.16 | 167.40 | −111% → wide kernel used |
| HC up 10240×320 (6.55 MB) | 1 | 31.56 | 31.53 | +0.1% |
| | 4 | 55.11 | **32.48** | **+41.1%** |
| | 8/16 | 104 / 204 | wide kernel | unchanged |
| scalar gate 1×2560 | 1 | 2.25 | 2.39 | −6% |
| | 4 | 4.59 | **3.60** | **+21.6%** |

### 3.2 Why this does not move the decode step

At M=1..4 the HC chain never reaches this kernel: `Qwen4ExpHyperConnection._use_native_decode_mix`
returns true and `qwen4exp_hc_mix` (`csrc/rocm/skinny_gemms_llmm1.cu:175`) does
combine + norm + down + inject + silu + up + gate-mix in 3 launches. The router (`ffn_gate_inp`) is
**F32** in the GGUF and at M=1 is already routed to `ops.LLMM1` by
`_gfx906_unquantized_gemm_impl` (m % 4 == 0, n == 1, k ≤ 8192); my ladder requires an fp16 weight and
therefore declines it rather than silently changing the logits dtype. GDN β/α are not separate
matvecs in this model (one merged `in_proj`). So Port C's real coverage is the 5..16-row verify band
(MTP with more than 4 draft tokens, small chunked-prefill steps), where the >4-row path is unchanged
by design.

Limitation: the module cannot be imported outside the engine in this container
(`import vllm.config` segfaults in a bare container on this image, before my module is imported), so
the numbers above are from the identical Triton kernels run standalone; the shipped dispatch (1..4
rows blocked / >4 rows original) is a static 20-line branch and the wide path is byte-for-byte the
original kernel.

---

## 4. Roofline

| quantity | value | source |
|---|---|---|
| HBM copy (1 GiB) | 803 GB/s | `notes/01_runtime.md` §4.3 |
| HBM add (3 B/elem) | 1317 GB/s | same |
| dp4a (dot4) peak | 51.8 TOPS | same |
| decode weight bytes/token | ≈ 4.6 GB (2.76 GB routed experts) | inventory + §1.1 |
| weight-only floor/token | 5.7 ms @ 803 GB/s | derived |
| **MoE GEMV M=1** | up 573 GB/s, down 535 GB/s | §1.3 (71% / 67% of copy) |
| **48-layer MoE pass** | 522 → 545 GB/s | §1.4 (68% of copy) |

Everything measured is bandwidth-bound and 30% below the copy ceiling; the remaining gap is the
canonical 34-byte Q8_0 block layout (scale sharing + misaligned 544 B segments), not the mapping.
That is the repack thesis (port-mmq), and it is now the only path to a larger decode win.

## 5. Reproduction

```bash
# build (from the host, queues behind the shared flock; 3-4 min incremental)
./infra/drun.sh --gpus none -- bash kernels/gfx906_moe/build_extension.sh

# L1/L2 sweep on this session's leased GPU (acquires a lease itself)
ARMS=moe,ref,l2,topk GGUF=/path/to/Qwen3.8-...-00004-of-00006.gguf \
  bash kernels/gfx906_moe/bench/run_l1.sh        # or ./kernels/gfx906_moe/bench/go.sh

# one arm, one mode (the mode env is read once per process)
python kernels/gfx906_moe/bench/moe_l1.py --arm moe --mode 4 --dev 0 --out /tmp/x.csv
python kernels/gfx906_moe/bench/topk_l1.py --arm dump --rank 1 --dev 0 --out /tmp/r1.pt
```

Arms: `moe` (geometry sweep), `dense` (row-tile plan), `ref`/`dense_ref` (correctness vs a
dequantised fp32 reference, `maxrel` printed), `l2` (48-layer MoE pass, `--gguf` for real weights),
`topk` (dump/compare/bench/router). Timing is CUDA-graph replay because eager timing of these small
kernels measures the Python wrapper (3 allocations + dispatch ≈ 15 µs/call at M=1).

## 6. Integration

* All three ports are behind runtime kill switches: `VLLM_GFX906_Q8_GEMV_LADDER` (MoE + dense),
  `VLLM_GFX906_Q8_GEMV_MODE`, `VLLM_GFX906_Q8_DENSE_MODE`, `VLLM_GFX906_TOPK_RANK`,
  `VLLM_QWEN4EXP_THIN_GEMV`. Defaults are the measured-best configuration; each `=0` restores the
  pre-port behaviour without a rebuild.
* No new host-side allocation, no new sync on the steady-state path; the MoE/top-k ops remain
  CUDA-graph safe (all timing above is graph replay).
* Committed locally on `gfx906-opt` (not pushed). Files touched: `csrc/quantization/gguf/moe_vec.cuh`,
  `csrc/quantization/gguf/gguf_kernel.cu` (mmvq/moe dispatch region only: `q8_0_row_tile_plan` +
  `case 8:`), `csrc/quantization/gguf/ggml-common.h` (`#pragma once`, build fix),
  `csrc/moe/topk_softmax_kernels.cu` + its `csrc/libtorch_stable/moe/` mirror,
  `vllm/models/qwen4_exp/amd/low_latency_gemm.py`, `kernels/gfx906_moe/**`, this note.

### Build gotchas found (cost two rebuilds; relevant to every agent)

1. **Header-only edits are not rebuilt.** The hipify step re-copies `csrc/**` into
   `build/temp.../csrc/**_hip.*` and ninja tracks the *copy*; editing a `.cuh` does not refresh it, so
   `ninja` reports "Up-to-date" and the `.so` keeps the old code. `touch` the `.cu` that includes the
   header (or the copy) after a header edit.
2. **`csrc/moe/topk_softmax_kernels.cu` is not what `_moe_C` compiles.** The stable-ABI target builds
   `csrc/libtorch_stable/moe/topk_softmax_kernels.cu` (a near-copy with different include paths),
   listed in `CMakeLists.txt:1047`. Edit both, or the change silently does not exist at runtime.
3. `gguf_kernel.cu` briefly failed to build because `mmq_mi50.cuh` includes the generated
   `ggml-common_hip.h` a second time; `ggml-common.h` had no include guard. Added `#pragma once`.

## 7. Negative / retracted, so they are not re-tried

1. **Extending the dense row-tile kernel below 2048 rows is a regression** (−8…−44%, §1.5). Only
   lm_head-class outputs (≥ 10k waves) benefit. The `col <= 1024` generic-kernel exception is the one
   win in that region (+14% on shexp-down at M=1).
2. **16 lanes per row is not a universal win.** It pays only when the row's block count does not tile
   the 64-lane mapping (640 → 20 blocks, 25% tail); at 2560 (80 blocks) it is 5-13% worse because each
   lane group reads 4× fewer contiguous bytes.
3. **More rows per block is not monotone**: 64×4 / 64×8 / 32×8 are 40-260% worse than 64×2 on up+gate,
   so only the 16-lane, 8-row combination (mode 4) was worth keeping.
4. **The rank top-k loses at M=64** (+12%): it is a small-batch kernel; the gate at 16 tokens is part
   of the port, not an afterthought.
5. **Port C cannot move the decode step** (§3.2): HC is HIP-fused at ≤ 4 rows, the router is F32 on
   LLMM1, GDN β/α do not exist as matvecs.
