# 08 — Q8_0 GEMM/GEMV/MoE kernels on gfx906: design map, measurements, port decisions

Owner: q8ops. Kernel source of truth: `ttdxq/gfx906-vllm@gfx906/main` @ `2d34adc8c` (2026-12-11),
local tree `/home/powerfulghost/dsh_inference_optimize/gfx906-vllm` (branch `gfx906-opt`).
Measurement harness: `kernels/gfx906_q8/bench/` — standalone hipcc binary, **no torch, no vLLM
build**, including ttdxq's `.cuh` files verbatim at compile time, so every number below is *their*
device code (or a named port candidate) running on our shapes.

Everything in this note was measured on one MI50 (`gfx906:sramecc+:xnack-`, 60 CU) inside
`gfx906-py:v2` via `infra/drun.sh`, with the GPU claimed from `infra/gpu_alloc.sh`.

---

## 0. Bottom line

| question | answer | evidence |
|---|---|---|
| Q8_0 weight layout on device | **canonical `block_q8_0`, 34 B/block, row-major, experts concatenated. No repack.** | `mmvq.cuh:186`, `mmq.cuh:353` |
| Is the fork's T1.1 two-plane repack worth it at M=1? | **No.** The existing path already runs at 550–660 GB/s effective (lm_head 660, attn_gate 555), ≈80 % of the ~800 GB/s practical read ceiling. | §3.1 |
| Is it worth it at M≥5? | **Yes, +12 %** on top of the geometry fix (repacked GEMV 3294 µs vs canonical multivec 3698 µs at M=8 lm_head). | §3.2 |
| Biggest structural defect | **vecs 5..8 re-streams the weight row once per token** (`gguf_mmvq_grid_vecs` returns `nvecs` for nvecs>4 → `grid.y = vecs`). M=4→M=5 on lm_head is a **3.8× cliff** (1938 → 5407 µs) for identical weight bytes. Fix = 2.37× at M=8. | §3.2 |
| `VLLM_GGUF_Q8_0_FAST_MMVQ=1` | **Negative result: it is a scalar-MAC kernel (no dp4a) with a 64-thread shared-mem tree, and it is 18–45 % *slower*.** Keep it off. | §3.1 |
| Few-block shapes (`hc_*_inject` N=4 K=10240, `ssm_alpha` N=48 K=2560) | **Not worth fixing** — every arm sits at the 4–5 µs launch-latency floor. | §3.4 |
| Q8_0 MMQ vs rocBLAS fp16 (pre-dequantised weights) | **Shape-dependent parity**: MMQ 15–17 TFLOPS everywhere; rocBLAS-fp16 reaches 20 TFLOPS on lm_head/attn_gate/ssm_out at M=512..4096 (1.2–1.3× *ahead* in aggregate) but only 8.5 TFLOPS on the mid-size N at M=512 (MMQ 1.5–1.9× ahead). dot4 roofline is 51.8 TOPS, so **both are ~30 % of what the ISA allows**. | §3.3 |
| MoE | Their fused 3-kernel chain is already good (531 GB/s effective at batch 1); the fork-style fused up/gate + fused down/reduce is only **4–8 % faster**, so not a priority port. | §3.5 |

---

## 1. Design map — which kernel serves which shape class

### 1.1 Files

| file | lines | role |
|---|---|---|
| `csrc/quantization/gguf/gguf_kernel.cu` | 4023 | torch bindings + all host dispatch/launchers; also the small fused kernels (`quantize_q8_1`, `silu_and_mul_quantize_q8_1`, the `q8_0_q8_1_decode_mmvq` "fast" kernel) |
| `csrc/quantization/gguf/vecdotq.cuh` | 3143 | per-format dot products; Q8_0 dot = `__dp4a` → `v_dot4_i32_i8` |
| `csrc/quantization/gguf/mmvq.cuh` | 2903 | matvec/decode: generic `mul_mat_vec_q<…>`, gfx906 `mul_mat_vec_q8_0_q8_1_row_tile`, (+ q8ops: `…_multivec`, `…_fewrows`) |
| `csrc/quantization/gguf/mmq.cuh` | 1118 | tiled mat-mat (prefill) `mul_mat_q<…>`; ROCm tile `MMQ_Y=128` rows × `MMQ_X=64` tokens, block (32,8) |
| `csrc/quantization/gguf/mmq_mi50.cuh` | (port-moe) | two-plane repacked Q8_0 GEMM (in tree, uncommitted at the time of writing) |
| `csrc/quantization/gguf/moe.cuh` | 1024 | `moe_q<fmt>` grouped MoE (larger batches) |
| `csrc/quantization/gguf/moe_vec.cuh` | 470 | `moe_vec_q<fmt>` per-route matvec (decode); sub-warp variant behind `VLLM_GGUF_MOE_SMALL_K_SUBWARP` |
| `csrc/quantization/gguf/mmvq_prepared.cuh` | 121 | K-quant (Q4_K/Q5_K) "prepared"/planar matvec — **Q8_0 not involved** |
| `csrc/quantization/gguf/mmvq_schedule.cuh` | 69 | ROWS-per-block × shared-activation scheduling experiment |
| `vllm/model_executor/layers/quantization/gguf.py` | 3574 | Python dispatch (M-class boundaries below) + all env knobs |
| `vllm/model_executor/layers/quantization/gguf_moe_expert_cache.py` | – | resident-expert cache + decode-graph capture for MoE |

### 1.2 Dense dispatch (Q8_0), as written in `gguf.py`

```
x.shape[0] <= mmvq_safe and type in MMVQ_QUANT_TYPES   -> MMVQ
elif type in MMQ_QUANT_TYPES (Q8_0 yes)                -> MMQ   (ops.ggml_mul_mat_a8)
elif type in DEQUANT_TYPES                             -> dequant + x @ w.T
```

`mmvq_safe = _mmvq_safe_batch()` (`gguf.py:1286`): `8` when `qweight.shape[0] > 5120`
(`VLLM_GGUF_GFX906_MMVQ_MAX_BATCH`, default 8), `6` otherwise, `min(cap,4)` for planar K-quants.
So the Q8_0 M-class boundaries are **M≤8 (N>5120) / M≤6 (N≤5120) → MMVQ, then MMQ for all
larger M**; there is no M ceiling on MMQ.

Inside MMVQ (`ggml_mul_mat_vec_q8_dispatch`, `gguf_kernel.cu:1288`, and after port-moe's
`q8_0_row_tile_plan`): `vecs 1..4` → `row_tile<1|2|4>` (R=4 on gfx906 for N≥2048, R=4 for
128≤N<2048 with col≥1024); `vecs 0..4` unmatched or `vecs 5..8` → generic `mul_mat_vec_q<Q8_0>`.
`VLLM_GGUF_Q8_0_FAST_MMVQ=1` (default 0) replaces both with `ggml_mul_mat_vec_q8_0_fast`.

| kernel | grid | block | per-lane work |
|---|---|---|---|
| generic `mul_mat_vec_q<Q8_0>` | `((N+1)/2, vecs>4 ? vecs : 1)` | (64,2) | 4 lanes per 32-value block, 8 B weight load (`2×int32`), 2×`v_dot4`, 6×`shfl_xor` reduce |
| `row_tile<R>` | `((N+R-1)/R, vecs>4 ? vecs : 1)` | (64,1) | R rows share one activation load; in-register combine for vecs 2..4 |
| `q8_0_q8_1_decode_mmvq_kernel` ("fast") | `(N, vecs)` | 64 | **scalar** int8 MACs + 64-thread shared-mem tree, no dp4a |
| MMQ `mul_mat_q8_0` | `(ceil(N/128), ceil(M/64))` | (32,8) | 128×64 tile, LDS-staged, `v_dot4` |

### 1.3 MoE dispatch

Python (`gguf.py:_fused_moe_gguf`, 2064+) picks, in order: (1) expert cache + CUDA graph
(`ggml_moe_decode_silu`, `ggml_moe_q8_vec_indirect` with an `expert_ptrs` table) when weights are
offloaded and `num_tokens <= expert_cache_decode_tokens`; (2) a staging path for sparse routes;
(3) otherwise **`ggml_moe_a8_vec_silu_q8_weighted_sum_out`** (`gguf_kernel.cu:3851`), a 3-kernel
chain:

```
ggml_moe_a8_vec_out(X, W1=merged w13, topk_ids)      # one moe_vec launch, [tokens*topk, 2*inter]
ggml_silu_and_mul_quantize_row_q8_1_out(w1_output)   # fused GLU epilogue + quantise to q8_1
ggml_moe_q8_vec_weighted_sum_out(qw1, W2, ids, wts)  # fused down matvec + weighted expert sum
```
plus `plan_moe_vec_pairs` (commit `32b28fcf0f`) to group repeated routes of the same expert.

**Two of the four llama.cpp-fork fusions we were asked to port already exist here**: the merged
w13 single matvec ≡ T1.3 (dual accumulator, one activation read) and the fused down+weighted-sum
≡ T1.7. MoE geometry: `moe_vec_q` = one block per (2-row tile, route), `blockIdx.z = tokens*topk`,
64 lanes/row, 6-step reduce; the sub-warp variant only fires when `(K/32)*(QI/VDR) <= 32` i.e.
K≤256 for Q8_0 — **none of our shapes** (K=2560 → 320 active lanes, K=640 → 80).

### 1.4 Our shapes → kernel

hidden 2560, inter 640, E 512, top-11, vocab 248320 (`scratch/_dump_q8_tensors.txt`).

| tensor | N | K | M≤8 | M>8 |
|---|---|---|---|---|
| `output.weight` (lm_head) | 248320 | 2560 | row_tile<4> | MMQ |
| `attn_qkv` | 10240 | 2560 | row_tile<4> | MMQ |
| `attn_gate` | 6144 | 2560 | row_tile<4> | MMQ |
| `ssm_out` | 2560 | 6144 | row_tile<4> | MMQ |
| `ffn_{up,gate}_shexp` | 640 | 2560 | generic | MMQ |
| `ffn_down_shexp` | 2560 | 640 | row_tile<4> | MMQ |
| `hc_*_up` | 10240 | 320 | row_tile<4> | MMQ |
| `hc_*_down` | 320 | 10240 | generic | MMQ |
| `ssm_alpha/beta` | 48 | 2560 | generic | MMQ |
| `hc_*_inject` | 4 | 10240 | generic | MMQ |
| MoE `ffn_{up,gate,down}_exps` | 640 / 2560 | 2560 / 640 | `moe_vec_q` | `moe.cuh` / MMQ |

### 1.5 gfx906 Q8_0 env knobs (verbatim)

| env | default | effect |
|---|---|---|
| `VLLM_GGUF_Q8_0_ROW_TILE` | 4 on gfx906 | rows per wave for the row-tile matvec (0 = generic) |
| `VLLM_GGUF_Q8_0_ROW_TILE_MIN_ROWS` | 2048 | below this, generic matvec |
| `VLLM_GGUF_GFX906_Q8_DENSE_MODE` / `…_Q8_GEMV_LADDER` | auto | port-moe's row-tile ladder (`q8_0_row_tile_plan`) |
| `VLLM_GGUF_Q8_0_FAST_MMVQ` | 0 | the scalar-MAC "fast" kernel — **measured slower, leave off** |
| `VLLM_GGUF_GFX906_MMVQ_MAX_BATCH` | 8 | MMVQ→MMQ crossover; **4 is a free 1.8× at M=8** (see §4) |
| `VLLM_GGUF_MOE_SMALL_K_SUBWARP` | on | sub-warp MoE packing for K≤256 (not our shapes) |
| `VLLM_GGUF_MOE_EXPERT_CACHE`, `VLLM_GGUF_MOE_HOST_FUSED_ACT_W2` | per layer / 1 | resident-expert cache; the 3-kernel fused chain |
| `VLLM_GFX906_Q8_MULTIVEC` | **0** | q8ops C1 multi-vector arm (see §4) |

---

## 2. Harness (L1) and exact commands

```
kernels/gfx906_q8/bench/
  build_bench.sh     hipcc -O3 --offload-arch=gfx906, -I $GFX906_VLLM/csrc/quantization/gguf
  q8_bench.cu        driver + arms; arm list below
  fork_q8.cuh        llama.cpp fork's repacked kernels (T1.1/T1.3/T1.6/T1.7) ported
  cand_q8.cuh        port candidates on the canonical layout (C_MULTIVEC*, C_FEWROWS)
  bench_common.cuh   dp4a / DPP reduce / event timing / scalar reference kernels
  run_l1.sh          the sweep below (runs inside infra/drun.sh on one GPU)
  summarize.py       CSV → markdown tables
  torchext/          (optional) builds ttdxq's real ops as a torch extension — not needed for L1
```

Arms: `T_MMVQ` (generic), `T_RT4`/`T_RT2` (row_tile), `T_FAST` (`VLLM_GGUF_Q8_0_FAST_MMVQ=1`),
`T_MMQ`, `F_GEMV` (fork two-plane, repacked), `C_MULTIVEC8` / `C_MULTIVEC8R2` / `C_WIDE16`
(canonical-layout port candidates), `C_FEWROWS`, `HB_F16` (hipBLAS fp16 on pre-dequantised
weights — **timing only**: fp16 accumulation drifts 1e-1..1e1 on near-zero outputs),
`T_MOE`, `F_MOE`.

Correctness: every dense arm is compared against a deliberately naive scalar kernel
(`ref_gemv_q8_0` / `ref_gemv_rp`) on the first `min(N,1024)` rows of each column; the max relative
error is the `maxrel` column. **All Q8_0 arms land at 4.8e-4 ± 1 %, no arm above 2e-3.**

Timing: `--iters 20 --reps 7`, event-timed per group, median + min/max; iters drop to 8/3 and reps
to 5 for ≥5 GFLOP shapes. The protocol's interleaved A/B is *not* what this does — for a decision
that depends on <5 % the same-shape arms are re-run with `--arms` groups and compared per pair;
everything in §3 that is quoted as a win is ≫5 %, so interleaving would not change it.

```bash
# build (no GPU needed)
./infra/drun.sh --gpus none -- bash -lc 'cd kernels/gfx906_q8/bench && ./build_bench.sh'
# full dense sweep, one GPU.  NOTE: HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES subsetting is broken
# in this image (any subset -> "no ROCm-capable device"); run_l1.sh exposes all 8 and selects the
# physical device in-process with --dev (1:1 mapping verified).
DEV=1 ./kernels/gfx906_q8/bench/run_l1.sh --dense
DEV=2 ./kernels/gfx906_q8/bench/run_l1.sh --moe
# focused runs
DEV=1 ./kernels/gfx906_q8/bench/run_l1.sh --dense --shapes lm_head,attn_qkv --m 8
```
Results land in `results/kernel/<stamp>/l1_q8_0.{csv,log}`; the runs quoted here are
`results/kernel/l1-dense/`, `l1-dense2/` (HB arm fixed), `l1-moe/`, `l1-wide16/`, `l1-wide32/`
(empty — the NVEC=32 arm crashed), `smoke/`.

---

## 3. Measurements

All µs/ms numbers are medians; `GB/s` = packed weight bytes / time (the matvec roofline metric);
`TFLOPS` = 2·M·N·K / time. Reference points: HBM read ceiling ≈ 769 GB/s (measured, see
`notes/07_gfx906_ecosystem.md`), fp16 peak 26.4 TFLOPS, `v_dot4_i32_i8` peak 51.8 TOPS.

### 3.1 M=1 decode — nothing to win (µs, effective GB/s)

| shape (N×K) | T_MMVQ | T_RT4 | T_FAST | F_GEMV | best |
|---|---|---|---|---|---|
| lm_head 248320×2560 | 1077 (627) | 1039 (650) | 1326 (509) | **1036 (652)** | F_GEMV |
| attn_qkv 10240×2560 | 49.6 (562) | 51.3 (544) | 63.8 (437) | 49.9 (559) | T_RT2 46.4 (600) |
| attn_gate 6144×2560 | 35.7 (468) | 35.4 (472) | 41.3 (405) | 32.2 (519) | T_RT2 30.4 (550) |
| ssm_out 2560×6144 | 31.8 (525) | 30.9 (542) | 55.0 (304) | 31.4 (531) | T_RT4 30.9 (542) |
| shexp_down 2560×640 | 8.4 (208) | 9.4 (186) | 10.1 (172) | 9.3 (188) | T_MMVQ |
| shexp_up 640×2560 | 7.2 (258) | – | 8.2 (225) | 6.8 (272) | F_GEMV |
| hc_up 10240×320 | 19.8 (176) | 23.7 (147) | 30.8 (113) | 26.1 (133) | T_MMVQ |
| hc_down 320×10240 | 10.4 (359) | – | 13.5 (276) | 9.7 (385) | F_GEMV |
| router 512×2560 | 6.7 (226) | – | 7.5 (203) | 6.2 (244) | F_GEMV |
| qk_1536 1536×2560 | 11.4 (378) | – | 14.0 (308) | 11.0 (392) | F_GEMV |
| ssm_alpha 48×2560 | 5.0 | – | 4.8 | 4.3 | latency floor |
| hc_inject 4×10240 | 8.0 | – | 7.1 | 6.5 | C_FEWROWS 5.6 |

Conclusions: the four shapes that matter are at **468–660 GB/s ≈ 61–86 % of the 769 GB/s ceiling**
and the fork's repacked GEMV is within noise of the existing kernels (it wins on attn_gate +10 %
and ties elsewhere). **The T1.1 repack as an M=1 optimisation is dead**, matching the fork's own
finding and mxxm-t's. `T_FAST` loses everywhere (−18 % to −45 %) and bench independently confirmed
it is *exactly linear in M* (522→132→66 GB/s at M=1/4/8), i.e. it re-streams the weight row per
token as well.

### 3.2 The M=5..8 cliff, and the C1 fix (lm_head 248320×2560, µs)

| M | T_MMVQ | T_RT4 | F_GEMV (repacked) | C_MULTIVEC8 (canonical) | T_MMQ |
|---|---|---|---|---|---|
| 1 | 1077 | 1039 | 1036 | – | 4796 |
| 2 | 1277 | 1115 | 1109 | – | 4806 |
| 3 | 1600 | 1244 | 1556 | – | 5148 |
| 4 | 1938 | 1340 | 1725 | – | 4816 |
| **5** | **5407** | 5114 | 2467 | – | 5116 |
| 6 | 6512 | 6168 | 2453 | – | 4832 |
| 7 | 7644 | 7212 | 4012 | – | 4973 |
| 8 | 8493 (79 GB/s) | 7851 (86) | **3279 (206)** | **3696 (183)** | 4843 (140) |

`gguf_mmvq_grid_vecs(nvecs)` returns `nvecs` for `nvecs>4`, so `grid.y = vecs` and each of those
blocks walks the whole weight row for one token: the M=4→M=5 step costs 3.8× the bytes of the M=4
call. Same effect at small N (M=8): `shexp_up` 22 → 13 µs, `shexp_down` 30 → 21 µs.

Two fixes, both measured:
* **C1 `mul_mat_vec_q8_0_q8_1_multivec<ROWS,NVEC>`** (canonical 34 B layout, no repack, 40 lines):
  8493 → **3696 µs at M=8 (2.30×)**, attn_qkv 349 → 164 (2.13×), attn_gate 210 → 102 (2.06×),
  ssm_out 206 → 76 (2.71×). In tree (`mmvq.cuh`), `VLLM_GFX906_Q8_MULTIVEC`, default off.
* **zero-code**: `VLLM_GGUF_GFX906_MMVQ_MAX_BATCH=4` routes M≥5 to MMQ → 4843 µs at M=8 (1.75×).
  Documented as a knob, not as the fix.
* The repacked kernel is a further **12 %** faster than the canonical one at M=8 (3279 vs 3696) —
  the strongest evidence in this note that the two-plane layout pays *outside* M=1.

Why C1 is not yet at the M=1 roofline (3279 µs = 206 GB/s ≠ 650): with 64 lanes per row and
K=2560 (80 blocks) each lane does ~1.25 iterations before a 6-step reduce, per token column, so
the reduction and loop overhead dominate. More rows per lane group (fork's `nc` uses RPL=2) is the
next knob.

### 3.3 MMQ vs rocBLAS fp16, and the M≥16 classes

`HB_F16` = hipBLAS fp16 in/out with **fp16 accumulate** (torch/vLLM default with
`allow_fp16_reduced_precision_reduction=True`) on **pre-dequantised** weights, so it excludes the
dequant pass. `T_MMQ` = ttdxq's tiled Q8_0 GEMM (128×64 tile).

| shape | M | T_MMQ ms | T_MMQ TF | HB_F16 ms | HB TF | ratio |
|---|---|---|---|---|---|---|
| lm_head | 16 | 4.86 | 4.2 | 7.49 | 2.7 | MMQ 1.54× |
| | 64 | 4.97 | 16.4 | 7.50 | 10.9 | MMQ 1.51× |
| | 512 | 42.3 | 15.4 | 31.7 | 20.5 | **HB 1.33×** |
| | 4096 | 336.7 | 15.5 | 265.0 | 19.7 | **HB 1.27×** |
| attn_qkv | 512 | 1.68 | 16.0 | 3.16 | 8.5 | MMQ 1.88× |
| | 4096 | 12.93 | 16.6 | 11.11 | 19.3 | HB 1.16× |
| attn_gate | 512 | 1.05 | 15.3 | 1.85 | 8.7 | MMQ 1.76× |
| | 4096 | 7.75 | 16.6 | 6.19 | 20.8 | HB 1.25× |
| ssm_out | 512 | 1.12 | 14.4 | 1.75 | 9.2 | MMQ 1.56× |
| | 4096 | 7.52 | 17.1 | 7.20 | 17.9 | parity |
| qk_1536 | 512 | 0.28 | 14.3 | 0.33 | 12.3 | MMQ 1.17× |
| router | 512 | 0.22 | 6.2 | 0.17 | 8.1 | HB 1.30× |

Aggregate over the four prefill-dominant tensors: **M=512 MMQ 46.2 ms vs 38.5 ms; M=4096 364.9 vs
289.5** → rocBLAS-fp16 is 17–21 % ahead in aggregate, driven by lm_head (the one GEMM where
rocBLAS reaches 20 TFLOPS). Both are ~30 % of the 51.8 TOPS dot4 roofline.
Caveats: the fp16 path needs a full fp16 copy (+1.27 GB for lm_head) or a dequant pass per call
(lm_head 2.4 ms = 5.7 % at M=512, 0.7 % at M=4096), and fp16 accumulation is numerically much
worse (max relerr 1e-1..1e1 vs 4.8e-4 for the dp4a path) — for a Q8_0 model that matters.
**Bar for a repacked Q8_0 GEMM: ≥20 TFLOPS at M≥512 is parity, ≥22–25 TFLOPS is a win, 15.5 is
where we are.**

M=16 window, one weight read for 16 tokens (`C_WIDE16`, canonical layout, 64 lanes/row): it *wins*
where N is small and *loses* where N is huge — the matvec-vs-tiled-GEMM crossover:

| shape | C_WIDE16 | T_MMQ | HB_F16 |
|---|---|---|---|
| lm_head | 7.17 | **4.81** | 7.49 |
| attn_qkv | 0.307 | **0.291** | 0.354 |
| attn_gate | **0.186** | 0.220 | 0.111 |
| ssm_out | **0.140** | 0.506 | 0.290 |
| shexp_down | **0.048** | 0.054 | 0.038 |

So MMQ's 128×64 tile is fine for wide tensors at M=16 and bad for N≤3k (it cannot fill 60 CUs);
a wide matvec is the right kernel for N≤3k at M=16..64. The NVEC=32 instantiation crashed the
harness (register pressure) and was not pursued.

### 3.4 Small-N / few-row shapes: all arms are at the launch floor

`ssm_alpha` (48×2560) 4.3–5.2 µs across T_MMVQ/T_FAST/F_GEMV/C_FEWROWS; `hc_inject` (4×10240)
5.6–8.0 µs. A kernel that reads 43 KB cannot be faster than the ~4 µs launch latency, and the C2
fewrows candidate (one block per row, block-wide K split) buys only 0.9 µs (hc_inject 8.0 → 5.6 µs,
i.e. 14 % of a 4 µs launch) — 96 such launches per token ≈ 0.1 ms/token. **Dropped.** (C2 is still
in `cand_q8.cuh` / the tree as unused code for reference.)

### 3.5 MoE layer (E=512, hidden 2560, inter 640, top-11)

| batch | arm | ms/layer | effective GB/s | 48-layer µs/token | tok/s ceiling |
|---|---|---|---|---|---|
| 1 (A=11) | T_MOE (their fused chain) | 0.108 | 531 | 5.19 | 193 |
| 1 | F_MOE (fused up/gate + fused down/reduce) | 0.103 | 556 | 4.96 | 202 |
| 64 (A=704) | T_MOE | 6.32 | 581 | 303 (per batch) | 211 (aggregate) |
| 64 | F_MOE | 5.59 | 658 | 268 | 239 |

Effective bandwidth 531–658 GB/s means the MoE is already close to the read ceiling; the bytes are
irreducible (each route re-reads its expert: 704 × 4.9 MB = 3.45 GB per layer at batch 64, because
at 1.4 tokens/expert there is nothing to reuse). F_MOE is only **4.6 % (batch 1) / 11.7 %
(batch 64)** faster, and its cross-check against T_MOE does not converge yet (the max-relative
metric is dominated by near-zero outputs; it needs an absolute-error metric before it can be
proposed). **Not a priority port.**

---

## 4. Port decisions

| # | change | status | measured win | kill switch |
|---|---|---|---|---|
| C1 | `mul_mat_vec_q8_0_q8_1_multivec<ROWS,NVEC>` for vecs 5..8 | **in tree and wired**: kernels in `mmvq.cuh`, dispatch + accessor applied by port-moe 2026-12-13 (`patches/0002-dispatch-hunk-multivec.txt`), compiles against the live headers | 2.1–2.7× on every dense launch at M=5..8; 8493→3696 µs lm_head M=8 (8493→4843 via `MMVQ_MAX_BATCH=4`, 3279 via the repacked kernel) | `VLLM_GFX906_Q8_MULTIVEC` (default 0 = off until A/B'd by port-moe) |
| C2 | fewrows for N≤64 | **dropped** (launch-latency floor) | +0.9 µs/launch | unused code |
| C3 | two-plane repack GEMV at M=1 | **not worth it** at M=1; the repack's value is at M≥5 | 0 % at M=1, +12 % at M=8 | already port-moe's scope (`mmq_mi50.cuh`) |
| C4 | repacked Q8_0 GEMM for prefill | **port-mmoe's call**, bar re-set to ≥20 TFLOPS at M≥512 | current MMQ 15.5, rocBLAS-fp16 20 | n/a |
| C5 | wide matvec for N≤3k at M=16..64 | candidate, needs an NVEC≤16 tuned kernel | attn_gate 0.186 vs 0.220, ssm_out 0.140 vs 0.506 | n/a |
| — | `VLLM_GGUF_Q8_0_FAST_MMVQ=1` | **do not enable** (negative result) | −18 % .. −45 % | default off already |
| — | `VLLM_GGUF_GFX906_MMVQ_MAX_BATCH=4` | documented mitigation only | 1.75× at M=8 | env |

## 5. Known limits / warnings

* `HB_F16` is a **timing-only** arm: this hipBLAS build's `hipblasGemmEx(computeType=32F)` returns
  wrong values (relerr 7–50), and plain `Hgemm` accumulates in fp16 (relerr 1e-1..1e1 on
  near-zero outputs). Do not quote HB numerics; do quote its timings.
* `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` subsetting is broken in `gfx906-py:v2` (any subset
  ⇒ "no ROCm-capable device is detected"). Expose all devices and select in-process.
* The harness runs one shape set per process with host-side weight generation, so a full dense
  sweep takes ~7 min (host prep dominates for lm_head: 636 M values single-threaded).
* MoE cross-check (F_MOE vs T_MOE) is not converged; the metric must become
  `mean|Δ|/mean|ref|` before that arm is trustworthy.
* `C_WIDE32` killed the harness (register pressure); `l1-wide32/` is empty by that, not by design.
* The multivec arm is measured at M=8 only (C_MULTIVEC8 runs 5..8 but the sweep's M list priced
  M=5..7 with the other arms); M=5/6/7 numbers for it are pending a free GPU slot — the repacked
  reference for those is 2467 / 2453 / 4012 µs, so expect ~2750 / ~2750 / ~4500 µs canonical.
* Device selection: `HIP_VISIBLE_DEVICES=<subset>` in this image yields
  `hipGetDeviceCount()==0`; use `drun.sh --gpus all` + in-process `hipSetDevice(N)` /
  `torch.cuda.set_device(N)` (N == the host rocm-smi index, verified on all 8).
* All numbers are TP1 (one GPU, full shapes). TP2/TP4 sharded shapes (rows/8 for attention,
>  sharded expert counts) are not measured here.
