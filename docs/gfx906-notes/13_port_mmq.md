# 13 — Port: Q8_0 repacked-weight prefill GEMM (`mmq_gemm_q8_0_repacked`)

**Status: LANDED behind `VLLM_GFX906_Q8_REPACK_MMQ=1` (default off), dense path
only, measured +34…+55 % on the dense Q8_0 prefill aggregate (M = 2048…16384:
+34…+41 %), +1.7–2.6× on the best shape classes, no per-shape regression (short-K
shapes are dispatched to the canonical kernel), and the kernel output is
**bitwise identical** to the canonical Q8_0 MMQ on every tested shape.** MoE
experts are **not** wired yet (see §8).

Why default off: an in-tree experiment must not be able to break the shared
engine, and this one needs an extra resident copy of the dense Q8_0 weights and
a rebuilt extension before it can engage. Turn it on with
`VLLM_GFX906_Q8_REPACK_MMQ=1`; the startup witness says which arm is live.

Task: gap-analysis rank 1 (T1.1-GEMM). Base `ttdxq/gfx906-vllm` `gfx906/main`
@ `2d34adc8c` (commit `e02e69dc21` on `gfx906-opt` is the current tip).
Fork reference: llama.cpp `gfx906-opt` `9e8fd6141`, `gfx906-repack/*`.

---

## 1. What was missing and what this adds

The base already ran llama.cpp's dp4a MMQ **on the canonical `block_q8_0`
layout**: 34 B per 32 values, the f16 scale adjacent to the payload, and a
128-row × 64-token tile read straight out of the 34 B stride. Two things the
fork measures as worth a lot were absent:

1. **Row de-aliasing.** With a 34 B (or `ne0`-byte) row stride, every row of the
   matrix starts at the same offset modulo the memory-channel interleave, so a
   wide GEMM walks the channels unevenly.
2. **A separate f16 scale plane.** With per-block interleaved scales, the scale
   of `(row, block)` is `34·(row·n_blocks + block) + 0`, i.e. it shares a cache
   line with the payload it scales.

This port adds both, plus the fork's 64 × 128 × 128 dp4a tile, and dispatches to
it above measured token/K thresholds.

## 2. Weight layout (bit-exact byte permutation, no requantisation)

For a Q8_0 matrix with `ne0 = K` columns (values) and `ne1 = N` rows:

```
n_blocks   = K / 32
qs_stride  = K + (16 if K % 128 == 0 else 0)      # de-alias bump, keeps uint4 alignment
row_bytes  = qs_stride + n_blocks * 2

qs plane   : [ne1 * qs_stride]            row r at r*qs_stride, block b at +b*32,
                                          the 32 int8 values verbatim, same order.
                                          Padding bytes zero.
d plane    : [ne1 * n_blocks * 2]         f16 scale of (r, b) at (r*n_blocks + b)*2,
                                          starting at offset ne1 * qs_stride.
total      : ne1 * row_bytes              (canonical: ne1 * n_blocks * 34)
```

An expert tensor is **one such self-contained block per expert**, concatenated:
the scale-plane offset of a block depends on that block's own row count, so a
flat row-major interpretation of `[experts, rows, …]` is *wrong* (a unit test
caught exactly this). The kernel therefore walks experts with a constant
`expert_stride = rows * row_bytes`.

Size cost, measured (`tests/gfx906/test_q8_0_repack.py --report`):
+0.147 % at K=10240, +0.588 % at K=2560, +2.353 % at K=640.

Repack implementation: **`gguf_q8_0_repack.py`** is the reference (host, torch,
two `as_strided` copies, no temporaries) and **`ggml_repack_q8_0_two_plane`**
(`csrc/quantization/gguf/gguf_kernel.cu`) is the production path — one thread per
32-value sub-block, run once per tensor at load time on the GPU. Load cost for
the whole model is ~2× the dense Q8_0 bytes (4.07 GB) divided by HBM bandwidth,
i.e. tens of milliseconds, plus one extra resident copy of the dense weights
(4.07 GB model-wide; 2.0 GB/GPU at TP2, 0.51 GB/GPU at TP8). The canonical
tensor is kept for decode/MMVQ, which is why the copy is not free.

**In-engine size cost, measured on the final config (`tp8repack`, 2026-12-15 05:05–05:12, TP8,
`FINAL_ENV` + `VLLM_GFX906_Q8_REPACK_MMQ=1`; `notes/29` §Q round-3 addendum):**
`Model loading took 20.95 GiB` vs `20.31 GiB` without the flag → **+0.64 GiB/rank** (≈ +5.1 GiB
model-wide), and `GPU KV cache size: 539,812` vs `589,491` tokens → **−49,679 tokens (−8.43 %)**,
max concurrency 2.25× → **2.06×** at 262,144 (still > 2×: two concurrent full-262k streams still
fit). The copy is therefore resident in VRAM alongside the canonical layout, exactly as predicted
above; the 0.51 GB/GPU (TP8) estimate is ~35 % low (measured 0.64 GiB ≈ 0.69 GB/rank —
allocator/alignment and non-sharded tensors). **The brief's "no VRAM cost" premise is wrong — no
zero-VRAM claim holds.** The e2e trade is prefill_4096 +4.29 %, TTFT@4096 −80 ms, P1 +4.03 %,
TTFT@512 −14 ms for KV −8.4 %; c1/c8 unchanged. `tests/gfx906/test_q8_0_repack.py --report`
(CPU-only, re-run 05:1x): 0 mismatches, every shape round-trips bit-exact; packed-vs-canonical
**byte** overhead +0.147 % (K=10240) / +0.245 % (K=6144) / +0.735 % (K=2048) / +1.176 % (K=1280) /
+2.353 % (K=640) — that is the header/alignment delta of the layout, not the engine cost; the
engine cost is the duplicate resident two-plane payload.

## 3. Kernel

`csrc/quantization/gguf/mmq_mi50.cuh`, `mul_mat_q8_0_repacked<scalar_t,
row_on_x>`:

| property | value |
|---|---|
| tile | 64 weight rows × 128 tokens × 128 K values (4 sub-blocks) |
| threads | 256 = 64 along tokens (`tx`) × 4 along rows (`ty`); 16 rows × 2 token columns per thread, 32 f32 accumulators |
| inner product | 8 × `__dp4a`, lo/hi word interleaved (`wlo.x·x0, whi.x·x4, …`) so the single `d·dx` factor matches stock `MMQ_DP4A_TXS_Q8_0` |
| LDS | 8 KiB weight payload + 0.5 KiB weight scales + 18 KiB staged activations + 2.5 KiB activation scales = 29.6 KiB ⇒ 2 blocks/CU (`__launch_bounds__(256, 2)`) |
| pipeline | double-buffered: `store_stage → sync → prefetch(next) → compute → sync` |
| activations | the tree's existing `block_q8_1` rows (36 B/32 values, `padded/32` blocks per token), i.e. **no second activation quantiser was written** |
| epilogue | `y[token*N + row]`, one lane owns 16 consecutive rows of a token column |

Two deviations from the fork, both measured:

* **Grid order — row tiles on `blockIdx.x`** (the fork puts token tiles there).
  This is the single largest effect after the layout itself: on
  `attn_qkv 2560×2560 M=4096`, row-on-x gives 23.23 TFLOPS and token-on-x
  11.64 TFLOPS (**2.0×**). With row tiles on x, consecutive blocks share one
  activation tile (460 KiB, L2-resident) and stream weights once per token tile;
  with token tiles on x the concurrent blocks span the whole activation set
  (11.8 MiB > 4 MiB L2) and re-read it from HBM. Total HBM traffic differs by
  2× in the same direction, so this is not a scheduling curiosity.
* The activation buffer is the tree's `block_q8_1` (f16 scale) rather than the
  fork's 144 B `block_q8_1_mmq` (4 × f32 scales + 128 contiguous values). The
  `qs` payload of a `block_q8_1` is 4-byte aligned, so the 16 B payload chunks
  are fetched as eight dwords instead of two `uint4`s. Not free, but the kernel
  is dp4a-issue-bound, not load-bound: at 24.56 TFLOPS it is at 47 % of the
  51.8 TOPS dot4 roofline, and the activation reads are 2 uint4-equivalents per
  128-value stage per thread. Writing the 144 B quantiser is the next lever if
  the roofline number needs to go higher (§8).

## 4. Dispatch

Two layers, deliberately: **Python picks the tensor**, **C++ picks the kernel**.

* `gguf.py::_gfx906_q8_repacked_swap` runs at the MMQ call site only (not on the
  MMVQ, dequant or unquantized paths) and returns the two-plane copy when
  `K >= VLLM_GFX906_Q8_REPACK_MIN_K` (default 1024, measured) — the branch that
  guards it is already the "too big for a mat-vec" one, so decode never sees it.
* `ggml_mul_mat_a8` then decides on registration alone: a registered pointer
  always takes the repacked kernel, because a packed row is not readable as
  canonical blocks and a heuristic rejection would silently miscompute. This is
  the invariant that an earlier revision violated (it kept the K/M thresholds in
  C++), and a test now pins it.


C++ (`ggml_mul_mat_a8`), so no Python branch is on the hot path and e2e A/B
needs no rebuild:

```
python:  use the packed tensor  ⇔  VLLM_GFX906_Q8_REPACK_MMQ != "0"   (default OFF)
                                ∧  the layer has a packed copy
                                ∧  K >= VLLM_GFX906_Q8_REPACK_MIN_K   (default 1024)
                                ∧  the call is the MMQ one (x.shape[0] > mmvq_safe)
c++:     use the repacked kernel ⇔  type == Q8_0
                                ∧  W.data_ptr() is registered
                                ∧  registered (K, N) == the call's (col, row)
```

The `K >= 1024` threshold is measured, not guessed: the kernel's pipeline has two
`__syncthreads` per 128 K-values, so short-K shapes lose (K=320: −51 %, K=640:
−8 %) while every K ≥ 1024 wins (§6). Shapes below the threshold fall back to the
canonical kernel, so the dispatch has **no per-shape regression**.

Witness (one line, once per process):
`gfx906 Q8_0 prefill GEMM: two-plane repacked layout + 64x128 dp4a tile (dense; decode keeps the canonical layout). Kill switch VLLM_GFX906_Q8_REPACK_MMQ=0.`

## 5. Correctness evidence

All of it is in the repository as tests, not ad-hoc scripts:

1. **Repack is a bit-exact permutation** — `tests/gfx906/test_q8_0_repack.py`
   (38 cases, host only, no GPU): round-trip byte equality for 7 real column
   widths × 4 row counts, the two planes checked against the canonical blocks
   directly, zeroed padding, and per-expert self-containment.
2. **The GPU repack equals the host reference byte for byte** —
   `tests/gfx906/test_q8_0_repack_mmq.py::test_repacked_gemm_matches_canonical_and_dequant`
   asserts `torch.equal(packed.cpu(), repack_q8_0_weight(qw.cpu(), k))` for every
   shape.
3. **The kernel is bitwise identical to the canonical MMQ.** Same int8 dots,
   same `d·dx` order, same fp32 accumulation order over K: `max|Δ| = 0.0` on all
   14 shapes (the six mission shapes, both TP halves, three edge shapes, and the
   lm_head). Consequences: the port cannot move a token or a logprob, no
   PPL/logprob gate is needed, and a batch-invariance comparison against the
   canonical path is an exact test rather than a tolerance.
4. **The kernel matches an fp64 CPU reference** on the six mission shapes plus
   both TP-sharded halves, sampled on a sub-tile that straddles the 64-row and
   128-token tile boundaries (`kernels/mmq_repack/standalone`, `verify` mode,
   fp16 out): max relative error **1.7e-6 … 5.8e-5**, no NaN. The canonical MMQ
   arm gives the same figure against the same reference, so the reference is not
   the weak link.
5. **Against dequantised weights × quantised activations** (the honest
   reference for a dp4a kernel — an exact-input reference measures the
   per-32-value activation quantisation, ~5e-3, which every Q8_0 dp4a kernel has):
   max 4.9e-4…1.4e-3, rms 3.5e-4, no NaN, all 14 shapes
   (`tests/gfx906/test_q8_0_repack_mmq.py`, 14/14 pass).

## 6. Performance (the evidence that decides)

One MI50, exclusive, interleaved A/B (both arms through
`torch.ops._C.ggml_mul_mat_a8`, same activation quantiser, fp16 out), 3–5 reps,
minimum reported. `roof%` = TFLOPS / 51.8 TOPS dot4.

### 6.1 The six mission shapes (`kernels/mmq_repack/standalone`, 5 reps)

| shape (N × K) | M | canonical µs / TF / roof% | repacked µs / TF / roof% | gain |
|---|---|---|---|---|
| 6144 × 2560 | 512 | 959.9 / 16.78 / 32.4 | 915.0 / 17.60 / 34.0 | **+4.9 %** |
| 2560 × 6144 | 512 | 1029.9 / 15.64 / 30.2 | 791.6 / 20.35 / 39.3 | **+30.1 %** |
| 1280 × 2560 | 2048 | 775.5 / 17.31 / 33.4 | 642.0 / 20.90 / 40.4 | **+20.8 %** |
| 2560 × 640 | 2048 | 393.7 / 17.04 / 32.9 | 518.9 / 12.93 / 25.0 | −24.1 % → **falls back** |
| 248320 × 2560 | 512 | 36620.8 / 17.78 / 34.3 | 33342.9 / 19.52 / 37.7 | **+9.8 %** |
| 2560 × 2560 | 4096 | 2805.9 / 19.13 / 36.9 | 2313.6 / 23.21 / 44.8 | **+21.3 %** |
| total | | 42.59 ms / 17.78 TF | 38.52 ms / 19.65 TF | **+10.5 %** |

### 6.2 Prefill-equivalent aggregate over the model's real GEMM list

13 distinct dense Q8_0 GEMM shapes, count-weighted from the checkpoint's own
tensor headers (`kernels/mmq_repack/model_shapes.py`; 37 + 48 + 12 + … calls per
token chunk, 7.66 GFLOP/token, lm_head capped at M=512 because vLLM only
projects the sampled positions). `chosen` applies the production `K >= 1024`
rule.

| M | canonical | with repacked dispatch | gain | canonical TF | repacked TF |
|---|---|---|---|---|---|
| 512 | 490.8 ms | 316.7 ms | **+55.0 %** | 7.99 | 12.38 |
| 2048 | 1035.9 ms | 771.8 ms | **+34.2 %** | 13.26 | 17.79 |
| 4096 | 1948.4 ms | 1422.8 ms | **+36.9 %** | 13.76 | 18.84 |
| 16384 | 7308.6 ms | 5198.7 ms | **+40.6 %** | 14.41 | 20.25 |

Per-shape highlights at M=4096 (`results/kernel/mmq/2026-12-13/agg_M4096.csv`):
`6144×2560 ×48` 17.62 → **24.56** TF (+39 %), `10240×320 ×97` 8.36 → **21.59** TF
(+158 %), `2560×48 ×36` 2.44 → 6.19 TF, lm_head 16.20 → 19.38 TF. The two shapes
that lose (`320×10240`, `640×2560`) fall back to canonical and cost nothing.

### 6.2b Confirmation through the real call path

`kernels/mmq_repack/bench_mmq.py --ms 4096`, both arms through
`torch.ops._C.ggml_mul_mat_a8` with per-call torch overhead included, 2 reps:
canonical 2488.2 ms (12.61 TF) → repacked 1945.1 ms (16.13 TF) = **+27.9 %**. The
run was noise-limited (per-shape spreads up to 31 %, both arms ~28 % below the
exclusive standalone throughput) and it is a lower bound; it also shows the
short-K fallback working (`in=320 out=10240`: 2216.0 vs 2212.9 µs). Numbers of
record are the exclusive standalone ones above; this is the evidence that the
gain survives the real dispatch and allocation path.

### 6.3 What this means end to end

The aggregate above covers the **dense** Q8_0 GEMMs only: 7.66 GFLOP/token, i.e.
**61.9 %** of the model's Q8_0 GEMM FLOPs (the routed experts are the other
4.72 GFLOP/token and still run the canonical layout, §8). So the modelled
end-to-end prefill-GEMM effect is

    +34…+41 % on 62 % of the Q8_0 GEMM time  ≈  +21…+25 % on Q8_0 prefill GEMMs

with attention/GDN/conv/HC kernels unchanged. That is 3–5 s saved per 128 k
prefill at the fork's pp4096 rate. It also clears the success bar that the
kernel sweep set (`> 16 TFLOPS at M ≥ 512`): 18.8–20.3 TFLOPS aggregate, and
24.6 TFLOPS on the best class.

For calibration, the fork measured +34 % pp4096 for the same mechanism in
llama.cpp; the transfer is at least as good here even though the base's baseline
MMQ was already stronger (15–19 TFLOPS vs llama.cpp's generic path).

## 7. Exact commands

```bash
# build (from the workspace root; the flock serialises builds with other agents)
./infra/drun.sh --gpus none -- bash -c 'cd .../gfx906-vllm && \
  flock -w 7200 .../scratch/build.lock bash -c "export VLLM_TARGET_DEVICE=rocm \
  PYTORCH_ROCM_ARCH=gfx906 CMAKE_HIP_ARCHITECTURES=gfx906 MAX_JOBS=28 \
  CMAKE_BUILD_PARALLEL_LEVEL=28 CMAKE_PREFIX_PATH=.../infra/cmake/hipfile-prefix; \
  python setup.py build_ext --inplace"'                      # log: logs/port_mmq_build.log

# repack bit-exactness (host, no GPU)
./infra/drun.sh --gpus none -- bash -c 'cd .../gfx906-vllm && HSA_TOOLS_LIB=1 \
  /opt/venv/bin/python -m pytest tests/gfx906/test_q8_0_repack.py -q --noconftest'

# kernel correctness vs fp64 reference + canonical MMQ (one GPU)
./infra/drun.sh --gpus 1 -- bash -c 'cd .../gfx906-vllm && HSA_TOOLS_LIB=1 \
  /opt/venv/bin/python -m pytest tests/gfx906/test_q8_0_repack_mmq.py -q --noconftest -s'

# standalone A/B, no torch, no vLLM build needed
cd kernels/mmq_repack/standalone && hipcc -O3 -std=c++20 --offload-arch=gfx906 \
  -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DCUDA_HAS_FP16=1 \
  -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -DTORCH_HIP_VERSION=714 \
  -U__HIP_NO_HALF_CONVERSIONS__ -U__HIP_NO_HALF_OPERATORS__ \
  -I.../gfx906-vllm/csrc/quantization/gguf -o mmq_repack_bench mmq_repack_bench.cu
./mmq_repack_bench verify              # correctness
./mmq_repack_bench bench 5             # the six mission shapes
./mmq_repack_bench agg shapes.txt 4096 3 1024   # model aggregate
MMQ_TOKX=1 ./mmq_repack_bench bench 5 5         # grid-order A/B
```

## 8. Rollback and what to do next

**Rollback**: `VLLM_GFX906_Q8_REPACK_MMQ=0` — no repack happens, no pointer is
registered, every GEMM stays on the canonical kernel; no rebuild, no code path
change. Tuning without a rebuild: `VLLM_GFX906_Q8_REPACK_MIN_TOKENS` (default 1)
and `VLLM_GFX906_Q8_REPACK_MIN_K` (default 1024). Reverting the commits removes
the feature entirely: new files `mmq_mi50.cuh`, `gguf_q8_0_repack.py`,
`tests/gfx906/test_q8_0_repack*.py`; edits to `gguf_kernel.cu` (one include, a
self-contained registry/op block before `ggml_mul_mat_a8`, and the early-out in
`ggml_mul_mat_a8`), `ops.h` + `torch_bindings.cpp` (2 lines each), `gguf.py`
(one env flag, one method, one call site).

**Next, in value order**:

1. **MoE experts (the other 38 % of Q8_0 prefill FLOPs).** The layout and
   `expert_stride` are already implemented and unit-tested
   (`repack_q8_0_experts`, `ggml_repack_q8_0_two_plane` on a 3-D tensor); what is
   missing is (a) calling the repack from `GGUFMoEMethod` and (b) a grouped-GEMM
   entry (`repack_tile_off` + `tile_meta` in the fork) in `ggml_moe_a8`. Expect
   ~+0.6 × the dense gain on the aggregate. The MoE tile wants 32-wide waves
   (`CW=32`) because at M=4096 an expert holds ~80 tokens, not 128.
2. **The M=16…64 hole** (MTP/spec-decode): the 128-token tile wastes 7/8 of its
   work below M=128 and MMQ is 0.5× rocBLAS there. A `CW=32/TN=1` instantiation
   of the same kernel is a template change plus one dispatch arm; the fork's own
   ladder switches at 8/12 tokens, so the deliverable is M ∈ [12, 64].
3. **K < 1024** (2 of 13 shapes, 5 % of dense FLOPs, 10 % of the time): pad the
   K dimension to a multiple of 128 in the repack with zero scales, which makes
   `full_k` always true and removes the bounds-tested path, then re-measure the
   threshold. Would recover the `320×10240` shape that currently falls back.
4. **The 144 B `block_q8_1_mmq` activation layout** (4 × f32 scales + 128
   contiguous values, 16 B aligned): removes 8 dword loads per staged sub-block
   and the f16→f32 scale conversion. Worth ~5–10 % at 47 % of roofline if the
   kernel is really load-issue-limited; measure before keeping.
5. Revisit `TN_`/`NRL` (currently 2/4) and a 128-row × 128-token tile now that
   the grid order is known to matter — the base's own tile is 128 rows.
