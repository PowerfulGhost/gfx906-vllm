# 02 — gfx906 optimizations in the llama.cpp fork: implementation-grade catalogue

**Source of truth**: `/home/powerfulghost/qwen38-flash-next/llama.cpp`, branch `gfx906-opt`, HEAD `9e8fd6141`
(a merge of `opt/tp2pp4-main`; the tree contains every technique below).
Merge-base vs `upstream/master`: `c7fc5094179bf8a9c73c18593db714f8da41a402` ("opencl: add F32-to-I32 ARGMAX").
Fork-only delta: **110 commits, 51 files, +11950 / −164 lines**.

Everything below was read from the tree at that commit; numbers are quoted verbatim from the commit
messages and are collected with their exact conditions in [`02_measured_baseline.md`](02_measured_baseline.md).
Where I am inferring rather than quoting, the text says **"inferred"**.

---

## 0. Index and verdict summary

Layer codes: **(a)** weight-load/repack, **(b)** GEMM/GEMV, **(c)** attention/indexer, **(d)** elementwise/fusion,
**(e)** communication, **(f)** scheduling, **(g)** diagnostics.

| ID | Name | Layer | Model part | Fork's headline number | Files | vLLM value |
|---|---|---|---|---|---|---|
| **T1.1** | Repacked Q8_0 (also Q4_K/Q5_1/Q5_K/Q6_K/Q4_K/IQ4_NL/MXFP4) weight layout + dp4a GEMV/GEMM | a+b | all Q8_0 matmuls (dense FFN, MoE experts, attn/GDN projections, lm_head) | pp512 337.2→451.3, pp2048 850.3→1161.6, pp4096 1092.1→1468.4 (+34%), tg128 34.50→35.26 | `gfx906-repack/*` (8 files, ~4.4 kloc) | **HIGH** |
| **T1.2** | Parallel host repack (16 threads) | a | load time only | load 51 s → 23 s | `repack-common.cu` | MED (load-time only) |
| **T1.3** | Fused up/gate GLU mat-vec (dense + MoE), dual accumulator | b+d | dense FFN, MoE expert FFN | tg128 39.48/39.53 → 40.44/40.05 (+2.4–2.6%) | `repack-kernels.cuh` | MED (vLLM already stacks w1/w3) |
| **T1.4** | `q8_multi`: 1–3 dense matvecs sharing one activation → 1 launch | b+f | q/k/v, gate/up, ssm out | tg128 +1.0% (→ +0.5% after the liveness fix) | `mul-mat-multi.cu` | MED |
| **T1.5** | q8_1 activation cache (graph-wide, range-invalidated) | a+b | every repacked GEMM | no isolated number; part of T1 group | `repack-common.cuh`, `ggml-cuda.cu` | MED |
| **T1.6** | Q8_0 c=1 shape→mapping ladder (default `g`: 1 wave/row) | b | every Q8_0 GEMV | tg128 39.08/39.00/38.95 → 39.50/39.49/39.51/39.49 (+1.3–1.4%) | `mul-mat.cu` | **HIGH** (cheapest part of T1) |
| **T1.7** | MoE down matvec + weighted expert reduce in one launch | b+d | MoE expert FFN down | OFF 42.820 → ON 43.426 = **+1.41%** (first verdict "neutral" was retracted) | `mul-mat-id.cu` | LOW (vLLM `fused_experts` already does it) |
| **T2** | Custom PCIe-friendly AllReduce (broadcast / two-shot / one-shot) | e | TP collectives | TP-mode tg128 29.385→30.658 (+4.33%); pp4096 1465.1→1775.8 (+21.2%) | `gfx906-tp-allreduce.{cu,cuh}` | **HIGH** (conclusions), MED (code) |
| **T3** | HC chain: ① hc_up_pre, ② hc_post_norm (+RMS+MUL) in one launch each | d | HC gated residual + shared-expert gate | tg128 ON 39.3108 vs OFF 36.6413 = **+7.29%** | `gfx906-hc-up-pre.cu`, `norm.cu` | **HIGH** |
| **T4** | GCN F32 mat-vec family (fewrows/rows/nc/grouped multi) | b | GDN β/α (2560×48), MoE router (2560×512), hc inject (10240×4) | tg128 39.918→42.881 (**+7.42%**) | `gfx906-f32.{cu,cuh}` | MED |
| **T5** | SIGMOID→MUL→ADD three-in-one | d | HC / shared-expert gate boundary | tg128 33.936→34.287 (+1.03%, at the noise boundary) | `unary.cu` | LOW |
| **T6** | Recurrent conv step: GET_ROWS+CONCAT+CPY+SSM_CONV+SILU in one launch | d+f | GDN short conv | tg128 43.03→44.02 (+2.3%), −108 launches/token | `ssm-conv.cu` | MED |
| **T7** | GDN recurrent-state gather elision (read cache rows through the ids) | d+f | GDN state | tg128 44.025→44.845 (+1.86%), −36 kernels/token, −0.54 ms/token | `gated_delta_net.{cu,cuh}` | MED |
| **T8** | Wide-router top-k by rank instead of serial argmax butterflies | b+f | MoE top-k | tg128 44.735→45.29 (+1.24%), kernel 0.979→0.667 ms/token (−31.9%) | `topk-moe.cu` | MED-HIGH |
| **T9** | 2–8 adjacent elementwise nodes → 1 launch | d+f | all elementwise | tg128 +1.23% mean over 14 arms/side; 151.5 launches saved/token | `binbcast.cu` | LOW-MED |
| **T10** | QSA/ldxtk: streamed per-chunk top-k instead of the [n_pool, n_tokens] score matrix | c+f | QSA indexer | throughput neutral (288→289 t/s); re-reserve 16→3; reserve 112.4→24.2 GB/card | `lightning-indexer.cu`, `qwen4exp.cpp`, `ggml.c` | LOW-MED |
| **T11** | Sparse attention gather inside the FA tile kernel | c | QSA attention | tg128 @d65532 34.458→38.706 (**+12.33%**), @d32768 +7.09% | `fattn-tile.cuh`, `fattn.cu` | **HIGH** |
| **T13** | Mixed TP×PP (one Meta device per stage), big-message AR → custom, even FFN splits | e+f | deployment shape + comms | pp4096 1515.978→1768.814 (+16.68%), 128k decode 36.282→37.788 (+4.15%) | `ggml-backend-meta.cpp`, `ggml-cuda.cu`, `llama-model.cpp` | **HIGH** (as a config/AR finding) |
| **T14** | Indexer pool table read in place (strided) instead of gathering it | c+f | QSA indexer | tg128 @d131072 36.298→37.384 (+2.99%) | `llama-memory-hybrid-idx.*`, `qwen4exp.cpp` | MED-LOW (opt-in: md5 differs) |
| **T15** | Indexer decode kernel: 1 pool key per warp | c+b | QSA indexer decode | 128k decode PP8 +2.21%, TP2×PP4 **+10.73%**; VGPR 64→28, scratch 144 B→0 | `lightning-indexer.cu` | MED-HIGH |
| **T16** | Per-iteration prompt-token budget + rotating slot order | f | server scheduler | c=8×128k burst 0.539→1.185 t/s (2.20×), wall −54.5% | `server-context.cpp` | LOW (vLLM already has `max_num_batched_tokens`) |
| **E16.6/E16.6b** | furnace-exact dense-Q8_0 shape kernels (flat/seg/splitk/rowu) | b | dense Q8_0 | "+3.2%" — **RETRACTED**, shipped as dead code, then dropped | (removed) | none |
| **E16.3a** | GLU q8 emit (write the down-projection's q8_1 from the fused GLU) | a+d | MoE FFN | neutral; dropped | (removed) | none |

Old→new numbering (from the merge messages): T1 = old T1+T19+T2+T8+T9+T13+T14; T2 = old T3; T3 = old T12
(+old T3's ③ dropped); T4 = old T10; T5 = old T11; T6 = old T15; T7 = old T16; T8 = old T18; T9 = old T20;
T10 = old T23 (+T22 diagnostics); T11 = T11; T13/T14/T15/T16 are new.

**Not covered by any technique**: the 51 B n-gram embedding table (20 M rows) is only a `GET_ROWS`; no fork
change touches it. `lm_head` *is* covered by T1 (248320×2560 Q8_0 → repacked GEMV/GEMM).

---

## 1. T1.1 — Repacked Q8_0 weight layout + dp4a matvec/GEMM kernels  ← the foundation

**Commits**: `831239776` (repack), `c03e579e2` (fusion default-on), `eec26c546`/`740df6643` (retracted ladder),
`8dc0bb504` (ladder dropped), merge `dac598fff`.
**Files**: `ggml/src/ggml-cuda/gfx906-repack/{repack.cuh,repack-common.cuh,repack-kernels.cuh,repack-common.cu,
buffer.cu,mul-mat.cu,mul-mat-id.cu,mul-mat-multi.cu,README.md}`. Sources collected by
`file(GLOB "gfx906-repack/*.cu" "gfx906-repack/*.cuh")` in **both** `ggml-cuda/CMakeLists.txt` and
`ggml-hip/CMakeLists.txt`.
**Kernel entry points**: `mul_mat_vec_q8_0_repacked<ROWS,NWAVES,HAS_IDS,LANES,HAS_FUSION>`,
`mul_mat_vec_rp<WT,ROWS,NWAVES,HAS_IDS,LANES,HAS_FUSION>` (generic over the trait table),
`mul_mat_vec_repacked_nc<ROWS,NWAVES,NCOLS,RPL,LANES,WT>`, `mul_mat_vec_repacked_id1<ROWS,NWAVES,NCOLS,WT>`,
`mmq_gemm_repacked_impl<WT,HAS_IDS,CW,TN_,NRL>` (+ `mmq_gemm_repacked` = CW 64, `mmq_gemm_repacked_w32` = CW 32),
`repack_tile_off<BN>`, `repack_tile_meta`, `mul_mat_vec_repacked_down_reduce<R,WT>`.
Host: `ggml_cuda_mul_mat_repacked()`, `ggml_cuda_mul_mat_id_repacked()`,
`ggml_cuda_mul_mat_vec_repacked_fused()`, `ggml_cuda_mul_mat_id_vec_repacked_fused()`,
`ggml_cuda_mul_mat_id_repacked_down_reduce()`, `ggml_cuda_mul_mat_repacked_multi()`.

### 1.1.1 What it changes mechanically

Weights never stay in the canonical `block_q8_0` array (`{half d; int8 qs[32]}` = 34 B/block). At upload they
are converted — **on the host**, before the pinned H2D — into a **two-plane, row-de-aliased** layout:

```
For a Q8_0 matrix with ne0 columns and ne1 rows, n_blocks = ne0/32:

  qs_stride (bytes) = ne0, plus 16 if (ne0 % 128 == 0)      // repack_qs_stride()

  plane 0 (qs) : [ne1 * qs_stride bytes]
                 row r at offset r*qs_stride; block b of that row at +b*32,
                 holding the SAME 32 int8 values as block_q8_0.qs, verbatim,
                 in the SAME order. Padding bytes (from the +16 bump) are zero.
  plane 1 (d)  : [ne1 * n_blocks * 2 bytes] at offset ne1*qs_stride
                 f16 scale of (row r, block b) at (r*n_blocks + b)*2.

  total = ne1 * (qs_stride + n_blocks*2)                  // repack_gcn_nbytes()
```

*Why*: (i) the scale plane keeps a row's scales **adjacent** because the narrow matvec holds several rows per
lane and reads their scales together; (ii) `+16` only when `ne0 % 128 == 0` breaks the "every row starts on the
same HBM channel" aliasing that the canonical 34 B stride also suffers from, while keeping `uint4` (16 B)
alignment; the comment records that the earlier "pad by a sub-block" rule cost more and only fired on
power-of-two `n_sub` (so it missed e.g. `ne0 = 5120`).

`repack_q8_0_host()` writes it as: zero-fill the whole buffer, then for each row, `memcpy` each block's 32 qs
bytes to `dst + row*qs_stride + blk*32` and its `d` to `dst + qs_len + (row*n_blocks+blk)*2`. **This is a pure
byte permutation — no requantisation, no scale change.** A repacked tensor is read-only: `get_tensor` is
`nullptr`, "weights are write-once".

Multi-expert (MoE) tensors (`ne2 > 1`) are `ne2` concatenated copies of the above; the per-expert stride is
`repack_gcn_nbytes(type, ne0, ne1)`, passed to the kernels as `expert_stride`.

**Views are not valid in repacked layout** (the scale-plane offset depends on the *full* `ne1`), so every
unique expert slice is re-packed once into a persistent `cudaMalloc`'d buffer keyed by
`(view->data, ne0, ne1, ne2)` (pool allocs are reused across graph evaluations and would break CUDA-graph
capture). See `repack_view_get_cached()`.

### 1.1.2 Activation layout

Two different activation quantisations, matching the two kernel families:

**a) Matvec / narrow-batch (≤ 8 tokens)** — plain `block_q8_1` rows (`{half2 ds{d,s}; int8 qs[32]}` = 36 B),
produced by upstream `quantize_row_q8_1_cuda(src0->type, …)` with
`ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING=512)`, so
`x_stride = ne10_padded/32` blocks per token and token `t`'s row starts at `xq + t*x_stride`.
The kernel treats one 32-value sub-block as **two 16-value halves** and reads half `h` as
`(const int*)xb->qs + h*4` (four int32 = 16 int8), so a `uint4` weight fetch of 16 bytes pairs with one half.
This half-block split is what the DPP reduction tree (`LANES` lanes) is built around.

**b) Tiled GEMM** — grouped MMQ layout via `quantize_mmq_q8_1_cuda` into `block_q8_1_mmq`
(144 B: `union {float d4[4]; half2 ds4[4]; half d2s6[8];}; int8 qs[128]`, `QK8_1_MMQ = 128`),
`n_groups = ne10_padded / 128` groups per token. The buffer is *reinterpreted* as
`block_q8_1_mmq_h { float d4[4]; int8 qs[QK8_1_MMQ]; }` so activation scales read as f32 with no
fp16→fp32 pass; three `static_assert`s pin size and field offsets. A `…_ds_h` variant reads the same 16 B
header as `half2 ds4[4]` for types whose epilogue needs the activation **sum** (affine quants: Q4_K/Q5_K/Q5_1).

### 1.1.3 The Q8_0 GEMV kernel (decode fast path)

`mul_mat_vec_q8_0_repacked<ROWS, NWAVES, HAS_IDS, LANES, HAS_FUSION>`:

- `NWARPS = NWAVES*64/LANES`, `WPR = NWARPS/ROWS` (warps that K-split one row). **Every production Q8_0
  instantiation of this kernel is `WPR == 1`** — the fork's own README: "current instantiations use WPR=1".
- `row = blockIdx.x*ROWS + warp_id/WPR`; `row >= ne1` rows are killed by masking the **scale** to 0
  (`rmask`), not by branching.
- Loop: `hb` walks `n_half = 2*n_blocks` half-blocks in strides of `LANES` (LANES=64 path) — two halves in
  flight per iteration for latency hiding, then a 2-iteration peeled tail.
- Per element: `dp4a(w.x, x0) → dp4a(w.y,x1) → …` over the four int32 words of the `uint4`, accumulated as
  `acc += dw*dx*(float)idot` where `dw`/`dx` are the f16 weight/activation scales. `LANES<64` variants use
  `mmvq_dp4a_u4()` (two independent accumulator chains, `a+b` at the end) instead of one serial chain.
- Reduction: `rp_warp_reduce_sum<LANES>` — on gfx906 a hand-written **DPP** tree
  (`quad_perm:[1,0,3,2]`, `quad_perm:[2,3,0,1]`, `row_ror:8`, `ds_swizzle_bswap SWAP,16`, and for 64 lanes one
  `__shfl_xor_sync(…,32,64)`), not `warp_reduce_sum`.
- `WPR > 1` would need a `s_part[ROWS][WPR]` LDS stage; it is currently unreachable in production and the fork
  explicitly flags it as a source of past corruption (see §12).

**Launch geometry, dense (from `mul-mat.cu`)** — this is T1.6, the "shape ladder":

| condition | kernel | grid | block |
|---|---|---|---|
| `ne11 == 1`, `ne00 > 1024`, mode `g` (**default**) | `<1,1,false>` (WPR=1) | `ne01` | **64** (1 wave) |
| `ne11 == 1`, `ne00 > 1024`, mode `f` and `ne01 ≥ 512` | `<1,1,false>` | `ne01` | 64 |
| `ne11 == 1`, `ne00 > 1024`, modes `f`/`o` otherwise | `<2,4,false>` | `(ne01+1)/2` | 256 |
| `ne11 == 1`, `ne00 ≤ 1024` (or mode `w`) | `<16,16,false>` legacy | `(ne01+15)/16` | 1024 |
| `ne11 == 1`, fused up/gate or bias-only | `<16,16,false,64,true>` | `(ne01+15)/16` | 1024 |
| `2 ≤ ne11 ≤ 8` | `mul_mat_vec_repacked_nc<…>` | see below | 64–512 |
| `9 ≤ ne11 < 128` | `mmq_gemm_repacked_w32<false,1,NRL*2>` | `(ne01+63)/64`, `(ne11+31)/32` | `(32,8)` = 256 |
| `ne11 ≥ 128` | `mmq_gemm_repacked<false,2,4>` | `(ne01+63)/64`, `(ne11+127)/128` | `(64,4)` = 256 |

The `<1,1>` mapping is a deliberate occupancy/scheduling trade: 64 threads per block, one wavefront per output
row, grid = `ne01` (so thousands of tiny blocks spread over the CUs) beats 16 rows per 1024-thread block on
every `ne00 > 1024` shape. Measured +1.3–1.4% tg128 and **bitwise identical** because WPR==1 leaves each row's
half-block partition unchanged.

MoE matvec (`mul-mat-id.cu`), `n_tokens == 1`:
`mul_mat_vec_q8_0_repacked<64,16,true,16>` — `ROWS=64`, `LANES=16`, 1024 threads, grid `((ne01+63)/64, n_assign)`,
`blockIdx.y` = flat assignment index, expert from `ids_src1[a]`, `wbase += e*expert_stride`,
`xq += (a % nchannels_y)*xs_id`. A specialized `mul_mat_vec_repacked_id1<ROWS,NWAVES,RPL,WT>` — instantiated
`<4,2,2>`, i.e. 4 rows per block, 2 waves (= 128 threads), 2 rows per lane, **one assignment per block**,
grid `((ne01+3)/4, n_assign)` — serves the 2–8-token MoE case: "Four rows per block, two waves. Five geometries
were measured at the verify widths and all landed within five percent; this was best." Expert lookup there is a
branchless `expert_bounds_search()` over `expert_bounds`.

### 1.1.4 The tiled GEMM

Tile: `BM = 64` output rows × `BN = CW*TN_` tokens (128 for CW=64, 32 for CW=32) × `BK = 4` sub-blocks
(=128 K values) deep. `NTHREADS = CW*NRL` (256), `NROW = BM/NRL = 16` rows per thread, accumulator
`acc[NROW][TN_]` = 32 f32 registers.

LDS (computed from the declarations, 64-wide instantiation): `sW_lo[64][4]` + `sW_hi[64][4]` `uint4`
= 4+4 KiB, `sWdh[4][64]` (uint16) = 512 B, `sXq[128]` of `sXq_row_q8 {uint4 q[4][2]; uint4 pad;}` = 18 KiB,
`sXd[128][5]` f32 = 2.5 KiB, `sCol[128]` = 512 B → **≈29.9 KiB/block** out of 64 KiB LDS per gfx906 CU, i.e.
2 blocks/CU; `__launch_bounds__(64*NRL, 2)` requests exactly that (and the build emits 5
`-Wpass-failed` occupancy warnings at `repack-kernels.cuh:946`, per the upstream-merge commit).

Data flow: **global → registers (prefetch) → LDS → registers → acc**. The K loop is software-pipelined and
double-buffered: `store_stage(); __syncthreads(); if (more) {prefetch next}; compute_stage(); __syncthreads();`
Two load paths: `full_*` (no bounds tests at all, taken when the whole `BM×BN×BK` tile is in range — the common
case) and `checked_*` (per-element bounds, also zeroes the payload and not just the scale, because MXFP4's
`e==0` decodes to 2⁻¹²⁷ rather than 0).

Inner product per (r, kk): 8 `dp4a` — `wlo.x·xq[0], whi.x·xq[4], wlo.y·xq[1], …` interleaved lo/hi so the two
halves are scaled by the same `d*dx` (Q8_0, matching stock `MMQ_DP4A_TXS_Q8_0`); MXFP4/Q6_K instead keep
**separate** lo and hi accumulators because stock scales them per 16-value half.

`repack_tile_off<BN>` (one thread!) prefix-sums `ceil(cnt_e/BN)` per expert into `tile_off[]` and writes
`tile_meta[t] = {expert, a_base}` so the GEMM's `blockIdx.y` decodes to `(expert, first assignment)` in O(1)
with no search. MoE dispatch chooses the 32-wide tile when `n_assign < 2*BN_ID*n_expert` (`BN_ID=128`).

### 1.1.5 Measured effect (quoted)

`831239776`, Qwen3.8-Flash-Next-UD-Q4_K_XL (103.7 GiB), 8×MI50 gfx906, `-sm layer -lm dio`,
`pp512/2048/4096 -n 128 -r 3`, control = same build with `--repack 0`:

```
  repack off            337.2 /  850.3 / 1092.1 / tg128 34.50
  + Q4_K  (44.6% bytes) 343.8 /  878.1 / 1122.0 / 34.63   (+2%)
  + Q5_1  (20.4%)       367.7 /  938.7 / 1198.9 / 35.55   (+9%)
  + Q8_0  ( 5.1%, 503 tensors) 451.3 / 1161.6 / 1468.4 / 35.26   (+34%)
```
"Adding this model's remaining types (IQ4_NL, Q5_K, 1.2 GiB) instead costs about 2% at pp2048/4096 …
so they stay out". "Under `-sm tensor` the repack stays inert (539.1/519.2 vs 538.9/517.7 with it off)" —
because the meta device did not expose extra buffer types; that was fixed later by `2f2fbfcde`.
Token consistency: "greedy 32-token generation is byte-identical with the repack on and off".

Group-level number (merge `dac598fff`, T1 as a whole, 8×MI50, `-lm mmap -n 128 -r 3 -ngl 99 -fa on
-ctk f16 -ctv f16 -sm layer`): `tg128 ON 36.316 vs OFF-KILL 34.849 = +4.21%`.

### 1.1.6 Portability → vLLM: **HIGH**

This is not an optimisation we can skip; it is the *only* way the Q8_0 weights run at all, since this vLLM
version has no GGUF/Q8_0 GEMM. Three separable pieces:

1. **Layout + host repack (a)** — pure Python/torch, no kernel needed. Mirror `repack_q8_0_host()` exactly:
   `qs` plane with `qs_stride = ne0 + (16 if ne0 % 128 == 0 else 0)`, then the f16 scale plane at
   `ne1*qs_stride` in `row*n_blocks + block` order. Do it in the **weight loader** for
   `vllm/models/qwen4_exp/amd/model.py` (or a new `vllm/model_executor/layers/quantization/gguf_q8_0_repacked.py`
   with a `create_weights`/`process_weights_after_loading` pair), storing the two planes as two `nn.Parameter`s
   or one flat `uint8` buffer plus an `int64` offset. Keep the de-alias bump — it is free and it is the
   difference between 8 and ~7 effective HBM channels on a stride-aliased read.
2. **GEMV/GEMM kernels (b)** — **must be HIP C++/torch custom op, not Triton.** The kernel's whole value is
   `v_dot4_i32_i8` (`dp4a`) plus a 64-lane DPP reduction tree; Triton on gfx906 will not emit `v_dot4` for a
   hand-rolled int8 dot and will not give us the `quad_perm`/`row_ror` tree. Plug in as
   `csrc/rocm/q8_0_repacked.cu` registered through `torch.ops._C` (the same pattern as `csrc/rocm/attention.cu`)
   and called from `_custom_ops.py`; dispatch shape→variant in Python (the ladder is 4 cases, easy to mirror).
   The dense GEMV (`<1,1>`, 64 threads, grid=ne01) is the one to port **first** — it is ~40 lines of device code
   and is the decode hot path for all 48 layers × ~10 GEMMs.
3. **Fusions (T1.3/T1.4/T1.7)** — mostly redundant in vLLM: `fused_moe` already stacks w1/w3 and already folds
   the expert-weighted reduction into the down GEMM, and QKV is already one GEMM. Port the **dense** up/gate GLU
   fusion only if the dense FFN is still two GEMMs after fusion passes.

Risk: **MED**. The layout is trivial to get right and easy to verify (a `max|Δ|` check against a dequantised
reference); the kernel is where the trap is — the fork burned four separate commits on exactly this
(`eec26c546`: "d-plane base must be `ne1*repack_qs_stride` with the +16 B de-alias bump — 'clean-looking' tg
numbers masked corruption"; `4cde92f81`: grid vs template semantics). Effort: layout 0.5 d, GEMV 3–5 d,
GEMM 5–8 d, numerics harness 1 d.

---

## 2. T1.2 — Parallel host repack

**Commit**: `e69a554e6`. **File**: `repack-common.cu` (`repack_parallel()`, `repack_host_threads()`).
**Mechanical**: the repack is a pure byte shuffle, so both the zero-fill and the per-row loop are split over
`std::thread` workers; MoE tensors split over experts (512 per tensor) rather than rows, dense over rows.
Threads from `GFX906_REPACK_THREADS` (default 16; `hardware_concurrency()` cap; 32 was not faster on the
32c/64t EPYC); `nthreads == 1` reproduces the serial path byte for byte.
**Measured**: "load 51 s → 23 s" — "that single-threaded byte shuffle is 41 s of the 51 s model load
(measured: `--repack 0` load = 9.9 s)"; "tg128 old vs new 45.063 vs 45.051 (−0.03%)"; also "Validation cost per
tg128 arm: 146 s (dio) / 62 s (mmap) → 34 s".
**vLLM**: **MED**, trivially portable — `ThreadPoolExecutor` or `torch.chunk` + `torch.cat` in the loader. Our
model is 191 GB, so a serial repack would be ~minutes; parallelise from the start. Effort 0.5 d, risk LOW.

---

## 3. T1.3 — Fused up/gate GLU mat-vec (dual accumulator)

**Commits**: `3defc1f1d`, `6fdbe794f` (opt-in), `c03e579e2` (default-on).
**Files**: `repack-kernels.cuh` (`HAS_FUSION` branch of `mul_mat_vec_q8_0_repacked`, `rp_mmv_fusion_epilogue`),
`mul-mat.cu` (`ggml_cuda_mul_mat_vec_repacked_fused`), `mul-mat-id.cu` (`…_id_vec_repacked_fused`).
**Mechanical**: one matvec kernel keeps **two accumulators** (`acc`, `acc_gate`) over the same quantised input
`xq` and two repacked weight rows (`w_row`, `w_row_gate` + their scale-plane rows), doubling only the
weight-side traffic. The epilogue (`rp_mmv_fusion_epilogue`) applies optional `x_bias`/`gate_bias`
(index = `row` dense, `expert*ne1 + row` MoE) and the GLU op (`SWIGLU`/`GEGLU`/`SWIGLU_OAI`; default `x*g`).
A runtime `use_gate = wbase_gate != nullptr` picks GLU vs bias-only inside the same instantiation, so
`{MM, ADD}` never dereferences a null gate. Instantiations: dense `<16,16,false,64,true>`, MoE
`<8,4,true,32,true>` (256 threads, 4 waves). MoE geometry note from the README: "A 1024-thread
workgroup is 16 waves, 4 per SIMD, which caps registers at 64 per lane … MoE mat-vec time per token is +3.5% at
`<64,16,16>` and −15.9% at `<8,4,32>`". With ids, "the gate base is advanced per routed expert alongside
`wbase`. Without that every assignment reads expert 0's gate weights."
**Measured** (`3defc1f1d`): `tg128 35.26 → 35.87 / 36.30 (+2..3%)`; pp512 450.7→451.6, pp2048 1160.7→1161.7,
pp4096 1467.2→1467.7 (prefill untouched, the fused path only exists at narrow widths).
`6fdbe794f` made it opt-in because "PPL at batch 1 … 4.2282 fused vs 4.2120 unfused (+0.38%, ±0.23)" and
"greedy output diverges (identical for ~150 characters, then one token flips)". `c03e579e2` re-flipped it
default-on after T12/T13: "palindrome tg128 ON 40.44/40.05 vs OFF 39.48/39.53 = +2.4~2.6%".
**Model part**: dense FFN (gate/up), MoE expert up/gate.
**vLLM**: **MED**, and mostly *already done* — `fused_moe` stacks `w1`/`w3` and vLLM's dense `MergedColumnParallelLinear`
computes gate+up in one GEMM. **The piece worth taking is the dual-accumulator epilogue into the repacked GEMV**:
if we keep gate/up as one merged GEMM there is nothing to gain. Port sketch: if we do adopt separate repacked
GEMV calls, merge them into the T1.1 kernel with an optional second weight pointer — Triton cannot express it
efficiently (two independent `dp4a` chains sharing one K-loop is exactly what a compiler will not do), so HIP
C++ again. Risk LOW, effort 1–2 d.

---

## 4. T1.4 — `q8_multi`: several dense matvecs, one launch

**Commits**: `eade2d1e9`, `bc22673f5` (liveness fix), `095b5eb64` (ITERS band fix).
**File**: `mul-mat-multi.cu` (`mul_mat_vec_q8_0_repacked_multi`, `mul_mat_vec_q8_0_repacked_multi_u<N>`).
**Mechanical**: `ggml_cuda_repack_multi_ok()` + a graph scan in `ggml-cuda.cu` collect **up to 3 dense
`MUL_MAT` nodes that share the same `src1` pointer and the same `ne00`** and serve them from one kernel launch
of `rows = start[2]+ne1[2]` blocks of 64 threads, where `blockIdx.x` is decoded to `(member t, row)` through a
3-entry `start[]`. Per row the arithmetic is **identical** to `mul_mat_vec_q8_0_repacked<16,1,false>` (one warp,
LANES=64, no fusion), so results stay bitwise equal. `mul_mat_vec_q8_0_repacked_multi_u<N>` is an unrolled
variant selected by member count (dispatch at lines 215–218).
Two bugs, both instructive:
* `bc22673f5` — the grouped kernel writes every member's output **at the head's node position**, extending each
  member's live range backwards; ggml's planner sizes buffers for the *unfused* schedule, so a non-adjacent
  member's output could already be reused → "answered 'The capital of France is' with `' payFEFEFEFEFEFE…'`" and
  "llama-perplexity -b 1 read 1943116 instead of ~4.21". Fix: only group graph-**adjacent** members
  (`idx == head_idx + n`). Consequence: "tg128 gain drops to ~+0.5% (noise-edge)" from the claimed +1.0%.
* `095b5eb64` — the ITERS ladder input was 2× oversized (`n_half = ne00/8` instead of `2*ne00/32 = ne00/16`),
  so lanes past the row end re-read out-of-range `xb->ds` garbage into `acc`. Post-fix tg128
  38.70/38.99/38.73/38.98 (mean 38.85) vs pre-fix 38.87/38.90 → neutral, "kept for the eliminated
  OOB-garbage accumulation hazard".
**Measured**: `tg128 +1.0%, prefill neutral, greedy outputs byte-identical` (pre-fix); ~+0.5% after.
**vLLM**: **MED**. The equivalent win in vLLM is "one launch for N GEMVs that share an activation". vLLM already
fuses QKV and gate/up into single GEMMs, so the remaining candidates are cross-module groups (e.g. GDN
`beta`+`alpha`, both `[2560 → 48]` off the same hidden state — exactly the fork's shape). If we port it:
a Python-level grouping in the model file + one custom op taking 2–3 weight/out pointers. Risk: the liveness
hazard is real — only group operations that are **adjacent in the graph and whose outputs are consumed
immediately**, or make the grouped op take an explicit CUDA stream order. Effort 2 d, risk MED.

---

## 5. T1.5 — q8_1 activation cache (graph-wide, range-invalidated)

**Commit**: `bf34dd713`. **Files**: `repack-common.cuh` (`repack_quantize_src1_q8_1` inline),
`ggml-cuda.cu` (`repack_xq` ring + `graph_gen++` + `q8x_invalidate`).
**Mechanical**: `ctx.repack_xq[REPACK_XQ_CACHE_N]` ring of `cudaMalloc`'d `block_q8_1` buffers.
`repack_quantize_src1_q8_1()` reuses an entry when **all** of: same `src1->data` pointer, same `graph_gen`,
same `bytes`, same `ne[]`, same `nb[1..3]`. Otherwise it takes the next ring slot, growing only **outside**
stream capture (inside capture it falls back to a pool allocation). Invalidated wholesale by bumping
`ctx.graph_gen` once per graph evaluation, plus a per-node range sweep (`q8x_invalidate(nodes[i+1..i+5])`) so a
node that writes into the backing range drops the entry. Disabled by `GFX906_XQ_CACHE_OFF`.
*Why it pays*: the same f32 activation feeds q/k/v (and gate/up, and the shared expert / router path), so the
same quantise is computed 2–4× per layer per token.
**Measured**: no isolated number — it is one of the 7 sub-techniques inside the T1 group (+4.21% total). A
related experiment that *was* isolated (`06ef0a25e`, now dropped) counted `quantize_q8_1` launches
**4073 → 3291 per 16-token profile** with the emit path on, and still measured tg128 neutral — which is the
important lesson: **under graph replay, removing a launch is worth ~nothing; the win must be kernel time or
memory traffic.** The cache's value is therefore the skipped quantise *work*, not the launch.
**vLLM**: **MED**. vLLM has no equivalent because it fuses QKV. Where it would pay for us: the GDN layers
(`in_proj` → 4 different consumers) and the MoE shared-expert path. Implement as a small
`torch.autograd`-free memo in the model file keyed by `(data_ptr, shape, version_counter)` — but **only**
across ops that provably cannot alias. Risk: silent stale-activation corruption (the whole `graph_gen` +
range-sweep machinery exists because of it). Effort 2 d, risk MED.

---

## 6. T1.6 — Q8_0 c=1 shape→mapping ladder

**Commits**: `08ec36f31` (P5), `4cde92f81` (grid fix), `eec26c546`/`740df6643` (E16.6, retracted), `8dc0bb504`
(ladder dropped). **File**: `mul-mat.cu`, the `GGML_TYPE_Q8_0` case of `ggml_cuda_mul_mat_repacked_slice`.
**Mechanical**: for `ne11 == 1` and `ne00 > 1024` the default mode `g` routes the GEMV to
`<1,1>` — **64 threads, one wavefront per output row, grid = ne01** — instead of the legacy
`<16,16>` (1024 threads, 16 rows/block). `GFX906_Q8_SHAPE_MMV=w` restores legacy, `=f`/`=o` select the
furnace-style `<2,4>` K-split mapping, `GFX906_Q8_SHAPE_ROWS` restricts the new mapping to one row count
(bisection aid), `GFX906_Q8_SHAPE_DEBUG=1` dumps the per-shape dispatch.
**Measured**: `tg128 39.50/39.49/39.51/39.49 vs legacy 39.08/39.00/38.95 interleaved = +1.3~1.4%`, prefill
neutral (`pp2048 1227.8 vs 1225.3`), and **bitwise identical** (greedy 5×3 md5 `278be07e` == legacy; PPL
4.2471/4.2394 unchanged) because `WPR == 1` keeps each row's half-block partition unchanged.
**Retractions attached to this technique** (must not be re-quoted as wins):
* "our earlier 'f is +2.9%' ladder bench was inflated by the corrupted `<2,4>` arm and is retracted" (`08ec36f31`).
* the `+3.2%` from the furnace-exact `x` ladder — see §12.
**vLLM**: **HIGH** value / **LOW** effort — this is 6 lines of dispatch in the Python wrapper of the T1.1 GEMV.
For a 2560-wide hidden and a 248320-row lm_head, "one wave per row" over ~250k blocks is exactly what gfx906
wants at batch 1. Take it verbatim (`ne0 > 1024 → 64-thread variant`), and keep the >1024 threshold.

---

## 7. T1.7 — MoE down matvec + weighted expert reduce

**Commits**: `9524db05a` (E16.3b, shipped opt-in as "neutral"), `00ab7f428` (E17.4, default-on, +1.41%), now
`GFX906_DOWN_REDUCE` default-ON (tolerant `=0` off).
**File**: `mul-mat-id.cu` → `ggml_cuda_mul_mat_id_repacked_down_reduce()`,
`mul_mat_vec_repacked_down_reduce<R, WT>`.
**Mechanical**: matches `MUL_MAT_ID` + the moe weighted-reduction chain (`{MM_ID, …MUL, SUM_ROWS}`-ish) and
computes, in **one launch**, all used experts' down matvec with `w_e` folded in, writing the **final reduced
FFN output** — no `[2560 × n_expert_used]` intermediate. Gate: type `Q5_1` only ("the type the K-quants cannot
cover — the 640-column expert downs"), `n_sub ≤ 64`, `n_expert_used*n_sub ≤ 256`, `ids->ne[1] == 1`,
`ggml_nelements(dst) == ne01`, grid `(ne01+R-1)/R` with `R` from `GFX906_DOWN_REDUCE_R` (default 4), 256
threads. Affine arithmetic `dlo*dx*idot − dhi*sum` transplanted from `rp_traits<Q5_1>`.
**Measured — with a retraction of the earlier "neutral" verdict**:
* `9524db05a`: "tg128 palindrome neutral across 8 interleaved arms (dr 40.34–41.12 vs off 40.12–40.63) =>
  shipped opt-in".
* `00ab7f428`: "Re-measured on the T10-fixed build with 8 arms × -r 8 palindrome: **42.820 (off) → 43.426
  (default) = +1.41%**, matching an independent 4-arm run (+1.38%). **E16.3b's 'neutral' verdict was inside the
  -r 4 noise floor.**" PPL b1 4.2339 / b8 4.2409, md5 `274c548e`; non-bitwise by construction.
**vLLM**: **LOW** — vLLM's `fused_experts` kernel already ends the down projection with the expert-weighted
reduction, so there is nothing to remove. Only if we hand-roll a per-expert loop. Effort n/a.

---

## 8. T2 / T13 — PCIe-friendly AllReduce (TP)

**Commits**: T2 = `3e8c48855` (port), `d10cad825` (rename), `e73f71ebf` (merge), `45817dfed`/`a75a3660e`
(tolerant parse). T13 = `fa07b159c` (B-48: big messages default to custom AR), `e3f3a3726` (B-48b: a staging
failure only disables that size class), merges `9e8fd6141`.
**Files**: `ggml/src/ggml-cuda/gfx906-tp-allreduce.{cu,cuh}` (1037 + 212 lines), wiring in `ggml-cuda.cu`
(`comm_context.ar_plan / custom_ar / use_custom_ar`, `comm_allreduce_custom{,_prepare}`,
`tp_custom_ar_init` under `GGML_ENABLE_CUSTOM_AR`, default on).

### 8.1 Algorithm (exact)

Three kernels, `NRANKS` templated 2..16, `kThreads = 512`, `kDefaultBlocks = 16` on HIP (36 on CUDA),
`kMaxRanks = 16`. Synchronisation is a `Signal` struct in **fine-grained/uncached** device memory:
`FlagType start[kMaxBlocks][kMaxRanks]`, `end[kMaxBlocks][kMaxRanks]`, `_flag[kMaxBlocks]` (monotonic
per-block counter), each `alignas(128)`; two arrays to avoid ABA between consecutive barriers.

| Path | Algorithm | Per-rank outbound | When |
|---|---|---|---|
| **broadcast** | each rank peer-writes its whole input into every peer's staging slot (`N-1` peer writes, 16 B `float4` stores, round-robin target order `(rank+t)%NRANKS` so contention spreads), then each rank reduces from its own staging in fixed `r = 0 … N-1` order | `(N-1)*S` | small/latency-bound; requires `broadcast_ok` |
| **two-shot** | stage 1 reduce-scatter: peer-write *our slice* `[rank*slice, (rank+1)*slice)` into every peer's `scatter_buf` at our slot; barrier; stage 2+3 fuse reduce of our slice (self-contribution read straight from `input`, peers read via `__builtin_nontemporal_load`) with all-gather: peer-write the reduced `float4` sum into every peer's `allgather_buf`; stage 4 copy from `allgather_buf` to `result` | `2*(N-1)/N*S` | large; needs `n_elements % (4*nranks) == 0` |
| **one-shot** | `cudaMemcpyAsync` input into fine-grained staging, cross-stream `cudaEventRecord`/`cudaStreamWaitEvent` handshake to flush L2, then a reduce kernel peer-**reads** all stagings | `S` staged | fallback when peer-write coherence is unavailable |

Key hardware fact, encoded in `broadcast_ok`: peer-write broadcast is only safe where kernel-initiated writes
are visible to the peer without kernel exit. On gfx906/PCIe that is **true only with
`HSA_FORCE_FINE_GRAIN_PCIE=1`**; without it the init prints `path = one-shot` and RCCL keeps the collectives.
"All paths maintain uniform per-element reduction order (p0 + p1 + … + p_N-1) across ranks so every rank sees
bit-identical AR output", and every path is **F32 on the wire — fully lossless** (NCCL's ring is BF16).

Chunk/block sizing (`tp_custom_ar_prepare`): `packed_size = n_elements/4`,
`blocks = min(kDefaultBlocks, max(1, ceil(packed_size/kThreads)))` (override `GGML_TP_AR_BLOCKS`);
the kernel is a grid-stride loop over `float4`.
Staging: `2*n_elements` floats for two-shot (scatter + all-gather halves, `ag_offset` = half the allocation —
the comment explains that putting all-gather at `n_elements` let a larger next call's scatter land on a peer's
live reads), `nranks*n_elements` for broadcast, `n_elements` for one-shot.
Path selection: `twoshot_eligible = broadcast_ok && n_elements % (4*nranks) == 0`; the legacy crossover is
**262144 elements (~1 MB F32)**, but the shipped rule is `twoshot_min_ne = (nranks >= 4 ? 8192 : 262144)` and
`prefer_small_twoshot` (a meta-backend topology hint) forces `1`. Two ranks stay on broadcast whatever the size.
**B-48 removed the upstream "big messages → NCCL" gate entirely**: every size now uses the custom path;
`GFX906_TP_AR_NCCL_BIG=1` restores the old behaviour (and `GGML_TP_AR_NO_GATE` was deleted, "no aliases").
The split `prepare` / `launch_rank` form exists so each rank's kernel is issued "by the thread that already owns
that rank's stream and already has that device current" — "Issuing all N from one thread costs N host launches
plus N device switches at every AllReduce".

### 8.2 Measured (quoted, all on 8×MI50 / Qwen3.8-Flash-Next UD-Q4_K_XL)

* First landing, `3e8c48855`, `-sm tensor -lm dio`, A/B vs `GGML_ENABLE_CUSTOM_AR=0`:
  `pp512 543.5/539.4, pp2048 518.7/519.8, tg128 33.80/32.44 (r=3; the tg delta is inside its ±3.1 noise)`.
* Merge `e73f71ebf`, TP mode `-lm dio -n 128 -r 3`:
  **`tg128 ON 30.658 t/s → OFF 29.385 t/s (+4.33%)`**; layer mode `ON 34.101 vs OFF 33.896 = +0.60%` (noise).
* **`fa07b159c` / B-48 is the single most valuable comms datum**: "本机（8×MI50 + Switchtec，TP2 同交换机）
  大消息 AR 的成本由每次调用的 CPU-proxy/launch 主导，不是字节" — same binary, interleaved arms, R=8, pp4096,
  TP2×PP4: **`RCCL 1465.1 t/s vs 自定义 AR 1775.8 t/s = +21.2%`** (forced-broadcast arm +20.9%, so size-adaptive
  two-shot selection is fine); decode `-d 0, tg128: 48.79 → 49.47 = +1.38%` (no regression).
  Kernel-level witness (rocprofv3 dispatch counts): "新默认 twoshot 1520 / NCCL 0；NCCL_BIG=1 时 0 / 1520".
* T13 S6 deployable comparison (`9e8fd6141`, PP8 `-sm layer` vs TP `-sm tensor`+`GFX906_TP_SIZE=2`, same build):
  `a -d 0 +2.81% (47.881→49.228)`, `b pp4096 +16.68% (1515.978→1768.814)` ← "p68 是 −3.70%", i.e. this technique
  **flipped a −3.7% regression into +16.7%**; `c -d 32768 +4.24%`; `d -d 131072 +4.15% (36.282→37.788)` plus
  3 independent palindromes +4.11/+4.01/+4.36/+3.96; `e pp131072 −2.53%`; `f/g 128k×c4/c8 burst +17.4%/+16.9%`.
  Correctness: "G2 tier C — PPL cand 3.2629±0.03755 vs ref 3.2675±0.03768 = 0.12σ". Deployment note:
  **`HSA_FORCE_FINE_GRAIN_PCIE=1` is mandatory** or every size falls back to NCCL.

### 8.3 Portability → vLLM: **HIGH** (findings), **MED** (code)

The header says it outright: "Adapted from vLLM's `custom_all_reduce.cuh`". So the *code* is largely already
ours (`vllm/distributed/device_communicators/custom_all_reduce.py` + `csrc/custom_all_reduce.cu`). What the fork
contributes is **four deployable findings**, which is why this ranks high:

1. **`HSA_FORCE_FINE_GRAIN_PCIE=1` is required** for kernel-initiated peer writes on MI50/PCIe. Without it vLLM's
   `CustomAllreduce` will correctly refuse (`_SUPPORTED_DEVICES` / the peer-write coherence probe) and silently
   fall back to RCCL. Verify this env is set in our container before concluding "custom AR is slower".
2. **On this rig a big-message AllReduce is launch/proxy-bound, not byte-bound.** vLLM's ROCm heuristic
   (and llama.cpp's upstream one) assumes bytes matter and routes large messages to a BF16 ring. At pp4096 that
   costs 21%. Concretely: in `custom_all_reduce.py`, do **not** gate on message size upward — measure it.
3. **Size-adaptive two-shot with a much lower crossover than 1 MB** (`nranks ≥ 4 → 8192 elements`, 2 ranks stay
   broadcast). Check what vLLM's `_AR_MAX_SIZE`/two-shot threshold is on our build; 8192 F32 = 32 KB.
4. **Per-rank issue**: prepare once, then let each rank's own thread launch on its own stream. vLLM's TP worker
   already does this (one process/thread per rank), so this is a *don't regress* note rather than work.

Port sketch: `vllm/distributed/device_communicators/custom_all_reduce.py` (thresholds, `hsa` env check) and
`csrc/custom_all_reduce.cu` (if we need the two-shot staging layout fix). **HIP C++**, not Triton — it is a
collective with inter-GPU atomics. Risk **MED** (a comms bug is a hang, not a wrong number; but the path already
exists and is exercised by other models). Effort 1–2 d measurement + 1 d tuning, mostly measurement.

---

## 9. T3 — HC chain fusion (① hc_up_pre, ② hc_post_norm)

**Commits**: `ab5261b6b` (①), `caa74e6cb` (②), `dea9b1fde` (wide-batch SCALE→SILU helper),
`f81007bf3` (all opt-in), `0fee83062`/`acb139b24` (closeout + per-32 amax fix), `0fa77b558` (hc_sma demoted),
`30d77ed03` (①+② default-on), `c3b017d78`/`a97b93c06` (q8 emit, stays off), `68ee3d154` (rename/cleanup),
merges `67dbc84ac`.
**Files**: `gfx906-hc-up-pre.{cu,cuh}` (315 + 27), `norm.cu` (+145: `hc_post_rms_norm_mul_q8_f32`).

### 9.1 ① `hc_up_pre_f32` — 5 nodes → 1 launch

Replaces `SCALE → SILU → MUL_MAT(hc up, repacked Q8_0, K=320) → RESHAPE → DSV4_HC_PRE(gated, 4 streams)`
for `≤ 16` tokens (the host gate refuses wider; a separate opt-in `GFX906_SCALE_SILU` single-pass covers the
wide case). `__launch_bounds__(256)`, `grid = (n_embd/32, n_tokens)`.
Per block: `HC_UP_HC = 4` streams × `HC_UP_D = 32` output dims = 128 weight rows of `K = 320` = 10 sub-blocks.
`static_assert(ROWS*HC_UP_NB == 5*256)` → **5 (row, sub-block) items per thread**, and "all five weight loads
of a thread go out together, ahead of the activation quantize" (the prefetch-order lesson).
The block **quantises `silu(s*lo + b)` itself into `__shared__ block_q8_1 aq[10]`**, computes the 128 rows
through the repacked flat dot, and mixes them as `dsv4_hc_pre` does. It can also **emit** the downstream q8_1
into a repack-xq cache slot (`block_q8_1 * yq`) so the next GEMM's quantise is free.
Known, accepted non-bitwise: "this kernel's dot product accumulates each repacked Q8_0 weight block in its whole
32-value order, while the canonical `mul_mat_vec_q8_0_repacked` path splits every block into two 16-value halves
and reduces with a 64-lane DPP butterfly … so greedy generations may diverge from the canonical path (~token 60
on some prompts)." One real bug fixed in `acb139b24`: "the fused loop mixed block k and k+8 amax in one warp
reduction" — amax/sum must be per 32-value block.

### 9.2 ② `hc_post_rms_norm_mul_q8_f32` — 6 nodes → 1 launch

Replaces `SCALE → SIGMOID → SCALE → DSV4_HC_POST → RMS_NORM → MUL` (+q8 emit) in one
`__launch_bounds__(1024)` block per `(stream, token)`, `grid = (hc=4, nt)`, `ncols = 2560` strided by 1024.
Order is mirrored exactly: `sigv = 1/(1+expf(-(s_in*inject + b_in)))`, `w = sigv*s_out + b_out` (each step
rounds once), `post = x*w + residual`, then `tmp = Σ post²`, `block_reduce<SUM,1024>`, `scale = rsqrtf(mean+eps)`,
`dst = scale*post*mul`. A `SMA` template flag folds the shared-expert combine `b + a*sigmoid(g[token])` in as
`post`'s `x` (`gfx906_hc_sma_combine`, `#pragma clang fp contract(off)`). Emits q8_1 with
`gfx906_rms_emit_q8_1` (32 consecutive lanes = one block, canonical `quantize_q8_1` order).
The host gate is a long explicit shape/aliasing contract: `hc == 4`, `n_embd == 2560`, `post->src[3] == nullptr`,
`norm->src[0] == post`, all F32, and an aliasing matrix where an output may sit exactly on the residual but not on
`x`/`inject`/the shared-expert inputs.

### 9.3 Measured (quoted)

* ① alone `ab5261b6b`: "tg128 36.4→38.3 (+5%)"; ② alone `caa74e6cb`: "38.3→38.8 (+1.3%), pp2048 neutral".
* combined, opt-in era `f81007bf3`: "measured tg +5.3% combined (36.3→38.8) but a residual last-bit parity
  mismatch … defaults ship bitwise-safe (tg128 36.27)".
* ①+② default-on `30d77ed03`: "tg128 paired palindrome ON 38.87/38.90 vs OFF 36.40/36.37 = **+6.9%**".
* merge `67dbc84ac`: **"tg128 ON 39.3108 t/s → OFF 36.6413 t/s = +7.29%"** (3 independent passes
  +7.39% / +7.29% / +7.72%, "each pass's min(ON) > max(OFF)"). Decomposition: "只关 ① 仍 +6.03%; 只关 ② +0.62%".
  Long context neutral: pp32768 +0.59%, pp16384 +0.68%.
* q8 emit (`c3b017d78`): "quantize_q8_1 245 → 183 launches/token (1026 → 771 us), kernels/token 2447 → 2385",
  but `a97b93c06` closed it out as **default stays off**: "a dedicated interleaved 4-arm default-vs-`=0` run gives
  45.236 vs 45.105 t/s (+0.29%)" — pooled 12 arms +0.84% mean / +1.33% median, "real but not resolvable at the
  4-arm sample size".
* `hc_sma` (③) was **demoted then dropped**: "it measured tg128 36.15 vs 39.03 for ①+②-only (**−7.7%**)"
  (`0fa77b558`); it does not exist on the current tree.

### 9.4 Portability → vLLM: **HIGH**

**+7.29% end-to-end** on the part of the model that runs in every one of the 48 layers (4-stream gated residual,
rank 320). In vLLM this chain is 6 separate CUDA-graph-captured kernels per layer per token → ~288 launches/token.
Port sketch:

* Where: `vllm/models/qwen4_exp/amd/model.py` (or wherever the AMD HC block lives). Add a single torch custom op
  per sub-fusion, called from the model's `forward`, and let torch.compile / CUDA graphs see one node.
* How: **HIP C++** for ② (needs a 1024-thread block-level reduction with the exact `block_reduce` order and the
  fused q8 emit); ① can be HIP C++ too — it contains a `dp4a` matvec, so Triton is out for the same reason as T1.1.
* Keep the fork's **`contract(off)` / explicit rounding order** discipline. Note the honest caveat: ① is
  **non-bitwise vs the canonical path by construction** ("this kernel's dot product accumulates each repacked
  Q8_0 weight block in its whole 32-value order, while the canonical `mul_mat_vec_q8_0_repacked` path splits every
  block into two 16-value halves and reduces with a 64-lane DPP butterfly … so greedy generations may diverge
  from the canonical path (~token 60 on some prompts)"). The acceptance evidence is PPL-in-band + deterministic
  greedy (`b2211daa…`), **not** bitwise identity. Budget a PPL gate for this port.
* Do **not** port the q8 emit or `hc_sma`: measured noise / negative.

Risk **MED** (aliasing contract + a documented non-bitwise matvec order; the fork needed 4 commits and two
"non-bitwise" investigations to get there). Effort 4–6 d for both halves. **Highest value/effort ratio in this
catalogue after T1/T11.**

---

## 10. T4 — GCN F32 mat-vec family

**Commits**: `1aedd82c9` (port, measured "neutral"), `36e0f0201` (E17.2: it was **dead code**, guard fixed,
default-on, +7.42%), `c87e141fe`/`d1f18c581`/`6bf2c1b18` (parsers, comments), merge `517f26843`.
**Files**: `gfx906-f32.{cu,cuh}` (416 + 16 lines).
**Mechanical**: five kernels for thin-but-wide **F32** matvecs on wave64:
`gcn_f32_matvec_fewrows` (`__launch_bounds__(1024)`, one 1024-thread workgroup per row, for few long rows),
`gcn_f32_matvec_rows` (256 threads, one **wave** per row), `_fewrows_nc<NC>` / `_rows_nc<NC>` (NC columns of
activation at once), and `gcn_f32_matvec_rows_multi` (grouped: up to 3 matvecs over the same activation through a
`gcn_f32_multi_args` struct — the F32 twin of T1.4). Host ladder picks by `ne01`/`ne00`/`nsm`, with mode
selectors `GFX906_F32_ROWS/NC/MULTI` and `GFX906_F32_MULTI_OFF`.
**The post-mortem is the valuable part** (`36e0f0201`): "the guard used to be
`#if defined(GGML_USE_HIP) && defined(__gfx906__)`. `__gfx906__` is only defined in the HIP *device* pass, so in
the host pass the whole translation unit (kernels + host dispatch) compiled away: `gfx906-f32.cu.o` was 1.5 KB
and ZERO `gcn_f32_*` kernels ever appeared in a decode profile. That is why T10 measured 'neutral'". Second bug:
"the only call site was `ggml_cuda_mul_mat_f` (mmf.cu), which single-token decode never reaches: `ncols_dst==1`
dispatches to `ggml_cuda_mul_mat_vec_f` (mmvf.cu)" → hook installed there too.
**Measured**: "f32_matvec 3.501 → 1.720 ms/token (−51%), all other families unchanged, aggregate GPU busy
26.94 → 25.20 ms/token, bubbles identical (18.7% → 19.4%), tg16 29.81 → 31.58 (+5.9%), tg128 palindrome
39.673 → 42.739 (+7.73%)"; default-on palindrome 39.918 → 42.881 (**+7.42%**). Non-bitwise by construction
(different summation order): md5 `274c548e`, PPL b1 4.2242 / b8 4.2409.
Real shapes: "2560×48 ×2/layer (GDN beta/alpha), 2560×512 (MoE router), 10240×4 (hc injection), 2560×1".
**Model part**: GDN β/α, MoE router, HC injection.
**vLLM**: **MED**. vLLM routes these through hipBLASLt/Triton, which will not be as bad as llama.cpp's generic
`mmvf`, so the +7.42% will *not* transfer. But the **shape census** is directly useful: if our profile shows
`[2560→48]`, `[2560→512]`, `[10240→4]` F32 matvecs at low occupancy, the recipe is "one wavefront per row, no
K-split, grid = rows". Triton can express this (`BLOCK_M=1`, `num_warps=1`); a 20-line Triton kernel is the right
first attempt, HIP C++ only if the profile still shows the gap. Effort 1 d to test, risk LOW.

---

## 11. T5 — SIGMOID → MUL → ADD

**Commits**: `3a5607300`, `5e6b3be04`, `86fa86dfc`, merge `7738602b6`, `9e79d6f79`.
**Files**: `unary.cu` (+49: `sigmoid_mul_add_kernel`, `ggml_cuda_op_sigmoid_mul_add`), `unary.cuh`.
**Mechanical**: `dst = b + a*sigmoid(g)` with **one gate value per row** (`gate->ne[0] == 1`,
`gate->ne[1] == dst->ne[1]`), one launch instead of three. Fused at the HC / shared-expert gate boundary in
`try_fuse`'s `SIGMOID` dispatch block. `#pragma clang fp contract(off)` so that "mul, then add" keeps the solo
launch's rounding sequence — bit-identical. Chunked over `nsm*4*CUDA_SIGMOID_BLOCK_SIZE` elements.
**Measured**: `tg128 ON 34.287 → OFF 33.936 (+1.03%)`, **explicitly flagged as not a verdict**: "⚠️ +1.03% 在
±1% 判据边界上（OFF 臂内极差 0.97%），只用于过 G3 门槛，不作收益定案".
**vLLM**: **LOW**. `torch.compile` fuses this chain already; and at ±1% it is inside our noise floor. Take only
the *contract(off)* lesson if we ever need bitwise-matching reference output. Effort 0.5 d, risk LOW.

---

## 12. T6 — Recurrent conv step fusion

**Commits**: `c231b5230` (A1), `32cffcc20` (E17.6, the state-tail CPY), `d7d88cfa5` (rename), merge `1bd7e7a21`.
**File**: `ssm-conv.cu` (+417: `conv_step_concat_f32<SC>` at line 255, `conv_step_args` at 240,
`ggml_cuda_conv_state_gather_elidable()` at 514, launch at 569).
**Mechanical**: the qwen4exp decode graph builds, per GDN layer,
`GET_ROWS(conv cache, ids) → RESHAPE → CONCAT(state, transpose(x)) → CPY(slot0..N) → SSM_CONV → SILU`
— 4..6 launches per layer to move ~0.5% of the model's bytes. `conv_step_concat_f32<3>` does the whole step in
**one** launch: one thread per channel (`grid = ceil(C/nthreads)`, 256 threads), it reads **every** sequence's
state first (directly out of the cache rows through `ids` — the gather is elided) and writes afterwards, "so a
write to sequence a's row can never land under another sequence's read". It writes the concat row, copies the
state tails back (`conv_step_cpy cpy[8]`, each `{dst, dst_nb1, col0}`), and optionally applies
`conv + 0.0f bias + silu` with `ssm_conv_f32<true>`'s exact tap order. Fixed capacities:
`CONV_STEP_MAX_SEQS = 8`, `CONV_STEP_MAX_T = 16`, `CONV_STEP_MAX_CPY = 8` — **only the decode/verify shapes
(T ≤ 16) match; prefill with T > 16 falls back** ("the reorder still applies and is deps-safe").
Critically, "a single `plan()` used by BOTH the 'gather is elidable' predicate and the launch (they can never
disagree, which would leave the CONCAT reading an unwritten gather output)".
E17.6 separately removed the `ggml_cont(tail)` that materialised the 3×10240 window: "a strided rect copy
(`copyBufferRectAligned`, 41/token, 0.179 ms) plus an extra contiguous copy (`copyBuffer g7680`, 36/token,
0.154 ms) per GDN layer per token" → the cpy path handles the strides directly.
**Measured**: `tg128 interleaved 4×{ON,OFF} -r 6: 44.02 (43.91..44.12) vs 43.03 (42.96..43.12) = +2.3%, every
pair separated well beyond sigma`; kernel trace "−108 launches/token, sum-duration −0.65 ms/token
(get_rows −612, concat_cont −612, ssm_conv −612, cpy −612 per 17 evals replaced by 612 conv_step_concat)";
`pp2048 1168.1/1168.0 vs 1168.3/1169.0 = −0.05%`. Greedy md5 identical across ON/OFF/ON.
Merge number: `tg128 ON 34.521 vs OFF 33.954 = +1.67%`.
E17.6: "copyBufferRectAligned 41/token and copyBuffer g7680 36/token are gone (−0.25 ms of GPU work), but wall
clock is neutral within the noise floor (−0.17% / +0.27%)" — again the graph-replay lesson.
**Model part**: GDN (short conv / state cache).
**vLLM**: **MED**. If vLLM's Qwen4Exp AMD GDN is a fused custom op already, the remaining win is the
**gather elision** (read the cache rows through the ids instead of materialising them). Port sketch:
`vllm/models/qwen4_exp/amd/gdn.py` (or equivalent) — a Triton kernel with one program per channel block, reading
`conv_state[cache_idx]` directly. Triton can do this; the index indirection is a normal load. Risk: the
read-all-then-write-all ordering must be preserved (Triton's program-order guarantees make it natural if one
program owns one channel across all sequences). Effort 2–3 d, risk MED.

---

## 13. T7 — GDN recurrent-state gather elision

**Commits**: `5c701a1eb` (A1r), `97173d1ad` (rename), merge `f5ae760a0`.
**Files**: `gated_delta_net.cu` (+156), `gated_delta_net.cuh` (+10).
**Mechanical**: each GDN layer fed `gated_delta_net`'s `s0` through `GET_ROWS(ssm_states_all, ids)` — "a whole
786432-float (3 MB) row copy per layer and step". Two new kernel/launch params (`state_rows`,
`state_row_stride`) let the kernel read `s0` through the index:
`state_in_offset = state_rows[sequence]*state_row_stride`, so the gather kernel is skipped entirely in the
compute loop. The matcher `ggml_cuda_gdn_state_gather_elidable()` is ported from furnace **including the
ids-lifetime rule its comment documents**: the allocator keeps the index tensor alive only up to the gather, so
a node scheduled between the gather and the GDN can reuse its memory; "the elision is refused when any of them
overlaps the ids range (without it a 1-token first ubatch read garbage rows)". It also enforces: single user of
the gather (`n->src[5]` of a `GATED_DELTA_NET`), F32/I32, contiguous, `ne[2]==ne[3]==1`,
`ggml_nelements(user->src[5]) == ggml_nelements(gr)`. One guard was added at the upstream merge: the new MMA GDN
path reads `src[5]` directly, so its entry is skipped when `state_rows != nullptr`.
**Measured**: `tg128 interleaved 4×{ON,OFF} -r 6 = 44.845 (44.81..44.87) vs 44.025 (43.90..44.23) = +1.86%`;
"`k_get_rows_float_vec` 612 → 0 (−36/token), total −612 kernels and −9.1 ms / 17 evals = −0.54 ms/token,
`gated_delta_net` duration unchanged"; `pp2048 +0.06%`; bitwise identical. Merge: `tg128 ON 34.545 vs OFF 33.900
= +1.90%`.
**vLLM**: **MED**; same sketch as T6 — in vLLM the state is already indexed (`mamba_state_indices`), so the
question is whether our GDN Triton kernel materialises the gather. If it does, this is a one-line change with
+1.9% attached. Effort 0.5–1 d, risk LOW-MED (the ids-lifetime hazard does not exist under torch's allocator
discipline, but re-verify).

---

## 14. T8 — Wide-router top-k by rank

**Commits**: `28f9aa365` (A8), `7ec5f34ea` (rename), merge `49b595abe`.
**File**: `topk-moe.cu` (+168: `topk_moe_rank_cuda<n_experts>`, `topk_moe_rank_applicable`,
`topk_moe_ordered_bits`).
**Mechanical**: the router used to spend "48 × 20.4 us/token on `topk_moe_cuda<512>`: `n_expert_used` dependent
argmax butterflies over 512 experts". The rank kernel computes expert `i`'s rank as
`#{j : key_j > key_i or (key_j == key_i and j < i)}` on **ordered float bits**
(`(u & 0x80000000) ? ~u : (u | 0x80000000)`), i.e. one pass of `n_expert` independent compares instead of
`n_expert_used` dependent butterflies; a rank is a full compare against **all** experts so no sort and no gather
round-trip is needed. Keys live in LDS as wave-uniform (broadcast) `uint4` — "8 loads in flight"; the tie term
only exists for the two 32-expert chunks overlapping this wave's own experts (below: `>=`, above: `>`).
Softmax is applied to the **k winners only**: monotonicity plus the top-k renormalisation cancels the
denominator. One block per row, **512 threads** (`__launch_bounds__(n_experts)`), wave = 64 experts.
Gate: `n_expert ∈ {256, 512}`, `n_expert_used ≤ 64`, no bias, `n_experts_used ≤ WARP_SIZE`, plain softmax,
GCN + `warp_size == 64`, `config.n_groups == 0` (upstream's expert-group mask is invisible to a raw-logit rank
kernel, so it must step aside), and either `with_norm` with `clamp ≤ k/n` ("the top k of n hold at least k/n of
the softmax mass, so the clamp cannot bind") or `delayed_softmax`.
**Measured**: kernel `topk_moe_cuda<512,false> 0.979 → topk_moe_rank_cuda<512> 0.667 ms/token (−31.9%,
13.9 us/launch; furnace reference 0.636)`; `tg128 interleaved 4×{ON,OFF} -r 6: 45.29 vs 44.735 = +1.24%, every
pair beyond sigma`; PPL b1 4.1982 / b8 4.2150 vs OFF 4.2339 / 4.2409 (slightly better). Merge: `tg128 ON 34.403
vs OFF 33.962 = +1.30%`. Not bitwise (summation order of the k-winner softmax) — and worth recording why the
*ids* are still stable: "Routing ids are identical for token 0; from token 2 on, the 1-ulp weight difference
cascades into near-tie expert swaps, which is why the greedy text can diverge."
**Model part**: MoE top-k (512 experts, 10 routed + 1 shared).
**vLLM**: **MED-HIGH**. This is a self-contained Triton kernel rewrite in
`vllm/model_executor/layers/fused_moe/router.py` / the `topk_softmax` kernel — replace the `tl.sort`/iterative
argmax with a rank computed by comparing each expert's ordered bits against all others. ~40 lines of Triton,
+1.3% on 11/12 of the layers, matches the fork's semantics including the `clamp ≤ k/n` shortcut. Risk LOW
(it is a router; verify ids against the reference on a fixed prompt and accept 1-ulp weight drift). Effort 1–2 d.

---

## 15. T9 — Adjacent elementwise chain fusion

**Commits**: `0f8c3ace5` (P6), `efc8919ca` (comment-only), merge `955a28d1d`.
**Files**: `binbcast.cu` (+340: matcher `gfx906_elem_chain_match`, liveness `gfx906_elem_chain_live_ok`,
`k_gfx906_elem_chain`, `gfx906_elem_chain_try`), `binbcast.cuh` (+54).
**Mechanical**: a run of **2..8 adjacent, single-consumer F32 elementwise nodes with one shape** is evaluated by
**one** kernel. Ops covered: `ADD/SUB/MUL/DIV`, `SCALE`, `CLAMP`, `SQRT`, `SQR`, and unary
`abs/neg/tanh/sigmoid/silu/softplus/exp/relu/gelu/gelu_quick/gelu_erf`. Each step applies "exactly the expression
its solo kernel uses (the same device functions from `unary.cuh`, the same a+b / a−b / a·b / a/b,
`scale*x+bias`, `fminf/fmaxf` clamp order)" → **bit-identical**. Safety: every node but the last has exactly one
use inside the run (`ggml_can_fuse_subgraph`), all nodes share one shape, every operand is F32 row-contiguous
with dims `{1, ne}`, and no live read overlaps the chain output except an exact element-wise in-place alias
(`gfx906_ec_alias_ok`). **Ordering matters**: "Runs LAST in `try_fuse` so hc chain / conv step / up-gate GLU /
sma / softcap keep their own head nodes".
**Measured**: dry-run census "251.5 nodes covered → 151.5 launches saved" per token, with the breakdown
"n=3 ×48 (GDN alpha+dt softplus chain), n=3/n=2 ×4 (hc combine), n=2 ×128/259/3/1×64 (indexer/QSA tails),
n=5..3 ×1×4, n=2 ×10240/320/2560". Wall clock: "4-arm: ON 45.74/45.73 vs OFF 44.68/44.92 = +2.09%; 12-arm:
ON mean 45.417 vs OFF 44.960 = +1.02% (median +1.68%); 6-arm: +1.16% (median +1.39%); combined 14 arms/side:
**+1.23% mean**". Merge: `tg128 ON 34.842 vs OFF 33.962 = +2.45%`; `G4 长上下文 pp4096 = +0.19% (neutral)`.
**vLLM**: **LOW-MED**. `torch.compile` with `mode="default"` or even eager inductor already fuses exactly these
chains, and vLLM ships compiled. The transferable parts are (a) the **census** (which chains exist in this
model — the table above is a free map), and (b) the *ordering* lesson if we hand-write fusion: run the
fine-grained chain matcher **last**. Effort 0 (verify only), risk LOW.

---

## 16. T10 — QSA/ldxtk: streamed per-chunk top-k + pool sizing

**Commits**: `f6114f498` (Q3+Q4), `9d4910e84` (stream-count sizing), `16a97b873` (worst-case-pool decision),
`1e47c70b8` (merge-layout fix), `6189ccd4f` (tolerant parse), merge `0bc314cf9`.
**Files**: `ggml/src/ggml.c` (+87: `GGML_OP_LIDX_TOPK_CHUNK`, `GGML_OP_LIDX_TOPK_MERGE`,
`ggml_ldxtk_chunk()`, `ggml_ldxtk_merge()`; op count 102→104, RPC patch version 1→2),
`ggml-cpu/ops.cpp` (+184 CPU reference), `lightning-indexer.cu` (`ldxtk_scratch_fill_kernel`,
`lidxtk_reduce_kernel` bitonic, `lidxtk_reduce_radix_kernel` radix), `src/models/qwen4exp.cpp`
(`qsa_ldxtk_plan`, `qsa_n_pool_scored`), `src/llama-memory-hybrid-idx.*`, `tests/test-backend-ops.cpp` (+160,
12 LIDX_TOPK cases).

### 16.1 The indexer's block-pool semantics (precise)

* The QSA attention window is divided into **pools** of `kpool = compress_ratio` consecutive KV cells
  (the model config's compression ratio; `hparams.indexer_kpool`). A pool is the **unit of selection**: QSA
  attends to the top blocks of `compress_ratio` cells plus the incomplete tail, "like the glm5-next k-pool
  indexer".
* **A block is scored by exactly one pooled key**: "the mean of its raw indexer keys, normed and rotated to its
  first member" (`build_qsa_sel` comment). So `n_pool ≈ n_kv / kpool`.
* The pooled keys live in a **persistent cache**, `kpool` cells per pool per stream; a fresh pooled key is
  written by `scatter_pooled()` into the cell of its **last member row**, i.e. **cell `ip*kpool + kpool − 1`**
  (`kpool_access::pooled_strided`). Decode only re-pools one pool every `kpool` tokens, so the table is mostly a
  read.
* `get_n_kpool()` is the **padded** pool count (last pool always unused/sentinel); `get_n_kpool_real()` the
  complete pools of this ubatch; **`get_n_pool_max()` = `cache_size / kpool * n_stream`** — the worst case, state
  independent, so a graph can size its buffers from it and the compute-buffer plan covers every ubatch.
* The indexer scores **every pool of the context** and the selection is the top `n_top = indexer_top_k / kpool`
  pools (`n_top_max = min(n_pool_max, indexer_top_k/kpool)`, and the reduce kernel only has **256/512/1024**
  wide instantiations).
* Costs `~2 GiB per layer at 16×128k` for the materialised `[n_pool, n_tokens]` f32 score matrix — "the largest
  compute-buffer item at long context".

### 16.2 What ldxtk changes

Instead of materialising `[n_pool, n_tokens]` f32 scores: a **fused tile scorer** writes
`[n_tokens, chunk]` scratch rows; `LIDX_TOPK_CHUNK` streams a per-chunk top-k; `LIDX_TOPK_MERGE` reduces the
partials with `lidxtk_reduce_radix_kernel` — a **4-round shared-memory radix (10+8+8+6 bits)** narrowing
8192 → ≤1024 candidates via frontier/safe bookkeeping, then a threshold + global re-scan with
index-ordered tie-breaking (matching the CPU reference); a bitonic kernel is kept for `n_cand ≤ 2048`.
Two race fixes found by microtest + review: (P0) front/safe wavefront totals must go to **disjoint** shared
slots with one barrier ("gfx906 wavefronts are not lock-step"), (P1) the safe-region in-place move must be staged
through registers ("a strided self-overlapping copy has no cross-thread ordering").
The plan is decided from `n_pool_max * n_ubatch >= 2^28` (`GGML_LIDX_TOPK=0` forces plain, `=2` forces fusion,
unset = auto) — **the worst-case pool, not the current one**, because "the reserve graph walks the full pool
(`init_full`) while a runtime graph walks the pools of the moment, so the two graphs ended up with different
topologies: every prefill ubatch forced a gallocr re-reserve of the compute buffer plus a synchronize of all 8
devices, which serializes the PP pipeline".
Pool sizing fix (Q4): the reserve-time k-pool used `get_n_seq_max()` while the runtime path used `get_n_stream()`;
for a unified (`-kvu`) cache that over-reserved by `n_seq_max`.

### 16.3 Measured

* "16×128k slots, `-ub 512`, single-shot 5.4k token prefill: re-reserve dumps **16 → 3 per prefill**, 288 → 289 t/s
  (neutral)"; "每 ubatch 的 graph 段（含同步）107–122 ms → 4.7–7.3 ms"; "`-kvu -c 1048576 -np 16` 预留
  112.4 GB/卡 → 24.2 GB/卡（PP 不再被静默关掉）"; "tg128 decode 35.47/36.18 → 34.95/34.90（噪声内）".
  Earlier state: "At `-kvu -c 1048576 -np 16` the reserve tried to allocate **53.4 GB** on device 0, hit OOM and
  fell back to 'retrying without pipeline parallelism' (silently). With the stream count the same reserve asks
  for **24.2 GB per card** and PP stays on."
* Correctness: 12/12 LIDX_TOPK cases on CPU and ROCm0; md5 `efcd29e0…` identical across 4 arms.
* The **merge-layout bug** (`1e47c70b8`) is worth remembering: the merge wrote its two planes with the token axis
  contiguous while the tensor is declared `{2, n_top, n_tokens}` (slot axis contiguous). "The bug was invisible
  so far: the ldxtk dispatch needs `n_pool * n_tokens >= 2^28`, which no runtime graph of a real workload
  reaches …, and a decode step has `n_tokens == 1`, where both layouts coincide."

### 16.4 Portability → vLLM: **LOW-MED**

The *throughput* is neutral; the value is (a) memory (a 2 GiB/layer buffer disappears) and (b) the insight that
**a graph-topology decision must be taken from the worst case, not the current state**, or every prefill ubatch
re-triggers a re-reserve + a synchronize of all 8 devices. In vLLM the analogue is `max_num_batched_tokens` /
`max_model_len`-derived buffer sizing in the Qwen4Exp AMD attention metadata: **size the indexer scratch for
`n_pool_max` from the model config and never from the live sequence length**. That part is **HIGH value, 1 hour**.
The streamed top-k itself: vLLM's indexer would be a Triton kernel producing top-k indices directly, so there is
probably no score matrix to eliminate. Check first.

---

## 17. T11 — Sparse attention gather (the biggest single long-context win)

**Commits**: `dd3c3cad5`, `83062aa60` (decline witness), merges `24bbcdb41`/`d22d3f1ca`.
**Files**: `fattn-tile.cuh` (+208: `use_sparse` template parameter on `flash_attn_tile_load_tile`, `…_iter_KQ`,
`…_iter`, the gate at 1204–1275 and the dispatch at 1345), `fattn.cu` (+29: HIP ballot fix +
`ggml_cuda_flash_attn_ext_compact_mask` enabled on HIP).

### 17.1 Mechanical

The QSA mask keeps **~2051 of the 65536 KV cells per layer** (3.1%), but the tile kernel scanned the whole window
with an additive `-inf` mask: QK^T and PV were computed for **all** `n_kv` columns and K/V were read in full.
Upstream already ships the plumbing (`launch_fattn` compacts the mask into per-query index lists via
`ggml_cuda_flash_attn_ext_compact_mask`, passes the list as `KV_max` and the capacity as `ne11`) and a sparse
gather in the **MMA** kernel — but gfx906 has no MFMA/WMMA and the compaction kernel was `#if !HIP`-ed out.
The fork: (i) enables the compaction kernel on HIP and fixes the **wave64 ballot** — "`WARP_SIZE` is 32 here, so
two logical warps per wavefront … without taking the half-wave's own 32 bits out of the 64-bit ballot every
selected column is counted twice and the running row offsets overshoot, which leaves the tail of the index list
unwritten" (`flash_attn_mask_ballot(selected, warp) = __ballot_sync(~0ull, selected) >> (32*(warp&1))`);
(ii) adds `use_sparse` to `flash_attn_tile`: K/V/mask loads resolve row `indices[k_VKQ_0 + i]`, and "a slot whose
index is < 0 is treated exactly like an out-of-bounds slot, so no `-inf` ever reaches the softmax arithmetic"
(`i_valid = i < k_VKQ_sup && indices[k_VKQ_0+i] >= 0`, which also keeps the slot out of `KQ_max` so its weight is
identically 0).
Enable conditions (`gfx906_sparse_attn_decline_reason` — single source of truth for both the gate and the log):
`GFX906_SPARSE_ATTN_OFF` unset · `ncols1 == 1 && Q->ne[1] == 1 && dst->src[4] == nullptr` (single-query decode) ·
mask present and `F16` · `max_bias == 0 && logit_softcap == 0` · `mask->ne[0] == K->ne[1]` · QSA index present
(`n_kv_max_query > 0`) · **`K->ne[1] >= 16384`** · `n_kv_max_query * 8 <= K->ne[1]` ("index window too wide"
rejected). And the instantiation is shape-locked: `DKQ == DV == 256 && ncols2 == 4 && cols_per_block/ncols2 == 1`.
The witness also documents the launch invariant: "The kernel walks the whole list `[0, capacity)` in tiles of
`nbatch_fa`, so the padded suffix is only ever touched by a block whose FIRST tile starts inside it. That needs
`gridDim.y*nbatch_fa >= capacity`, i.e. `parallel_blocks == ntiles_KV`".
**Model part**: QSA attention (1 layer in 4), decode only.

### 17.2 Measured

```
dd3c3cad5:  tg128 -lm mmap -p 0 -n 128 -r 3 -d 65532: 38.71 vs 34.46 t/s = +12.3%
            tg128 -d 32768: 42.06 vs 39.27 t/s = +7.1%
            d=0 neutral, pp4096/pp32768 neutral (sparse cannot engage)
            kernel: flash_attn_tile 5.382 -> 1.983 ms/token at d=65532
24bbcdb41 (merge, palindrome ON OFF OFF ON, same build/session, 2 arms x -r 3):
            -d 65532: 34.458 -> 38.706 t/s (+12.33%, 22.7σ)
            -d 32768: 39.273 -> 42.057 t/s (+7.09%, 38.8σ)
            -d 16384: +1.60% +-0.51% (weak);  -d 0: +0.04% (structurally impossible)
            pp4096 -0.045% / pp32768 -0.003%
            kernel: flash_attn_tile 5.382 -> 0.591 ms/token (12 launches/token, 449 -> 49 us/launch)
                    compaction 1.285 ms/token (107 us/layer);  flash_attn_* total 5.557 -> 1.983
            accuracy: max|dense(mask) - sparse(gather)| = 9.7e-5  (|out|max = 0.736)
83062aa60 (G3 sweep, -b 16384):  d0 47.271->47.296 | pp4096 1524.644->1525.013
            d32768 41.851->39.712 (+5.39%) | d131072 35.123->28.589 (+22.85%)  <- main working point
            pp131072 1577.138->1576.991 | 128k x c4 steady agg +45.01%, per_req +66.62%
            128k x c8 steady agg +21.74%, per_req +45.90%, burst_ttft -0.07%
```
Correctness is **non-bitwise by construction** ("softmax sums over ~2051 instead of ~65536 cells"): PPL b1 @
`-c 32768` Δ = 0.0026 (0.12σ), b8 Δ = 0.0038 (0.18σ); the text md5 is explicitly **not** used as a criterion
("本 rig 上 decode 文本 OFF-vs-OFF 亦不可复现").

### 17.3 Portability → vLLM: **HIGH**

The largest measured win at long context (+12.3% at 64k, +22.9% measured later at 128k, +45% aggregate
throughput at 128k×c4). Notes for the port:

* **First check what vLLM already does.** Qwen Sparse Attention in `vllm/models/qwen4_exp/amd/` is presumably
  implemented over a block table; if it already gathers only the selected blocks, the win is banked. If it
  applies a dense mask over 65536 cells (which is what llama.cpp did), this is the single best thing we can fix.
* The mechanism to port is the **gather convention**, not the llama.cpp kernel: a per-query (decode: per-block,
  shared) `int32` index list of selected KV cells, capacity in the kernel's `ne11` slot, negative index =
  dead slot treated exactly like out-of-bounds (weight 0, excluded from the running max) — that last detail is
  what makes the arithmetic bit-clean.
* Where: the QSA attention path in `vllm/models/qwen4_exp/amd/` + `vllm/v1/attention/backends/` (a
  block-sparse decode backend), or, if we use vLLM's paged attention with a per-request block table, by building
  the table from the indexer's top-k pools instead of the full context.
* **Triton** is fine here (a gather + a dot, no exotic ISA): a decode kernel with `BLOCK_KV` gathered tiles.
  Only if we must match llama.cpp's wave64 tile kernel exactly would HIP C++ be needed.
* The compaction kernel (`flash_attn_mask_to_sparse_indices`) is *not* needed in vLLM — we get the indices from
  the indexer's top-k directly, which is cheaper.
* Threshold to copy: **do not enable below n_kv ≈ 16k**, and reject when the index window covers > 1/8 of the KV
  ("index window too wide") — the compaction cost (107 µs/layer) must be amortised.

Risk **MED** (non-bitwise, needs a PPL gate; the mask/index invariants are subtle) — but the payoff is the
biggest in the catalogue. Effort 3–5 d if the backend hook exists, 8–10 d if we must write the backend.

---

## 18. T13 — Mixed TP×PP, big-message AR, even FFN splits

**Commits**: `6fe9a298f` (GFX906_TP_SIZE), `a4f2da3c1` (Meta names/identity), `1350806b4` (host repack staging),
`a1082b434` (real events), `d2366f2bc` (member-wise cpy_tensor), `3d5a670e5`, `127f649b0`, `2f2fbfcde` (expose
member extra bufts), `eb1819183` (repack stats), `bd01a77a3`/`0f683d115`/`9ba3bc516` (S8 splits),
`f1afbe87c` (S9 shared-expert split), `fa07b159c`/`e3f3a3726` (B-48, see §8), merge `9e8fd6141`.
**File**: `ggml/src/ggml-backend-meta.cpp` (+396), `src/llama-model.cpp` (+111), `src/llama-context.cpp` (+7).
**Mechanical** (llama.cpp-specific, recorded for the deployment lesson):
* `GFX906_TP_SIZE=k` makes every group of `k` consecutive devices its own Meta device, so `model->devices` holds
  `n_devs/k` entries and llama's existing layer split gives TP inside a stage, PP across stages. Verified
  in-tree that `llama_device::is_meta` "is declared but never read anywhere in src/", that layer assignment is a
  generic `upper_bound`, and that `get_split_state_ud.n_devices` is the TP degree (all groups equal, so one
  shared userdata is correct). Also relaxes the scheduler's `pipeline_parallel` gate, which required
  `LLAMA_SPLIT_MODE_LAYER`.
* Meta buffer types were all named `"Meta()"` because the `name` was built from the **moved-from** constructor
  parameter; since `llama-model-loader`'s `ctx_key_comparator` keys on `ggml_backend_buft_name()`, all stages'
  tensors collapsed into **one** buffer: "allocating 39690.00 MiB on device 6: cudaMalloc failed: out of memory
  (expected per card ~9.6 GiB, i.e. 4× too large)". After the fix: 4 buffers,
  `Meta(ROCm0,ROCm1) 10993.85 MiB / … 9636.94 / 9786.94 / 9612.26`.
* `set_tensor` on an axis-0-split expert tensor took the 2-D path = **one strided row per row**:
  "an axis-0 split expert tensor has `ne[1]*ne[2]` rows (this model: 2560*512 = 1310720 rows of 60..192 bytes)
  … ~180 s per `ffn_down_exps` tensor … A full model load extrapolates to >2 h, which presents exactly like a
  hang". Fix: repack into a contiguous staging buffer on the host, one `memcpy` per row, one contiguous upload.
  "load time = 68375.84 ms (68 s)".
* Real events (one per member device) + `buffer cpy_tensor` / `backend cpy_tensor_async` so stage boundaries stop
  taking the `synchronize + host bounce` path. Measured: PP8 pipeline on/off `40.498 vs 35.894 (+12.83%)`;
  events alone `40.498→47.245` on PP8 but `35.889→35.157 (−2.04%)` on TP2×PP4 — i.e. **events without
  cpy_tensor is a regression on the hybrid**, which is why both commits exist.
* S8: split FFN axes at their midpoint when the coarse granularity cannot reach it ("640/2 = 320 is not a
  multiple of lcm(blck,128), so the MoE intermediate was split [256,384] and one device did 60% of that
  contraction work"); S9: split the shared-expert FFN like the routed experts ("each device holds 320 of the 640
  intermediate features"; "No extra AllReduce: … both partials ride the same barrier").
  S8 measured: "matvec bytes/token −0.31%, the down_reduce kernel −3.25%, wall clock unchanged
  (d0 +0.39% / d128k +0.02%)".
* `2f2fbfcde`: a Meta device had `reg == nullptr`, so the extra-buft lookup was skipped and "TP arms loaded zero
  `_Repacked` buffers … with it T1 repack AND T3 … were dead on the TP path".

**Portability → vLLM: HIGH as a lesson, LOW as code.** The lesson is concrete: **TP2×PP4 on this rig beats PP8**
— 128k decode +4.15%, pp4096 +16.68%, and vLLM supports exactly that shape natively (`--tensor-parallel-size 2
--pipeline-parallel-size 4`). The two transferable gotchas: (1) any host-side strided upload path will present as
a hang on a 512-expert model — always stage contiguously; (2) do not enable async pipeline events without also
enabling device-to-device tensor copy, or the hybrid shape loses 2%. Effort: config + measurement, 1 d.

---

## 19. T14 — Indexer pool table read in place

**Commits**: `120eff7f6`, `2c529d013` (width-matched block table), `4e5b01f17` (assert rule), merges
`9cac6243e`/`8de570358`.
**Files**: `src/llama-memory-hybrid-idx.{cpp,h}` (+142/+16: `pooled_strided()`, `kpool_pooled_strided()`,
`get_n_pool_max()`, `get_n_kpool_real()`), `src/models/qwen4exp.cpp`.
**Mechanical**: "The QSA indexer scores every pool of the context, and each ubatch widened the whole pool table
from the f16 cache into a contiguous f32 tensor with one `get_rows` (`n_pool` rows, 25.2 MB per layer at 128k).
The pool itself is a persistent cache: decode only re-pools one pool every `kpool` tokens, so that gather was pure
movement, 127.5 µs per layer × 12 = 1.52 ms/token." When `indexer_kpool_by_order` holds, "the pools are
consecutive cells and a pool's pooled key lives in the pooled slot of its last member row, i.e. cell
`ip*kpool + kpool − 1`… those rows are equidistant: the pool table is one strided view of the cache rows and the
indexer reads what the scatter just wrote, in f16, with no gather and no widening".
`kpool_build_state` checks that layout fact **per ubatch** (equidistant reps + the padded table staying inside the
cache) and reports it; anything else keeps the old gather. The scored width becomes the real pool count, so the
padded sentinel pools "which the gather redirects at a written row but arithmetic addressing cannot" are never
scored. Switch `GFX906_LIDX_NOGATHER` (unset = read in place; `0/off/no/false` = gather).
**Measured**: `tg128 @ d131072 36.383 → 37.447 (+2.92%)`; then after the width fix `36.298 → 37.384 (+2.99%)`;
`-d 32768 +0.13% / +0.62%`, `-d 0 −0.35% / −0.20%`, `pp4096 −0.18% / −0.01%`, `pp131072 +0.08% / −0.01%`.
Mechanism, honestly reported: "`k_get_rows_float<half,float>` per layer per ubatch **42 → 22** … but
`lightning_indexer_kernel_vec` per call **10.4 → 18.1 us** (the strided f16 read only uses 256 B of every
2048 B), so the 1.52 ms/token of moving is half eaten by the scoring kernel: **net +0.78 ms/token**".
**Caveat that keeps it opt-in**: "PPL line byte-identical … and the whole indexer chain … is bit-identical by
tensor dump; the greedy text does differ, but the first differing tensor is upstream (`DUP(inp_mixed_embd)` …)"
— and the follow-up merge still records "Greedy md5 differences between the arms remain unexplained (see ERRATA
E-130 / backlog B-62)".
**Portability → vLLM: MED-LOW.** The mechanism (don't gather a persistent table; address it strided) is generic
and cheap to apply if our indexer gathers pooled keys per step. The **risk** is exactly what the fork could not
explain (an upstream tensor dumping differently between arms). Apply only with a tensor-level differential test.
Effort 1–2 d, risk MED.

---

## 20. T15 — Indexer decode kernel: one pool key per warp

**Commits**: `d1a88d799`, merge `7df7eb40e`.
**File**: `lightning-indexer.cu` — `lidx_decode_keys_per_warp()` (lines 603–614) + the `kvw` switch in the
`n_embd == 128 && n_head == 4` dispatch (lines 765–830), plus `LIGHTNING_INDEXER_CASE_RET` (the macro chain ends
in `} else { … }`, so plain `break` fell through and **issued several kernels per call** — fixed by `return`).
**Mechanical**: the upstream decode (`vec`) indexer kernel keeps `K_VECS_PER_WARP = 8` pool keys in registers,
"which spills 144 B/thread to scratch (VGPR=64). One key per warp removes the spill (**VGPR=28, Scratch=0**) and
is bit-identical: each key's dot is still the sum of 128 products over 32 lanes × `float4`, the reduction tree /
head order / dst write are unchanged." `GFX906_LIDX_KVW=8` restores the upstream shape exactly; accepted values
1/2/4/8. `GFX906_LIDX_TRACE_LAUNCH=1` prints one line per launch (the witness that "one kernel launch per call"
actually holds).
Kernel geometry (`K_VECS_PER_WARP=1`): `block(32, 8)` = 8 warps, `K_VECS_PER_BLOCK = 8`, grid
`(ceil(n_kv/8), n_batch, n_stream)`. The scoring loop is `N_HEAD_INNER = n_head/4` heads at a time,
`q_vec = q_shared_f[i_head_inner][i_lane]` (one `float4` per lane = 128 dims per warp),
`qk[k] += q·k` via `ggml_cuda_mad`, then `warp_reduce_sum`, ReLU, `score_k += sum*w`, and the mask added at the
end: `dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv])`.
**Measured**: `128k/c=1 decode (tg128 @ d131072, R=8, palindrome ON OFF OFF ON, same build)`:
`layer split (PP8): 35.485 → 36.270 t/s (+2.21%)`; `TP2xPP4 (-sm tensor): 33.875 → 37.510 t/s (+10.73%)`;
`-d 0: both arms within noise`; `indexer per-call in the real graph: PP8 114.4 → 46.5 us, TP 302.8 → 48.8 us`
— "the 3× TP tax disappears". Merge, mainline: `35.375 → 36.305 (+2.63%)`, `-d 0 47.69 → 48.06 (+0.78%)`.
Bit-identical: greedy md5 `9707103272e78a36` / `797cdace5838f689` and PPL `6.4257 ± 1.06614` equal for `=8` vs
`=1`.
**Portability → vLLM: MED-HIGH.** Highest value/effort ratio in the indexer group: it is a **tile constant**
change with a register-pressure argument, bit-identical, and it gave **+10.73% on exactly the deployment shape we
care about (TP2×PP4)**. Port sketch: if vLLM's indexer kernel (Triton, in the Qwen4Exp AMD path) materialises `N`
keys per program, drop it to 1 and check `n_regs`/`n_spills` via `TRITON_PRINT_AUTOTUNING` or a HIP launch
attribute. Also copy the **launch-witness discipline**: assert one kernel per call, because the fork's own
`break`-vs-`return` bug silently issued several. Effort 0.5 d, risk LOW.

---

## 21. T16 — Per-iteration prompt budget + rotating slot order

**Commits**: `685189c8a`, `3bb3d56ee`, `810a3c8a6`, `605f358f2`, `0e9d411a6` (final: opt-in), merges
`5b9422ae3`/`f45c10529`/`1efcc85e6`. **File**: `tools/server/server-context.cpp` (+56).
**Mechanical**: llama-server's continuous batching used a **global** `n_batch` budget + a **fixed slot order**,
so one slot took the whole per-iteration budget: the others "(a) prefill 只拿到残羹（慢 2–2.5×）、(b) 每迭代只能塞进
1 个生成 token ⇒ 生成流被冻住". Two changes: `LLAMA_ARG_PROMPT_BUDGET` = prompt tokens per iteration (the commit
says outright: "**vLLM `max_num_batched_tokens` 等价物**"), and `iterate_rot(slots, off, cb)` which walks the
prompt pass from a rotating start so no slot starves. `budget = 0` must disable **both** (the first attempt left
the rotation unconditional, so "`=0` 与 `=1024` 完全一样 ⇒ T16 卡的 `env_off` … 都不成立").
Final default: **opt-in** (unset = upstream), deployment pins 1024.
**Measured**: `c=2 × 54k, budget=1024`: both prefill `895/927 → 925/959`, both decode `25–26 t/s` (upstream:
`1593/736` and **`1.81`**/`28.13`), whole-batch wall **105 → 64 s**. `c=8 × 128k` (deployment shape): burst
aggregate **0.538 → 1.191 t/s (+121%)**, wall **1905 → 859 s (−55%)**, steady decode aggregate
**20.72 → 29.39 (+42%)**; cost = 8-way simultaneous TTFT goes from staggered `89→286 s` to flat `~837 s`.
Single-stream no regression: "c=1 / 128k 冷 prefill 1339 t/s（未打补丁的参考构建 1338 t/s）".
Off-switch run: "`=0` 串行 57.1 s / 4.48 t/s、`=1024` 并行 36.6 s / 7.00 t/s". p66 `c=4×128k`: burst
`0.622→1.271 (2.04×)`, wall `822.8→402.9 s (−51.0%)`, steady `90.80→91.43 (REP=6, +0.5%)`.
**Portability → vLLM: LOW.** vLLM **is** the thing this is imitating: `max_num_batched_tokens` plus a fair
scheduler. The only action is to confirm our `max_num_batched_tokens` is not set so high that one long prompt
monopolises an iteration in a c=4/8 128k benchmark — i.e. set it explicitly (e.g. 1024–2048) for the concurrency
tests. Effort 0, and it is a **measurement-protocol requirement** rather than a port.

---

## 22. Diagnostics (layer g) — worth stealing for our benchmark rig

| Tool | Env | What it does |
|---|---|---|
| Repack dispatch counter | `GGML_REPACK_STATS=1` | counts repacked `mul_mat` calls at exit — "`buffer` 叫 `_Repacked` 只证明加载器把权重放进去了，不证明内核是那样读的" |
| Q8 shape dispatch dump | `GFX906_Q8_SHAPE_DEBUG=1` | `[q8-shape] <name> ne00= ne01= mode=` for the first 40 tensors |
| Per-tensor split table | `GFX906_SPLIT_DIAG` | axis, per-device shard `ne`, shard row bytes with a `mis64` marker (S8) |
| cpy path stats | `GGML_META_CPY_STATS=1` (stderr) | which copy path a stage boundary took |
| Fused-hit tallies | `GFX906_HC_DEBUG`, `GFX906_ELEM_CHAIN_DEBUG`/`_MISS`, `GFX906_F32_DEBUG` | per-eval hit/veto counts per fusion branch (bounded) |
| Op-level graph dump | `GFX906_DUMP_GRAPH=1` | every node reaching the CUDA dispatcher (op, ne, src0 op, name, edges) — "the only reliable way to see which elementwise chains actually exist per layer"; bounded to 60000 lines, host-only, capture-safe |
| Launch trace | `GFX906_LIDX_TRACE_LAUNCH=1` | one line per indexer launch (asserts one kernel per call) |
| Sparse-attn witness | (always) | one line saying whether the sparse path engaged **and, if not, why** — the fork added the second half because "G5（生效证据）在浅上下文只能得到空输出，被判成'开关没生效'——这是假阴性" |

The **decline-witness pattern** (a single `decline_reason()` function that is both the gate and the log message,
so they cannot drift) is the most transferable idea in this section.

---

## 23. Cross-cutting lessons (each one cost the fork a commit)

1. **Under HIP graph replay, removing a launch is worth ≈ nothing.** Three independent measurements:
   GLU-q8-emit "quantize_q8_1 4073→3291 launches … yet tg128 palindrome neutral"; down-reduce "launch removal
   + [2560×10] intermediate traffic is sub-noise"; E17.6 "−0.25 ms of GPU work … wall clock neutral". Fusion
   value must come from **kernel time or memory traffic**, never from launch count.
2. **`__gfx906__` is only defined in the HIP device pass.** Guarding a whole `.cu` (host dispatch included) with
   it silently compiles the file away — `gfx906-f32.cu.o` was 1.5 KB and the family "was DEAD CODE" for a week
   of measurements. Guard kernel **bodies** only; gate the arch **at runtime** (`GGML_CUDA_CC_IS_GCN`).
3. **Template semantics are not portable between code bases.** `<ROWS,NWAVES>` means ROWS rows/block here and
   `ROWS*NWAVES` rows/block in furnace; copying furnace's grid wrote only half the rows and produced PPL 111/NaN.
4. **A "clean-looking" benchmark can hide corruption.** Three separate +2.9…+3.2% results were retracted as
   artifacts of out-of-range/garbage data (`08ec36f31`, `4cde92f81`, `740df6643`). Always pair a speed number with
   a bitwise/PPL check *on the same arm*.
5. **Bound-mask with the scale, not a branch.** The GEMV zeroes a dead row's f16 scale (`d & rmask`) instead of
   predicating the loads — cheap and it keeps the loop branch-free.
6. **Zeroing the scale is only safe where zero means zero.** MXFP4's `e == 0` decodes to 2⁻¹²⁷, so the checked
   path must zero the payload too; the code says so explicitly.
7. **Grouped/early-write fusions must respect the allocator's liveness model** (T1.4 and T7 both): writing a
   member's output at the head's position extends its live range backwards, and ggml's planner does not know.
   The fork's fixes: require graph adjacency, or range-check the index tensor against every node in between.
8. **Witness or it did not happen.** Every switch has a one-shot log line and a counter, and the decline case is
   logged with a reason. `GGML_REPACK_STATS`, `GFX906_LIDX_TRACE_LAUNCH`, `[repack-moe-fusion]`, `[gdn-gather]`,
   `[T16] prompt budget = …`.
9. **Measurement protocol**: interleaved **palindrome** arms (ON OFF OFF ON) on the same build, `R=8`, `-r 3`,
   paired per-run values reported, effect accepted only beyond the noise σ; PPL acceptance band **±0.23** on
   `-b1`/`-b8`; greedy md5 for bitwise claims; `-lm mmap` vs `-lm dio` changes the noise floor (and the load
   time by 4×).
