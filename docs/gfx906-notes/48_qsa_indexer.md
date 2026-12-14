# 48 — QSA indexer projection at 8 rows: the c8-only `triton_matmul` fall-off and the skinny-GEMM row cap

Owner: `qsa-indexer` (delegated by `lead`). Date: **2026-12-15**, Asia/Shanghai.
Tree: `gfx906-vllm` @ `gfx906-opt`. Frozen build: engine sources `a154805d8d`
(`_C.abi3.so` `b4fe2226cb37…`, `_rocm_C.abi3.so` `3907faadd49c…`); the fix is **Python-only**
(`csrc/` diff since the build is empty). Traces: `/tmp/pd` (boot 01:02–01:09, engine code
`a154805d8d`, HEAD `f8aaab7400…`), copies in `results/2026-12-14/decode_profile/`.
L1: `scratch/qsa_l1.py` → `results/qsa-indexer/` (one leased MI50, PROBE lane).
e2e: `bench/quick_probe.py` row(s) in `results/scoreboard.csv`; provenance in §6.

Status: **L1 measured and PASS (§3–§4). e2e (§5–§7) is measured on the probe boot that immediately follows this commit; those sections and the workspace mirror are filled by the docs-only commit that follows it** (same pattern as notes 46/47; the code commit SHA is recorded there).

---

## 0. TL;DR

* The 12 × `triton_matmul_kernel` at 112.3 µs = **1.35 ms/step at c8** are the **QSA indexer
  qk projection** `index_qk_proj` in the 12 indexed-attention layers (3, 7, …, 47): a
  **`ReplicatedLinear(2560 → 640)`**, weight **BF16/unquantized** in the GGUF (not Q8_0),
  packed `[query 512 | key 128] × 2560`, replicated on every rank.
* It never enters `gguf.py`: the load path puts it in `unquantized_modules`, so it is an
  `UnquantizedLinearMethod` → `rocm_unquantized_gemm` → `_gfx906_unquantized_gemm_impl`
  (`vllm/model_executor/layers/utils.py:664`). That dispatcher gives **`n == 1` → LLMM1**
  (`LLGemm1_kernel`, 6.7–7.6 µs), **`2 <= n <= 4` → `_small_m_gemv`** (12.9–13.1 µs), and
  **`n = 5..16` → `triton_matmul`** (112.1–113.8 µs). The c8 branch is the `2 <= n <= 4`
  row cap at `utils.py:709` pre-fix (`:711` post-fix); the `n <= 16 and not on_gfx9()`
  branch right below (`utils.py:720` pre-fix, `:722` post-fix) is reached because `_ON_GFX9`
  in `platforms/rocm.py:247` lists only gfx90a/942/950, so it is False on gfx906.
* Why `triton_matmul` is slow at exactly 8 rows: its grid is
  `cdiv(M, BLOCK_SIZE_M) × cdiv(640, 64)` with `BLOCK_SIZE_M = min(16, next_pow2(M))` =
  **10 CTAs total** (2 warps each) on a 60-CU MI50 — 10/60 CUs busy; each CTA runs 40
  K-iterations of an 8×64×64 `tl.dot`. `_small_m_gemv` instead launches one 4-warp CTA per
  output row (640 CTAs) and loads each weight row once for all token rows.
* **Fix (a): extend the skinny path's row range to 8 rows** — new default-OFF env
  `VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M` (default **4** = bit-for-bit the old dispatch; **8** =
  5..8 rows ride `_small_m_gemv`). Shape guard (`k >= 2048 or (k >= 512 and m >= 1024)`)
  unchanged; the indexer shape (640×2560) passes on `k = 2560`. Files:
  `vllm/envs.py`, `vllm/model_executor/layers/utils.py`,
  `tests/models/qwen4_exp/test_low_latency_gemm.py`; **+104 / −7 lines** across the 3 code files.
* **L1** (real `blk.3.indexer` q/k weights from GGUF shard 4): n=8 cold-L2 in-graph marginal `_small_m_gemv` **17.9 µs** vs `triton_matmul` **106.5 µs** (trace 112.7) vs `_hc_gemv` 18.2 vs rocBLAS 115.8; dispatch trace confirms n=1 `LLGemm1`, n=2/4 `_small_m_gemv`, n=8 default triton → n=8 `MAX_M=8` gemv, n=16 triton.
  Numerics at n=8: real weights gemv-vs-triton `max_rel_peak` 6.6e-5, elementwise relative ≤ 6.0e-4, L2 6.0e-6, ≤ 7 fp16 ULP on 0.3 % of elements; vs fp32 ref gemv 3.3e-5 vs triton 6.6e-5 → gemv slightly closer; all ≤ 2e-3.
* **e2e** (`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`, two-flag base, same `.so`): **pending — see the docs-only follow-up commit** (boot row + 2 attach rows + `reval2_numerics --tag qsa-maxm`).
* **Adoption: pending the e2e row; recommendation in §7 (filled by the follow-up docs commit).**

---

## 1. The dispatch: where 8 rows leaves the skinny path

### 1.1 The tensor and its load path (why it is an unquantized fp16 GEMM)

| fact | evidence |
|---|---|
| Model: hidden 2560, 48 layers, **12 indexed-attention (QSA) layers** at 3,7,…,47 | `tests/gfx906/test_qwen38_gguf_static.py:163-199`; `qwen4exp` GGUF metadata |
| Indexer heads: `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128` → out width (4+1)×128 = **640** | same test; `qsa_indexer.py:104-108` |
| `QSAIndexer.project()` calls `self.index_qk_proj(hidden_states)` — a `ReplicatedLinear(2560 → 640, bias=False)` | `vllm/models/qwen4_exp/amd/qsa_indexer.py:119-125, 174-181`; constructed at `qsa.py:759-767` |
| GGUF stores the two halves **BF16, unquantized**: `blk.N.indexer.q_proj.weight` dims `(2560, 512)`, `k_proj.weight` dims `(2560, 128)`, ggml type 30 (BF16); read directly from shard 4 | GGUF header scan of `Qwen3.8-Flash-Next-Q8_0-0000{4,5,6}-of-00006.gguf` (all 12 layers) |
| Adapter packs them `torch.cat([q, k], dim=0)` → `[640, 2560]` fp16 (`index_qk_proj.weight`) | `gguf_adapters/qwen4_exp.py:403-425, 466-473` |
| Loader derives `unquantized_modules` from the tensor types (`F32`/`F16`/`BF16` → skip) → `GGUFConfig.get_quant_method` returns **`UnquantizedLinearMethod()`** | `model_loader/gguf_loader.py:292-296, 308`; `quantization/gguf.py:942-950` |
| `UnquantizedLinearMethod.apply` calls `self._gemm_impl(layer, x, weight, bias)` where `_gemm_impl = dispatch_unquantized_gemm("auto")` → `rocm_unquantized_gemm` → `rocm_unquantized_gemm_impl(x, weight, bias)` → on gfx906 `_gfx906_unquantized_gemm_impl` | `linear.py:180, 227-237`; `layers/utils.py:734-738, 871-929` |

So the projection is **not** a Q8_0 GEMV and does **not** touch `gguf.py`'s `_mmvq_safe_batch` /
multivec switches: it is one of the few fp16 unquantized linears in the decode graph (the
others are intercepted: HC mixes by `Qwen4ExpHCGemvMethod`, router/shared-expert gate by the
thin GEMV; GDN `out_proj` is handled by `gguf.py`'s own `VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV`
switch and shows up as the 36-call rocBLAS `Cijk_..._MT64x64x16_SN_APM1_AF0EM1` kernel).

### 1.2 The row-count switch in `_gfx906_unquantized_gemm_impl`

`vllm/model_executor/layers/utils.py` (`n` = `x.reshape(-1, K).shape[0]`, `m = weight.shape[0]`,
`k = weight.shape[1]`):

| n (rows) | condition (file:line, pre-fix) | path / kernel | in the trace (12 indexer calls/step) |
|---:|---|---|---|
| 1 | `utils.py:687-698`: `x.dtype in [fp16, bf16] and bias is None and weight.is_contiguous() and m % 4 == 0 and n == 1 and k <= 8192 and k % 8 == 0 and not gfx906_bf16` | `ops.LLMM1(weight, x, 4)` → `LLGemm1_kernel<c10::Half, 4>` | **c1**: 12 × 7.05–7.57 µs = 0.085–0.091 ms/step |
| 2–4 | `utils.py:706-718`: `VLLM_QWEN4EXP_SMALL_M_GEMV` (default 1) and **`2 <= n <= 4`** (`:709`) and fp16 and `k <= 8192` and `x_view.stride(1) == 1` and `(k >= 2048 or (k >= 512 and m >= 1024))` | `_small_m_gemv` → `_small_m_gemv_kernel` (Triton, `NUM_M = n`, one CTA per output row) | **c4**: 12 × 12.90–13.14 µs = 0.155–0.158 ms/step |
| **5–16** | `utils.py:720-726`: `n <= 16 and not on_gfx9() and not gfx906_bf16` | `triton_matmul` → `triton_matmul_kernel` (64-wide `tl.dot` tiles) | **c8**: 12 × 112.1–113.8 µs = **1.345–1.365 ms/step** |
| >16 | fallthrough | `torch.nn.functional.linear` → rocBLAS | prefill (n=512/4096) |

`on_gfx9()` (`platforms/rocm.py:408`) is `_ON_GFX9` (`rocm.py:247`), which is
`any(arch in _GCN_ARCH for arch in ["gfx90a", "gfx942", "gfx950"])` — **False on gfx906** —
and `gfx906_bf16` is False for fp16, so for this fp16 weight the triton branch is exactly
**`5 <= n <= 16`**. The pre-fix row map is therefore: 1 → LLMM1, 2–4 → `_small_m_gemv`,
**5–16 → `triton_matmul`**, >16 → rocBLAS. `n = 8` sits in the middle of the third band.

Trace evidence (per-rank torch-profiler totals over the 15-step profile window, 12 calls/step
= 180 calls; `/tmp/pd/B{1,4,8}_dp0_pp0_tp{0..7}_*profiler_out.txt`):

| cell | kernel | calls/15 steps | per-call µs (rank min–max, median) | per-step ms (rank min–max) |
|---|---|---:|---|---|
| c1 (B1) | `LLGemm1_kernel<c10::Half, 4>` | 180 | 7.05–7.57 (median 7.25) | 0.085–0.091 |
| c4 (B4) | `_small_m_gemv_kernel.kd` | 180 | 12.90–13.14 (median 12.95) | 0.155–0.158 |
| c8 (B8) | `triton_matmul_kernel.kd` | 180 | 112.05–113.77 (median 112.31) | **1.345–1.365** |

Each cell has exactly one of the three kernels at 180 calls and none of the other two, so
the 12 calls/step are the same projections switching kernel at each batch size. The same 12
calls are the only `triton_matmul` instances at c8 (`adjust_B8.txt`: 12.0 calls, 112.29 µs,
1.347 ms in `gemm_dense`, rank 0); the per-rank spread is <1 % at c4/c8 and ~7 % at c1.

Why `_small_m_gemv` at c4 is 13 µs while `triton_matmul` at c8 is 112 µs (8.7× for 2× the
rows): `triton_matmul_kernel` is tuned for big-M tiles:
`BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=1, num_warps=2` (`utils.py:35-43`) with
`BLOCK_SIZE_M = min(16, next_pow2(M))` (`utils.py:50-51`). At M=8, N=640 that is
`cdiv(8,8) × cdiv(640,64) = 1 × 10 = 10 CTAs` — only 10 of the 60 CUs are occupied, and each
CTA executes 40 sequential K-blocks of an 8×64×64 `tl.dot` (gfx906 has no MFMA; `tl.dot`
lowers to FMA/dot2 chains). `_small_m_gemv_kernel` (`utils.py:139-162`) launches
`grid = (weight.shape[0],) = 640` CTAs of 4 warps (≈10.7 CTAs/CU), loads each 2560-wide
weight row once into registers and reuses it across `NUM_M` token rows with fp32
accumulation (`enable_fp_fusion=False`), which is why the c4 call is 13 µs and why the cost
grows only ~linearly in `n` up to the register limit.

`notes/31` §9.1 #9 already listed this switch as *">4 side is a plain GEMM, not obviously
slow"*; the c8 trace shows that judgement was wrong for the 640×2560 shape (the >4 side is
8.7× slower than the c4 kernel and 15.5× slower than LLMM1).

---

## 2. The fix: extend the shared-weight GEMV's row cap

`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M` (int, default **4**): the upper bound of the existing
`_small_m_gemv` branch.

```python
# vllm/model_executor/layers/utils.py (post-fix)
if (
    envs.VLLM_QWEN4EXP_SMALL_M_GEMV
    and on_gfx906()
    and 2 <= n <= envs.VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M
    and x.dtype == weight.dtype == torch.float16
    and bias is None
    and weight.is_contiguous()
    and k <= 8192
    and x_view.stride(1) == 1
    and (k >= 2048 or (k >= 512 and m >= 1024))
):
    out = _small_m_gemv(x_view, weight)
```

`vllm/envs.py`: the `TYPE_CHECKING` annotation and the `environment_variables` entry
(default `"4"`). `tests/models/qwen4_exp/test_low_latency_gemm.py`: three tests —
`test_small_m_gemv_max_m_rows` (tokens 5/8 × the 7 shapes of the existing 2–4-row matrix),
`test_small_m_gemv_default_cap_keeps_8_rows_on_triton` (default 4 preserves the old
dispatch), `test_small_m_gemv_max_m_opt_out` (`SMALL_M_GEMV=0` still wins over `MAX_M=8`).

**Why this shape of fix.** The regression is not indexer-specific: any fp16 unquantized
linear of 5–8 rows in a decode graph falls through to `triton_matmul`'s 10-CTA grid because
the row cap is 4. The row cap is the lever; the indexer is the one tensor in this model that
exercises it at c8. A `qsa_indexer.py`-local override would special-case one module and leave
the same cliff for the next fp16 linear; extending the general branch keeps one dispatch
table. The alternatives were rejected on measured grounds: `LLMM1` is single-row by
construction (`csrc/rocm/skinny_gemms_llmm1.cu:263` `TORCH_CHECK(N == 1)`, needs a csrc
change); the Q8 multivec/grouped path does not apply to an fp16 weight; rocBLAS `F.linear`
is the >16-row path and is slower than `_small_m_gemv` at 8 rows (L1 §4); the wide
`_hc_gemv` kernel from `low_latency_gemm.py` is the same algorithm with 1–2 warps and is not
faster (L1 §4).

**Blast radius.** `MAX_M` only affects the `5..8`-row band when the env var is set. At the
default of 4 nothing changes anywhere (the expression is `2 <= n <= 4` as before). At 8, only
fp16 unquantized linears with `bias is None`, contiguous weight, `k <= 8192`, non-bf16 and
the shape guard ride the new band. In the shipped model the only such tensor reached at
n=8 is the 12× indexer projection (trace: exactly 12 `triton_matmul` calls/step at c8, and the
c1/c4 traces show the same 12 calls switching kernel; every other n=8 GEMM is either Q8 MMVQ
(gguf.py), an HC/router overlay, or the GDN `out_proj` rocBLAS call). `n = 1` (LLMM1) and
`n = 2..4` (`_small_m_gemv`) are untouched, so **c1/c2/c4 are unchanged by construction**;
`n > 16` (prefill 512/4096, chunked prefill) is untouched, so **prefill/TTFT are unchanged
by construction**. c5–c7 ride the same 5–8-row band: with the trace/reference grid
`[1,2,4,8]` they replay the `[8]` graph (n=8); with the lead-adopted split grid
`[1,2,3,4,5,6,7,8]` (E+7, notes/36) c5/c6/c7 run n=5/6/7 — every one of those is
inside `2..8`, so `MAX_M=8` covers c5–c8 in both grids. The wider 5–8-row band's shape guard is checked at n=8 in L1 §4
(secondary shapes) so raising the cap does not regress the other shapes in the test matrix.

---

## 3. L1 — numerics at n=8 and n=4

`scratch/qsa_l1.py`, one leased MI50, PROBE lane. **Real weights**: `blk.3.indexer.q_proj`
(512×2560) + `k_proj` (128×2560), BF16, read from GGUF shard 4 and packed/rounded to fp16
exactly as the loader does (`[640, 2560]`, std 0.0286, absmax 0.72). Input `x ~ N(0,1)` fp16,
`out` std ≈ 1.4. Compared: `_small_m_gemv` (env `MAX_M=8`) vs `triton_matmul` (env
`MAX_M=0`), and both against an fp32 reference (`F.linear(x.float(), w.float())`, rounded to
fp16 for the close test). `max_rel_peak = max|a−b| / max|ref|`; `max_rel_elem` = max
elementwise relative error over elements ≥ 5 % of peak; ULP = fp16 integer distance,
same-sign pairs only.

| weights | n | out std | gemv−triton max_abs | max_rel_peak | max_rel_elem | rel_L2 | max ULP (same-sign) | fp16 elements differing | vs fp32: gemv max_abs | vs fp32: triton max_abs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real `blk.3` q+k | 4 | 1.439 | 2.44e-4 | 4.02e-5 | 6.06e-4 | 5.03e-6 | 1 | 0.4 % | 2.44e-4 | 2.44e-4 |
| real `blk.3` q+k | **8** | 1.400 | **4.88e-4** | **6.62e-5** | **5.99e-4** | **5.98e-6** | **7** | **0.3 %** | **2.44e-4** | 4.88e-4 |
| random | 4 | 1.031 | 1.95e-3 | 5.00e-4 | 9.69e-4 | 4.24e-5 | 1 | 0.5 % | 2.44e-4 | 1.95e-3 |
| random | **8** | 1.012 | 4.88e-4 | 1.29e-4 | 9.40e-4 | 1.25e-5 | 3 | 0.3 % | 4.88e-4 | 4.88e-4 |

(Real weights: `max_rel_peak = max_abs / max|ref|`; random weights have the same out std, 1.0–1.4.
Both kernels are fp16 output from fp32 accumulation, so `max_abs` sits below the fp16 ULP of the
output scale (ULP at 1.0 is 9.8e-4; the observed max_abs is 4.9e-4 at out std 1.4). The only
differences are the K-reduction order: `_small_m_gemv` reduces one 4096-wide fp32 sum per output,
`triton_matmul` accumulates 40 `tl.dot` 64-wide K-blocks in fp32. The 7-ULP maximum is on small
same-sign outputs, where an fp16 ULP step is tiny; the absolute bound is the `max_abs` column.)

Bound: the gate is the Q8-family bound **max_rel ≤ 2e-3**. Interpretation: **PASS.** Real-weight n=8: gemv-vs-triton `max_rel_peak` = **6.6e-5** (0.0066 % of peak), elementwise relative
error ≤ **6.0e-4**, L2 relative difference 6.0e-6; only 0.3 % of fp16 outputs differ and by ≤ 7 ULP.
All are below the **2e-3** Q8-family bound — the elementwise bound by 3×, the peak bound by 30×.
Against the fp32 reference, `_small_m_gemv` is in fact *more* accurate than `triton_matmul` at
n=8 (max_abs 2.44e-4 vs 4.88e-4, rel_L2 2.6e-6 vs 5.5e-6); at n=4 the two are identical in
the aggregate and triton's max_abs is the larger one on the random matrix (1.95e-3). The
change is **not bit-identical** (different reduction order → different fp16 rounding on 0.3 %
of elements), which is why it stays behind a default-OFF env flag rather than landing as a
silent dispatch change; the difference is at the same scale as the two implementations'
distance from the fp32 reference.

---

## 4. L1 — timing at n=8 (`_small_m_gemv` vs the alternatives)

`scratch/qsa_l1.py`: **cold-L2 in-graph marginal cost**, the same method as note 46 §2: a
HIP graph is captured with `n_hi = 24` vs `n_lo = 6` sequential calls, each call using one of
12 distinct 3.28 MB `[640,2560]` fp16 weights (39 MB working set > 4 MB L2), replay is
event-timed (median of 30), and the marginal is `(t_hi − t_lo) / (n_hi − n_lo)`. This is the
right quantity to compare against the in-step trace numbers (which also read each weight
from HBM once per step). Eager event time over one pass of the 12 weights is shown for
reference (launch-bound floor ≈ 4–5 µs).

Primary shape 640×2560:

| n | arm | graph marginal µs/call | eager µs/call (host-bound) |
|---:|---|---:|---:|
| 8 | **`_small_m_gemv`** | **17.9** | 42.3 |
| 8 | `triton_matmul` | 106.5 | 113.5 |
| 8 | `_hc_gemv` wide | 18.2 | 46.5 |
| 8 | rocBLAS `F.linear` | 115.8 | 119.1 |
| 8 | dispatch, default (`MAX_M=4` → triton) | 101.9 | 111.0 |
| 8 | dispatch, `MAX_M=8` → gemv | 17.5 | 69.9 |
| 4 | `_small_m_gemv` | 10.6 | 43.6 |
| 4 | `triton_matmul` | 73.9 | 81.2 |
| 4 | `_hc_gemv` blocked | 11.8 | 51.2 |
| 4 | rocBLAS `F.linear` | 115.8 | 119.1 |
| 1 | LLMM1 (`ops.LLMM1`) | 6.0 | 10.3 |
| 1 | `triton_matmul` | 60.1 | 70.4 |
| 1 | `_hc_gemv` blocked | 5.8 | 51.2 |
| 1 | rocBLAS `F.linear` | 115.7 | 118.8 |

The eager column includes Python/launch overhead (≈ 25–30 µs/call for the Triton arms on this
host) and is not what the decode step pays: every decode step is a FULL cudagraph replay,
so the graph capture runs the Python dispatch once and the replay pays only the kernel node —
the graph-marginal column is the right pricing. The dispatch rows also carry the Python env
lookups, visible only under eager. The kernel-choice conclusion is unchanged either way:
`_small_m_gemv` is the fastest existing kernel at n=8 (`_hc_gemv` wide is the same algorithm
with 2 warps and 18.2 µs; rocBLAS is 6.5× slower).

The c1/c4 anchors are consistent with the trace (graph marginal 6.0 / 10.6 µs vs trace
7.3 / 13.0 µs at n=1 / n=4; the trace includes the graph node cost), which validates the
harness; the n=8 row is the prediction for the c8 step.
Predicted c8 delta = 12 × (triton − gemv): **1.06–1.13 ms** → predicted `step_c8` **54.45–54.52 ms** from 55.580. Break-down:
graph marginals 12 × (106.5 − 17.9) = 1.06 ms; scaling by the c4 trace/graph ratio
(13.0/10.6 = 1.23 → in-step gemv ≈ 22.0 µs) gives 12 × (112.7 − 22.0) = 1.09 ms; adding the
c8 node cost (trace 112.7 − graph 106.5 = 5.8 µs → in-step gemv ≈ 23.7 µs) gives 1.07 ms;
if in-step gemv is only 18.9 µs (triton ratio 1.06) the saving is 1.13 ms. The ≤ 54.5
acceptance line is therefore **at the edge** of the predicted interval — the ≥ −0.4 ms cut
rule passes with a 2.6–2.8× margin, and c1/prefill do not move by construction.

Secondary shapes at n=8 (row-cap shape-guard check; 8 distinct weights, `n_lo=3, n_hi=9`):

| N×K | n=8 dispatch with `MAX_M=8` | gemv-vs-triton max_abs / max_rel_peak | `_small_m_gemv` graph µs | `triton_matmul` graph µs | rocBLAS graph µs |
|---|---|---:|---:|---:|---:|
| 640×2560 (indexer) | `_small_m_gemv` | 4.88e-4 / 6.6e-5 | **17.9** | 106.5 | 115.8 |
| 2560×3072 (GDN out-proj shape) | `_small_m_gemv` | 1.95e-3 / 4.1e-4 | 71.9 | 142.5 | 382.5 |
| 512×2560 (MoE router) | `_small_m_gemv` | 4.88e-4 / 1.33e-4 | 18.9 | 97.5 | 115.7 |
| 16×2560 (GDN a/b) | `_small_m_gemv` | 2.44e-4 / 8.7e-5 | 7.3 | 91.4 | 113.3 |
| 128×8192 (K boundary) | `_small_m_gemv` | 3.05e-5 / 4.2e-6 | 16.1 | 344.9 | 407.7 |
| 10240×320 (HC up, small-K) | `triton_matmul` (guard excludes) | — | not dispatched | 27.6 | 81.5 |

Every shape that the unchanged shape guard admits at n=8 is faster on `_small_m_gemv` than on
`triton_matmul` (1.6×–21×) and on rocBLAS (3.5×–25×); the small-K HC-up shape stays on
`triton_matmul` as before (`k=320 < 512`). Raising the cap therefore needs no extra n=8 shape
guard; the 2560×3072 shape (2× faster, not 6×, because the per-row GEMV becomes compute-bound)
is the slowest of the admitted shapes and still wins. These secondary timings use random
weights, 8 distinct matrices and `n_lo=3, n_hi=9`, so they are relative comparisons only.

---

## 5. e2e — `bench/quick_probe.py`

**Pending** — filled by the docs-only follow-up commit: `quick_probe --label qsa-maxm --extra-env 'VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8'` boot row + 2 `--attach` rows, `scratch/reval2_numerics.py --tag qsa-maxm --reps 1` (prompt PPL, batch-1 repeat/canary, batch-8 decode PPL, coherence), compared against the `kfusion-gdn` reference row (c1 21.433, c8 55.580, agg 143.94, prefill 1666.5, TTFT@512 492.6).

---

## 6. Provenance

**Pending** — filled by the docs-only follow-up commit: boot HEAD + `env_sha`/`env_delta`/`flags_delta`, `binary_c` = `b4fe2226cb37`, `bin_stale=0`/`csrc_dirty_since_build=0` under the refined csrc-only rule, `git diff a154805d8d..HEAD -- csrc` empty, guard lines (`Model loading took`, `GPU KV cache size`, `Capturing CUDA graphs`, `Using [] all-reduce backends`), teardown (rocm 0 %).

---

## 7. Adoption recommendation

**Pending** — filled by the docs-only follow-up commit (recommendation will follow the measured c8 delta: adopt the env flag into the canonical block if c8 ≤ 54.6 ms and delta ≤ −0.8 ms with numerics/PPL clean; keep default 4 in code and, if adopted, run S3/S4 once on a milestone boot before making 8 the default).

---

## 8. Artifacts

* Trace evidence: `/tmp/pd/adjust_B{1,4,8}.txt`, `/tmp/pd/B{1,4,8}_dp0_pp0_tp{0..7}_*.profiler_out.txt`;
  copies in `results/2026-12-14/decode_profile/` (from the 01:02–01:09 profiler boot, engine
  code `a154805d8d`).
* L1: `scratch/qsa_l1.py` (probe), `scratch/qsa_run_l1.sh` (runner),
  `results/qsa-indexer/l1.json`, `results/qsa-indexer/l1_*.log`.
* Code: `vllm/envs.py` (`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M`),
  `vllm/model_executor/layers/utils.py` (`_gfx906_unquantized_gemm_impl`),
  `tests/models/qwen4_exp/test_low_latency_gemm.py`; code commit **recorded in the follow-up docs commit** (HEAD of this commit; subject `gfx906: extend the shared-weight small-M GEMV to 8 rows`).
* e2e rows: `results/scoreboard.csv` label **qsa-maxm**; run trace
  `results/quick_probe/<utc>-<mode>-<sha>.json`; server log `logs/ab/server-qsa-maxm-8100.log`; PPL/NLL `logs/reval2/numerics-qsa-maxm.json`; summary `results/qsa-indexer/e2e_summary.json`.
* Greedy/coherence: `reval2_numerics` 8×96-token coherence over 4 prompts (texts in `logs/reval2/numerics-qsa-maxm.json`); c8-vs-c1 first-divergence recorded there (baseline already diverges at token 4–51, not a gate).

---

## 9. Limits / what is not proven

* **Numerics are fp16-rounding-equivalent, not bit-identical**: `_small_m_gemv` reduces K in
  one 4096-wide fp32 sum per output while `triton_matmul` accumulates `tl.dot` in 64-wide K
  blocks; both round to fp16 once. The L1 table bounds the difference; the QSA indexer feeds
  RMSNorm+RoPE and integer top-k selection over the compressed keys, so a 1–ULP input
  difference can only matter at a top-k boundary. No full-matrix PPL/golden run was taken for
  this arm; the e2e evidence is the probe row plus the greedy-coherence check (no golden
  outputs in the probe). If the flag is adopted default-ON, run the S3/S4 (long-context QSA)
  cells once on a milestone boot per notes/38 §7.
* L1 timing is a cold-L2 microbenchmark of one kernel; it does not model the `[8]` graph's
  overlap/dispatch. The e2e delta is the authoritative number; L1 only says the new path is
  in the right cost class (≈ 8× cheaper per call).
* The 5–8-row band is verified for the shapes in §4; a new fp16 unquantized 5–8-row linear
  with a different shape should be checked against L1 before `MAX_M=8` is made default-ON.
* QSA indexer/O-proj prefill, attention kernels, `run_qsa_decode` (`VLLM_GFX906_QSA_FUSED_PREPARE=0`),
  and the MoE/HC/AR levers are out of scope and unchanged by this change.
