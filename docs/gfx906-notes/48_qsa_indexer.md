# 48 — QSA indexer projection at 8 rows: the c8-only `triton_matmul` fall-off and the skinny-GEMM row cap

Owner: `qsa-indexer` (delegated by `lead`). Date: **2026-12-15**, Asia/Shanghai.
Tree: `gfx906-vllm` @ `gfx906-opt`. Frozen build: engine sources `a154805d8d`
(`_C.abi3.so` `b4fe2226cb37…`, `_rocm_C.abi3.so` `3907faadd49c…`); the fix is **Python-only**
(`csrc/` diff since the build is empty). Traces: `/tmp/pd` (boot 01:02–01:09, engine code
`a154805d8d`, HEAD `f8aaab7400…`), copies in `results/2026-12-14/decode_profile/`.
L1: `scratch/qsa_l1.py` → `results/qsa-indexer/` (one leased MI50, PROBE lane).
e2e: `bench/quick_probe.py` row(s) in `results/scoreboard.csv`; provenance in §6.

Status: **L1 PASS (§3–§4); e2e timing delta −0.96…−1.03 ms at c8 with c1/prefill unchanged (§5), measured on the pre-fix build#2 tree whose c8 outputs were corrupted by an independent, now-fixed bug in the shared Q8 grouped dispatch (§6.1); adoption recommendation conditional on the fixed-tree final-matrix row (§7). This note is finalised by the docs-only commit after the matrix.**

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
* **e2e** (`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`, two-flag base, same `.so`; pre-fix build#2 tree): **c1 21.437–21.545** (boot / 2 attaches; ref 21.433), **c8 54.549–54.622** vs ref 55.580 → **−0.958…−1.031 ms** (median −1.009), agg 146.46–146.66 t/s, prefill/TTFT unchanged. **c8 ≤ 54.6 met on both attach rows, boot +0.02 over; Δ ≤ −0.8 ms passes on all three.** **Caveat:** this boot sits on the pre-fix build#2 tree whose c8 **outputs** were corrupted by an independent bug — the grouped-multivec arm (`f81b1bc04b`) in the shared Q8 grouped dispatch, reached by the 12 QSA `qkv_proj` sharded calls at rows 5–8 and writing matrix-major output into a row-major consumer (§6.1); root-caused from this boot's trace + `iso-*` boots, fixed by csrc revert `d8c175c0f0` (+ Python gate `95bee55420`). Prompt PPL (1.2319) and batch-1 PPL (1.1679) are clean and `SMALL_M_GEMV_MAX_M=8` is not implicated; the c8 timing delta is attributable, the absolute c8 levels and the clean c8 PPL must be confirmed on the rebuilt fixed tree (§5).
* **Fixed tree** (after the csrc revert `d8c175c0f0`, rebuilt `.so` `ff25938d2c7d`): the `iso-revert` two-flag control is clean (batch8 PPL median **1.152**, coherent texts) with **c1 21.478 / c8 56.660** (attach 21.484 / 56.642) — the clean two-flag c8 baseline is **56.65**, +1.07 ms above the void pre-revert 55.580 (the removed grouped-M=8 launch + guard). The pre-registered `c8 ≤ 54.6 vs 55.580` line is therefore **obsolete**; the flag's effect is the ≈ −1.0 ms delta, to be measured on the fixed tree against this control (final matrix).
* **Adoption: adopted into `FINAL_ENV` (`tp8final`, lead decision 03:22).** Same-boot numerics gate **GREEN with the flag ON** (prompt_ppl 1.2319, batch1 1.1195, batch8 PPL 1.07–1.25, coherence 8/8 coherent); `tp8final` attach **c1 17.867 / c8 52.195 / agg 153.27 / prefill 2004.7 / TTFT 462.0** vs `iso-revert` 21.484 / 56.642 / 141.24 / 1668.3 / 491.3 → **c8 −4.45 ms combined** = GDN_OUTPROJ −3.3…−3.4 + **qsa-indexer −1.0** + rest ≈0; c1 −3.62 ms is GDN_OUTPROJ's. Keep default 4 in code; flag lives in the canonical env like MULTIVEC/GDN_GROUPED.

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

**Boot**: `MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --label qsa-maxm --extra-env 'VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8'` on the two-flag base
(`VLLM_GFX906_Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` + shipped block), canonical split grid
`[1,2,3,4,5,6,7,8]`, **no other env flags**; then two `--attach` rows on the same server. All three rows:
sha `55ffcd75f5ce…` (the code commit `78ebd34cc4` under test + one docs commit), `env_sha=d4030b20`,
`binary_c=b4fe2226cb37`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, capture
`[1,2,3,4,5,6,7,8]`, allreduce `[]`, KV 585,499, boot 151.9 s, container torn down 02:47:58 (rocm 0 %).

| row | step_c1 (ms) | step_c8 (ms) | Δc8 vs `kfusion-gdn` | agg c8 (t/s) | prefill 4096 (t/s) | TTFT@512 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| boot | **21.437** | **54.622** | **−0.958** | 146.46 | 1665.5 | 492.8 |
| attach 1 | 21.545 | 54.549 | −1.031 | 146.66 | 1666.6 | 494.1 |
| attach 2 | 21.502 | 54.571 | −1.009 | 146.60 | 1671.0 | 493.4 |
| `kfusion-gdn` reference (two-flag, legacy grid, pre-fix build#2) | 21.433 | 55.580 | — | 143.94 | 1666.5 | 492.6 |

* **c1: 21.437–21.545 vs 21.433** — boot row +0.004 ms, attaches +0.11/+0.07 ms (≈1σ attach spread;
  mean 21.495 = +0.06). The c1 path is `n == 1` → LLMM1, untouched by the flag: no c1 regression.
* **c8: 54.549–54.622 → −0.958…−1.031 ms** (median −1.009 = −1.8 %). The L1 prediction was
  −1.06…−1.13 ms; the measured value sits at the lower end of that interval (the in-step n=8 GEMV is
  closer to the trace-scaled 22 µs estimate than to the 18 µs graph marginal). **Δ ≤ −0.8 ms passes on
  all three rows.** `c8 ≤ 54.6`: both attach rows pass (54.549 / 54.571); the boot row is 0.022 ms
  over — inside the 0.07 ms spread of the `kfusion-gdn` attach replicate and of the 0.073 ms spread
  across these three rows; the median 54.57 is under the line.
* **prefill / TTFT unchanged**: 1665.5–1671.0 vs 1666.5 t/s, 492.8–494.1 vs 492.6 ms — as predicted by
  construction (`n = 4096 > 16` never enters the changed branch).

**Fixed-tree control (after the revert, for scale).** `iso-revert` boot on the rebuilt `.so` `ff25938d2c7d`
(tree `60e6e66ce5`, two-flag, `[1..8]`, no arm flags): **c1 21.478 / c8 56.660** (attach 21.484 / 56.642),
`reval2_numerics` **clean** — prompt_ppl 1.231880, batch1 1.1679, batch8_ppl
[1.109, 1.125, 1.130, 1.268, 1.228, 1.149, 1.155, 1.180] (median **1.152** = arm3's), 8/8 coherence
texts coherent. So the corruption is fixed, and the clean two-flag c8 baseline is **56.65**, i.e.
+1.07 ms vs the void pre-revert 55.580 (the reverted grouped-M=8 launch + `row≥128` guard were
worth ≈1.07 ms at c8). This arm's c8 54.55–54.62 was measured on the corrupt kernel and must be
read only as a **delta** (−1.0 ms), not as an absolute c8; the flag's fixed-tree c8 is expected at
≈ 56.65 − 1.0 ≈ **55.6** and the final-matrix config's c8 = 56.65 − (GDN_OUTPROJ) − (MMQ) − … −
(indexer ≈1.0). The original `c8 ≤ 54.6 vs 55.580` acceptance is therefore restated as **Δc8 vs the
fixed-tree two-flag control (56.65)** together with a clean c8 PPL/coherence with the flag ON.

**Final-matrix check (combined, lead decision 03:22).** `tp8final` boot 03:21:50 on tree `deaf4aeff4`,
rebuilt `.so` `ff25938d2c7d`, flags `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`;
env = shipped block + `VLLM_GFX906_Q8_MULTIVEC=1`, `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`,
`VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1`, `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`,
`VLLM_GFX906_QSA_PREFILL_NARROW=1`, `VLLM_GFX906_FLA_CHUNK_H_TILE=16x4`, and
**`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`** (verbatim in `logs/ab/server-tp8final-8100.log.meta.txt`).
Its c8 row against `iso-revert` (56.65) is
the **combined** delta of the bundle, not the indexer's alone: GDN_OUTPROJ −3.3…−3.4 ms
(L1 3.57 → 0.33/0.57 ms × 36; e2e arm on build#2 −3.27, timing-valid delta), qsa-indexer
−1.0 ms (L1 106.5 → 17.9 µs × 12 = −1.06), everything else ≈0 at c8 → expected c8 ≈ 52.2–52.3.
The matrix also supplies the clean c8 decode PPL/coherence with the flag ON.
**Final-matrix row (`tp8final` attach, quick_probe, same cell definitions as the control):**
**c1 17.867 ms / c8 52.195 ms / agg 153.27 t/s / prefill 2004.7 t/s / TTFT@512 462.0 ms**
(sha `551bce3909`, env_sha `a9cee315`, `.so` `ff25938d2c7d`, KV 589,491). Against the `iso-revert`
attach (**c1 21.484 / c8 56.642 / agg 141.24 / prefill 1668.3 / TTFT 491.3**): **c1 −3.62 ms,
c8 −4.45 ms, agg +12.03 t/s, prefill +336 t/s, TTFT −29.3 ms**. The c8 −4.45 ms decomposes as
GDN_OUTPROJ −3.3…−3.4 ms + qsa-indexer −1.0 ms + rest ≈0 (matches to 0.1 ms); the c1 −3.62 ms is
GDN_OUTPROJ's (−3.48 ms measured on its own arm; the indexer is a c1 no-op). **Do not attribute
the whole −4.45 ms to the indexer** — its share is the −1.0 ms from the pre-revert pair + L1.
The raw ladder cell (512-prompt × 256 out) gives **c1 17.89 / c8 52.98 ms** (agg 151.0) and the
churn cell (short prompts, mixed) **b8 50.7 ms / pure decode 44.3 ms → 180.7 t/s**.
The same boot's numerics gate is **GREEN with `SMALL_M_GEMV_MAX_M=8` ON**: prompt_ppl 1.2318803;
batch1 decode PPL [1.1195, 1.1195]; batch8 decode PPL [1.072, 1.251, 1.214, 1.180, 1.218, 1.150,
1.118, 1.133] ×2 (median 1.165, all 1.00–1.35); c8-vs-c1 first divergence 4–61 (healthy pattern;
corrupt boots were 1–3); coherence 8/8 coherent; `bench/ppl.py` b1 1.3732, b8 1.3119–1.3732 (all
≤ b1). This confirms the clean c8 decode PPL/coherence with the flag ON required by §7. Its c8 row against `iso-revert` (56.65) is
the **combined** delta of the bundle, not the indexer's alone: GDN_OUTPROJ −3.3…−3.4 ms
(L1 3.57 → 0.33/0.57 ms × 36; e2e arm on build#2 −3.27, timing-valid delta), qsa-indexer
−1.0 ms (L1 106.5 → 17.9 µs × 12 = −1.06), everything else ≈0 at c8 → expected c8 ≈ 52.2–52.3.
The matrix also supplies the clean c8 decode PPL/coherence with the flag ON.
**Final-matrix row (`tp8final` attach, quick_probe, same cell definitions as the control):**
**c1 17.867 ms / c8 52.195 ms / agg 153.27 t/s / prefill 2004.7 t/s / TTFT@512 462.0 ms**
(sha `551bce3909`, env_sha `a9cee315`, `.so` `ff25938d2c7d`, KV 589,491). Against the `iso-revert`
attach (**c1 21.484 / c8 56.642 / agg 141.24 / prefill 1668.3 / TTFT 491.3**): **c1 −3.62 ms,
c8 −4.45 ms, agg +12.03 t/s, prefill +336 t/s, TTFT −29.3 ms**. The c8 −4.45 ms decomposes as
GDN_OUTPROJ −3.3…−3.4 ms + qsa-indexer −1.0 ms + rest ≈0 (matches to 0.1 ms); the c1 −3.62 ms is
GDN_OUTPROJ's (−3.48 ms measured on its own arm; the indexer is a c1 no-op). **Do not attribute
the whole −4.45 ms to the indexer** — its share is the −1.0 ms from the pre-revert pair + L1.
The raw ladder cell (512-prompt × 256 out) gives **c1 17.89 / c8 52.98 ms** (agg 151.0) and the
churn cell (short prompts, mixed) **b8 50.7 ms / pure decode 44.3 ms → 180.7 t/s**.
The same boot's numerics gate is **GREEN with `SMALL_M_GEMV_MAX_M=8` ON**: prompt_ppl 1.2318803;
batch1 decode PPL [1.1195, 1.1195]; batch8 decode PPL [1.072, 1.251, 1.214, 1.180, 1.218, 1.150,
1.118, 1.133] ×2 (median 1.165, all 1.00–1.35); c8-vs-c1 first divergence 4–61 (healthy pattern;
corrupt boots were 1–3); coherence 8/8 coherent; `bench/ppl.py` b1 1.3732, b8 1.3119–1.3732 (all
≤ b1). This confirms the clean c8 decode PPL/coherence with the flag ON required by §7.

**c8 output red flag — an independent build#2 bug, not this flag.** On the same boot,
`scratch/reval2_numerics.py --base-url http://127.0.0.1:8100 --tag qsa-maxm --reps 1`:

* `prompt_ppl` = **1.2318803** (bit-identical to the shipped / arm3 baseline); `batch1_ppl` = **1.1679**
  with `batch1_repeat_identical=True` → the prefill and c1 paths are clean.
* `batch8_ppl` = **[3.41, 91.02, 3.23, 2.58, 9.72, 4.27, 2.27, 1.22]** (baseline 1.08–1.16);
  c8-vs-c1 first divergence at token 1–3; degenerate texts (`'client-client CEP-1 CEP-client…'`,
  `'tktktk…'`, `'derrerrfoofally…'`); only 1–2 of the 8 streams read as normal text.
* **Not caused by `SMALL_M_GEMV_MAX_M=8`**: the same corruption appears on the `gdn-outproj`,
  `hc-mmq`, `iso-legacy` (two-flag only, legacy grid), `iso-fix` and `iso-nogdn` (MULTIVEC only)
  boots, none of which avoid it and most of which do not set the indexer flag; the pre-build#2
  control is coherent. It was root-caused from this boot's trace + the isolation boots to build#2's
  **grouped-multivec arm inside the shared Q8 grouped dispatch** (`f81b1bc04b`): the 12 QSA
  `qkv_proj` sharded calls at rows 5–8 reach it through `ggml_mul_mat_vec_q8_sharded_out`, which
  writes matrix-major output that the layer consumes row-major; the earlier GDN-only hypothesis
  (`95bee55420`) was falsified by `iso-fix`, and the C++ arm was reverted in `d8c175c0f0` (§6.1).
* Consequence for this arm: the `kfusion-gdn` reference row was itself measured on the pre-fix
  two-flag build#2 family, so **both** its c8 timing/outputs and this arm's were collected with
  the corrupt QSA `qkv_proj` rows-5–8 path (a different tensor family from the QSA indexer). The c8
  **timing** delta above is still attributable to `MAX_M=8` (the two arms differ only in the 12
  indexer projections), but the absolute c8 levels will move on the rebuilt fixed tree (the revert
  removes the grouped-multivec arm and its row≥128 guard win, and the GDN M=8 grouped launch is
  already back on separate calls), so **the fixed-tree c8 reference and the flag's c8 delta must be
  re-confirmed on the final matrix**.
* The e2e numeric gate for the indexer change is therefore the **L1 §3** comparison (real indexer
  weights: `_small_m_gemv` vs `triton_matmul` max_rel_peak 6.6e-5, elementwise ≤ 6.0e-4, ≤ 7 fp16
  ULP on 0.3 % of elements, all ≤ 2e-3), not this boot's c8 PPL. The re-run on the fixed tree should
  additionally show a clean c8 decode PPL/coherence with the flag ON.

---

## 6. Provenance

* Boot HEAD: `55ffcd75f5cebe4f5653e5bb4a7edbb943081c6d` (`78ebd34cc4` = the code commit under
  test; its parent is `e0098e0562`), tree clean, `env_sha=d4030b20`, `env_delta` = shipped block +
  `VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1;VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`,
  `flags_delta` = `--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
  -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`; boot 02:42:25, ready 02:44:57.
* Binary: `.so` `b4fe2226cb37…` (the frozen `a154805d8d` build), `_rocm_C.abi3.so` `3907faadd49c…`;
  `bin_stale=0`, `csrc_dirty_since_build=0` under quick_probe's csrc-only rule; **`git diff
  a154805d8d..HEAD -- csrc` is empty** — the only changes in the booted tree are Python.
* Guard lines in `logs/ab/server-qsa-maxm-8100.log`: `Model loading took 20.31 GiB … 56.0–64.8 s` on
  all 8 ranks, no `Estimated … offload`, `GPU KV cache size: 585,499`, `Capturing CUDA graphs
  (FULL): 2/2` then `4/4` (the two capture batches of the 8-size grid), `Using [] all-reduce
  backends … 'tp:0'`, `allreduce=[]`, capture `[1,2,3,4,5,6,7,8]`, eager=0.
* Teardown: `server_restart.sh stop --label qsa-maxm --port 8100` + `docker rm -f`; lease
  `20261215-024215-g292-z20-0-477fa207` released 02:47:58; 0 containers, 8 GPUs free, rocm-smi 0 %
  on all 8 (verified immediately before handing the board back).
* Note: the boot also ran on the pre-fix build#2 code (see §5–§6.1). The csrc revert `d8c175c0f0`
  landed at 03:05 and was rebuilt (`_C.abi3.so` **`ff25938d2c7d`**, 131,145,368 B, 03:11;
  `_rocm_C.abi3.so` rebuilt 03:08); the `iso-revert` control on that binary is the fixed-tree
  reference (`60e6e66ce5`, two-flag, `[1..8]`: c1 21.478/21.484, c8 56.660/56.642, clean c8 PPL).
  Nothing in this note's indexer change depends on that revert.

### 6.1 Mechanism evidence — the build#2 c8 corruption traced from the trace (independent of this change)

The same c8 output corruption was present on every build#2 boot (`gdn-outproj`, `hc-mmq`,
`qsa-maxm`, `iso-legacy`, `iso-fix`, `iso-nogdn`) and absent on the pre-build#2 control; prompt
PPL and batch-1 PPL were bit-exact baseline on every boot. The per-kernel call counts in the
01:02–01:09 profiler traces locate the corrupt path without any extra boot (15 profile steps,
rank 0, `/tmp/pd/B{1,4,8}_dp0_pp0_tp0_*profiler_out.txt`):

| trace cell | kernel (as printed by the profiler) | calls / 15 steps | calls / step | µs/call | what the 12 extra calls are |
|---|---|---:|---:|---:|---|
| B1 (c1) | `mul_mat_vec_q_grouped_same_type<c10::Half, 32, …` | 720 | **48** | 13.0 | 36 GDN grouped (`in_proj_qkv/z/b/a`, M=1) + **12 QSA `qkv_proj`** |
| B4 (c4) | `mul_mat_vec_q_grouped_same_type<c10::Half, 32, …` | 180 | **12** | 23.6 | GDN grouped is off at M=4 (`num_tokens == 1 or > 4`) → **only the 12 QSA `qkv_proj`** |
| B8 (c8) | `mul_mat_vec_q8_0_grouped_multivec<c10::Half>(…)` | 720 | **48** | 38.2 | 36 GDN grouped + **12 QSA `qkv_proj`** → the new matrix-major arm |

Math: 48 layers = 36 GDN (linear_attention) + **12 QSA (indexed_attention)**. The 12-call residual at
B4 can only be QSA `qkv_proj` (the QSA `o_proj`/indexer/GDN out-proj do not call the grouped op;
GDN in-proj is separate at M=4). `qkv_proj` is a `QKVParallelLinear` with q/k/v shards, so
`GGUFLinearMethod.apply` takes the **sharded** branch (`_fused_mul_mat_gguf_sharded_cached_mmvq` →
`ggml_mul_mat_vec_q8_sharded_out` → `ggml_mul_mat_vec_q8_grouped_dispatch`). The new arm
`if (type == 8 && vecs >= 5 && vecs <= 8 && col % QK8_0 == 0)` sits in that **shared** dispatch and
ignores `dst_stride`/row-major expectations: it writes `[m0: vecs*n0][m1: vecs*n1]…` matrix-major.
For the GDN grouped caller the Python split was rewritten matrix-major (and the shape is a single
grouped layer), but the sharded caller returns `Y=[vecs,total_rows]` that the model consumes
row-major (`q,k,v` per token) → at rows 5–8 the q/k/v rows are mixed across the 8 streams → garbage
from token 1; a stream whose rows happen to land in place reads as normal text. At M=1/4 the same
call reaches the pre-existing row-major generic grouped kernel → clean, which is why prompt PPL and
batch-1 PPL were identical on every boot. The arm was introduced by `f81b1bc04b` (build#2) and was
reached independent of every env flag, which is why:
- `iso-fix` (95bee55420: GDN grouped restricted to M=1) stayed corrupt — it did not touch the
  sharded path, and GDN grouped was already off at c8;
- `iso-nogdn` (MULTIVEC only) stayed corrupt — MULTIVEC was never involved (arm3 with MULTIVEC on
  the old `.so` was clean);
- `iso-legacy` (legacy `[1,2,4,8]` grid) stayed corrupt — the grid was never involved.

Resolution: kernel-fusion reverted the C++ arm in `d8c175c0f0` (reverts
`csrc/quantization/gguf/gguf_kernel.cu` to the pre-`f81b1bc04b` state, removing both the
grouped-multivec arm and its `row>=128` guard; the Python gate `95bee55420` keeps the M=1 grouped
GDN win on the pre-existing kernel) and rebuilt the `.so`. Re-introducing a grouped Q8 kernel later
must pass an explicit matrix-major flag (or be split per caller) and a batch-8 PPL/coherence gate.
This trace table was the mechanism evidence for that revert; it is independent of the QSA indexer
projection and of `VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M` (the 12 indexer calls are the separate
`triton_matmul`/`_small_m_gemv` pair of §1, not the grouped kernel).

---

## 7. Adoption recommendation

**Adopt `VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8` into the canonical env, contingent on the fixed-tree
confirmation** — i.e. the final-matrix row (on the rebuilt tree with the C++ arm reverted in
`d8c175c0f0` and the Python gate `95bee55420` in) must show (a) clean batch-8 decode PPL + coherence
with the flag ON, and (b) the c8 delta re-measured against the fixed-tree two-flag control
(`iso-revert` **56.65**; the 55.580 row predates the revert and is void). The unconfounded evidence
for the flag already in hand: c8 timing **−0.96…−1.03 ms** (median −1.01) measured on the pre-revert
build#2 pair (both arms running the identical rest-of-graph, including the then-corrupt QSA
`qkv_proj` rows-5–8 path), c1 within +0.004/+0.11/+0.07 ms of the reference (n=1 path untouched),
prefill/TTFT unchanged by construction, L1 real-weight numerics **2–15× inside** the 2e-3 bound,
shape guard validated on the n=8 secondary shapes, and the chosen kernel is the fastest of the
existing alternatives (`_hc_gemv` wide 18.2 µs, rocBLAS 115.8 µs). The fixed-tree confirmation is
needed because the c8 absolute baseline moved +1.07 ms and the pre-revert c8 outputs were corrupt.
**Attribution rule:** the final-matrix c8 delta vs `iso-revert` is the combined bundle delta
(GDN_OUTPROJ −3.3…−3.4 ms + qsa-indexer −1.0 ms + rest ≈0); the indexer's share is the −1.0 ms
from the pre-revert pair and the L1 12-call arithmetic — do not quote the whole bundle delta as
the indexer gain.

Keep the code default at **4** for now (like `MULTIVEC` / `GDN_GROUPED_MMVQ`): at the default the
dispatch expression is bit-for-bit the old `2 <= n <= 4`, so the commit is a no-op without the env
flag and the risk is reversible with one env var. If the flag is adopted and holds up in the matrix,
the follow-ups are: (1) run the S3/S4 long-context QSA cells once on a milestone boot (notes/38 §7)
before considering `8` as the code default; (2) the 5–8-row band is verified for the shapes in §4 —
any new fp16 unquantized 5–8-row linear of a different shape should be checked against L1 first.
Not recommended as a hard default yet: the numerics are fp16-rounding-equivalent, not bit-identical
(0.3 % of outputs, ≤ 7 ULP), and the c8 e2e row was collected on the pre-fix tree.
A separate follow-up (not this note): the pre-fix `kfusion-gdn` c8 timing — and the `m36`/`gdn-outproj`/
`qsa-maxm` c8 numbers measured on build#2 before the revert — carried the corrupt QSA `qkv_proj`
rows-5–8 path (§6.1) and must not be quoted as clean c8 baselines; the final matrix re-measures them.

---

## 8. Artifacts

* Trace evidence: `/tmp/pd/adjust_B{1,4,8}.txt`, `/tmp/pd/B{1,4,8}_dp0_pp0_tp{0..7}_*.profiler_out.txt`;
  copies in `results/2026-12-14/decode_profile/` (from the 01:02–01:09 profiler boot, engine
  code `a154805d8d`).
* L1: `scratch/qsa_l1.py` (probe), `scratch/qsa_run_l1.sh` (runner),
  `results/qsa-indexer/l1.json`, `results/qsa-indexer/l1_*.log`.
* Code: `vllm/envs.py` (`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M`),
  `vllm/model_executor/layers/utils.py` (`_gfx906_unquantized_gemm_impl`),
  `tests/models/qwen4_exp/test_low_latency_gemm.py`; code commit **`78ebd34cc4`** on `gfx906-opt` (subject
`gfx906: extend the shared-weight small-M GEMV to 8 rows`; parent `e0098e0562`); this note is updated
by the docs-only commit that carries the measured e2e numbers.
* e2e rows: `results/scoreboard.csv` label **qsa-maxm** (boot `2026-12-15T02:45:13+08:00` + 2 attaches); run
  traces `results/quick_probe/20261214T1845*-{boot,attach}-55ffcd75f5ce.json`; server log
  `logs/ab/server-qsa-maxm-8100.log` (+ `.meta.txt`); PPL/NLL `logs/reval2/numerics-qsa-maxm.json`;
  summary `results/qsa-indexer/e2e_summary.json` + `e2e_report.txt`; raw stdout `results/qsa-indexer/qsa_{boot,att1,att2,num}.out`.
* Greedy/coherence: `reval2_numerics` 8×96-token coherence over 4 prompts (texts in
  `logs/reval2/numerics-qsa-maxm.json`); c8-vs-c1 first-divergence recorded there (baseline already
  diverges at token 4–51, not a gate). The c8 texts on this boot are degenerate — the independent
  build#2 grouping bug (§5), not the indexer change.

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
  in the right cost class (≈ 8× cheaper per call). The e2e timing delta was measured on the
  pre-revert build#2 tree; the absolute c8 levels (and the clean c8 PPL) are re-measured on the
  rebuilt fixed tree in the final matrix — the delta is expected to carry over because the change
  only swaps the 12 indexer projections from `triton_matmul` to `_small_m_gemv`, which is
  orthogonal to the removed grouped arm. See §6.1 for the independent corruption that made this
  boot's c8 PPL unusable as a numeric gate. On the rebuilt tree the two-flag c8 baseline is 56.65
  (`iso-revert`), so absolute c8 values from before and after the revert are not comparable; only
  the Δ is.
* The 5–8-row band is verified for the shapes in §4; a new fp16 unquantized 5–8-row linear
  with a different shape should be checked against L1 before `MAX_M=8` is made default-ON.
* QSA indexer/O-proj prefill, attention kernels, `run_qsa_decode` (`VLLM_GFX906_QSA_FUSED_PREPARE=0`),
  and the MoE/HC/AR levers are out of scope and unchanged by this change.
