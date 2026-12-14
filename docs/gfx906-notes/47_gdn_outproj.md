# 47 — GDN `out_proj`: the 36-call fp16 rocBLAS GEMM (3.78 / 3.97 ms)

Owner: `gdn-outproj` (delegated by `lead`). Date: **2026-12-15**, Asia/Shanghai.
Tree: `gfx906-vllm` @ `gfx906-opt`; frozen build `a154805d8d`, `_C.abi3.so`
`b4fe2226cb37…` (unchanged by this lever — Python only). Numbers are measured
on the 8× MI50 box unless marked emulated; provenance in §8.

**Status: COMPLETE AND VALIDATED on the fixed binary (`ff25938d`, csrc revert
`d8c175c0f0`). Final-bundle row `tp8final` (fixed base + out_proj rows 1–8 +
SMALL_M=8 + HC/QSA/FLA prefill + two-flag base, `[1..8]`): c1 17.867 ms (−3.62
vs fixed control 21.484), c8 52.195 ms (−4.45 vs fixed control 56.642), batch-8
numerics GREEN (§6.6).** The build#2 arm row's c8 (52.314) is void (base was
batch-8 corrupt); c1 17.952 stands and is reproduced at 17.87 on the fixed
binary. L1 + L0 + CPU gate stand; rows-5–8 path L1-verified rocBLAS-equivalent
(§5.3) and e2e-coherent (§6.6).

**Question.** `notes/37` §5.1 and `notes/35` attribute **3.78 / 3.77 / 3.97 ms**
(c1/c4/c8) of the c1 decode step to 36 calls of
`Cijk_Alik_Bljk_HHS_BH_MT64x64x16_SN…` at 105–110 µs each. 36 = the 36 GDN
layers. Which layer is it, why is it on fp16 rocBLAS, and what is the cheapest
fix?

---

## 0. TL;DR

1. **It is the GDN `out_proj`** (36 calls/step), and the **immediate cause is a
   stale shape allowlist**, not the adapter alone: the tree already has a GDN
   out_proj fp16 row-GEMV hook (`gguf.py:1155`, upstream `fa9ec39a2b`, default
   ON), but it only accepts `(2560, 3072)` / `(2048, 4096)` = the **TP2 /
   unsharded** weight shapes. At the shipped **TP8** the per-rank weight is
   `(2560, 768)`, so the gate never fires and the layer stays on `x @ w.T`
   (rocBLAS fp16 GEMM, **37 GB/s** at 105 µs for 3.93 MB).
2. **The adapter is the upstream cause** of the fp16 weight:
   `gguf_adapters/qwen4_exp.py:325-343` dequantises the checkpoint's Q8_0
   `ssm_out` to fp16 before the value-head permutation (`value_heads_per_key=3`)
   because a value head *can* be narrower than a GGML block. Here
   `value_head_dim=128 = 4×32`, so the Q8_0 packed tensor can be block-permuted
   **exactly** (`notes/47` §2a, L0: max|Δw| = 0 over 4 layers × 2560 × 6144,
   all 8 TP8 rank slices equal; requantisation would even recover identical
   codes).
3. **Two candidate fixes, both Python-only** (L1 on real weights, §5:
   a 36-call chain of distinct tensors, CUDA-graph replay, rank 0):
   * **(a) Q8_0 block-permute (exact) + existing MMVQ** — exact checkpoint
     weights, no requantisation; M=1 0.291 ms (8.1 µs/call), M=4 0.471 ms,
     **M=8 1.052 ms (29.2 µs/call)** (MMVQ re-reads the weight per row).
     Numerics: output error is dominated by the **q8_1 activation quant**,
     L1 **5.3–5.5e-3 rel-L2** vs rocBLAS, max_abs 1.1–1.7e-2 (26× the fp16
     path's rounding error). Touches the adapter/qtype and the prefill path.
   * **(b) fp16 `_hc_gemv` row GEMV on the existing `(2560, 768)` weight,
     `num_warps=1`** — M=1 **0.325 ms (9.0 µs/call)**, M=4 0.418 ms,
     **M=8 0.565 ms (15.7 µs/call)**. Numerics: hc-vs-rocblas rel-L2
     **7e-6…1.6e-5, cos 1.00000000**, max_abs ≤ 4.9e-4; vs fp64 gold both
     rocBLAS and hc are 2.07–2.11e-4 (output fp16 rounding only).
     No weight/adapter/loader change; prefill untouched. **Chosen.**
4. Implementation: extend `_fused_mul_mat_gguf`'s allowlist to `(2560, 768)`,
   `rows ≤ 8`, behind a new **default-OFF** flag
   `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV` (the existing default-on flag keeps the
   upstream guard); shape-keyed `num_warps=1` for `(2560, 768)` in
   `_thin_gemv_ladder` (the default 4-warp ladder runs the M=8 wide kernel at
   43.5 µs/call → 1.57 ms/step). Files: `gguf.py` + `envs.py` +
   `low_latency_gemm.py` (5 lines). A boot without the env var behaves as today.
5. **e2e, final bundle on the fixed binary (§6.6): c1 17.867 ms, c8 52.195 ms,
   agg 153.27 t/s** vs fixed-base control `iso-revert` (21.484 / 56.642 /
   141.24) → **c1 −3.62 ms (−16.8 %), c8 −4.45 ms (−7.9 %), agg +12.0 (+8.5 %)**;
   prefill 2004.7 t/s (+20.2 %), TTFT@512 462.0 (−29.3 ms), TTFT@4096 2043.2
   (−412 ms) from the co-bundled prefill flags (not this lever). Both original
   absolute gates are met (c1 ≤18.5, c8 ≤52.5). c8 delta decomposition:
   out_proj ≈ −3.4 (trace-bounded 3.971→0.565; L1 36×99.3→15.7 µs) + SMALL_M
   residual ≈ −1.05; c8 **latency** is attributable only against the fixed
   binary — the old `kfusion-gdn` 55.580 row is void (build#2 base batch-8
   corrupt; +1.08 ms retires with it).
   *History: the first arm boot (build#2, 02:34) gave c1 17.952 (−3.48, valid,
   coherent) and c8 52.314, but its c8 output was garbage because **every**
   build#2 two-flag boot was batch-8 corrupt (all two-flag boots; old-A
   pre-build#2 coherent; `[1..8]` grid exonerated by `iso-legacy`; out_proj
   flag exonerated by `qsa-maxm`; root cause = build#2's grouped-multivec csrc
   arm shared with the sharded same-type dispatch, ignoring
   `dst_stride`/row_offset at rows 5–8, env-independent; fixed by csrc revert
   `d8c175c0f0` + rebuild, §6.4).*
6. **Numerics (§6.3, §6.6): final-bundle batch-8 gate GREEN** — prompt PPL
   **1.2318803027669676** (identical to reference), b1 decode PPL **[1.1195,
   1.1195]**, **b8 decode PPL [1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15,
   1.118] ×2**, first-divergence 4–61, coherence 8/8; bench/ppl b1 1.3732, b8
   1.3119–1.3732. **The out_proj rows-5–8 c8 path is e2e-validated coherent on
   the fixed base.** L1 warps=1: `_hc_gemv` vs rocBLAS rel-L2 5.9e-7 @M=1 /
   8.0e-6 @M=8, cos 1.00000000; vs fp64 gold identical to rocBLAS. c1 greedy
   canary vs old-A diverges at 49 with token-4 logprobs shifted — a ~1-ulp
   change can flip a MoE router near-tie (notes/44 gate-2 caveat), so greedy
   ids are not a clean gate; prompt PPL/forced NLL are bit-identical.

---

## 1. Mechanism

### 1.1 The weight and the shape

* Checkpoint: `blk.{0,1,2,4,…}.ssm_out.weight` — **Q8_0, `[in=6144, out=2560]`**
  (36 tensors, 573.75 MiB total; `gguf_reader.py tensors --filter ssm_out`).
  `ssm.inner_size = 6144 = 48 value heads × 128`, `ssm.group_count = 16`
  key heads → `value_heads_per_key = 3`; `embedding_length = 2560`.
* Adapter mapping: `ssm_out.weight → model.layers.N.linear_attn.out_proj.weight`
  (`qwen4_exp.py:176`).
* `RowParallelLinear(input_size=6144, output_size=2560, input_is_parallel=True)`
  at `gdn_linear_attn.py:412-419`; TP8 shards the **input** dim:
  `input_size_per_partition = 768`; the GGUF weight is `[out=2560, in=768]`,
  fp16 → **3.93 MB per rank**.
* Callsite: `gated_delta_rule` forward, `projected, _ = self.out_proj(core_attn_out)`
  (`gdn_linear_attn.py:768`), with `core_attn_out` = `[M, 768]` after
  `rearrange("... h d -> ... (h d)")`. **36 calls/step** (48 layers − 12 QSA
  full-attention layers, `full_attention_interval=4`).

### 1.2 Why it is fp16 on rocBLAS

`transform_weights` (`qwen4_exp.py:324-343`), for `value_heads_per_key > 1`:

```python
if name.endswith(".linear_attn.out_proj.qweight_type"):
    ...
    yield name, torch.tensor(dtype_to_ggml[model_config.dtype])   # F16
    continue
if name.endswith(".linear_attn.out_proj.qweight"):
    qtype = GGMLQuantizationType(gdn_out_qtypes[stem])            # Q8_0 from disk
    weight = torch.from_numpy(gguf.dequantize(weight.numpy(), qtype))  # host dequant
    weight = restore_value_heads(weight.T, value_head_dim).T      # permutation
    yield name, weight.contiguous().to(model_config.dtype)        # fp16
    continue
```

So the module is a GGUF linear with `qweight_type=F16` and an fp16
`[2560, 768]` `qweight`; in `_fused_mul_mat_gguf` (`gguf.py:1154`) the
`UNQUANTIZED_TYPES` branch runs `return x @ qweight.T` unless the GDN out_proj
row-GEMV gate fires. The engine's own linear-method summary confirms it (boot
log `logs/ab/server-mtp-retry-8100.log`, 02:06:33): `GGUFLinearMethod |
model.layers.[0-46 (36)].linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,
in_proj_a,out_proj}` — 36 GDN `out_proj` layers on the GGUF linear method,
while the row-GEMV hook (`Qwen4ExpHCGemvMethod`) only owns `mlp.gate`,
`shared_expert_gate` and the HC projections; `out_proj` is not a
`UnquantizedLinearMethod` layer, so `_fused_mul_mat_gguf` is the only place
its dispatch can change.

`restore_value_heads(weight.T, 128)` on `[in, out]`: unflatten the input axis
as `(v=3, k=16, d=128)` → transpose to `(k=16, v=3, d=128)` → flatten. It
moves whole 128-wide head slabs, i.e. **groups of four 32-weight Q8_0 blocks**.

### 1.3 Why the existing GEMV gate misses TP8

`gguf.py:1144-1176` (upstream `fa9ec39a2b`, `VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV`,
default **ON**):

```python
if (envs.VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV and current_platform.is_rocm()
    and x.ndim == 2 and x.shape[0] <= 4
    and qweight.shape in ((2560, 3072), (2048, 4096))   # <-- TP2 / other variant
    and x.shape[1] == qweight.shape[1] ...):
    ... return _hc_gemv(x, qweight)
```

At TP8 `qweight.shape == (2560, 768)` → no match. Two independent misses:
the shape allowlist (TP2's `6144/2 = 3072`) and the `rows <= 4` cap (c8 is 8
rows, and every 5–8-request step is padded to the `[8]` graph). On the engine
the gate was therefore dormant for the whole shipped configuration.

### 1.4 Trace evidence

From `/tmp/pd/B{1,4,8}_*rank0*.trace.json.gz` (in-graph kernels carry no grid
args; eager/prefill kernels do):

| cell | in-graph `Cijk…MT64x64x16_SN` | per call | ms/step | matching prefill call |
|---|---:|---:|---:|---|
| B1 (c1) | 540 / 15 steps = **36/step** | 104.9 µs | **3.779** | 36 × `[10240, 8, 1]` @ 226.5 µs = 8.15 ms |
| B4 (c4) | 540 / 15 = 36/step | 104.7 µs | **3.769** | 36 × `[10240, 25, 1]` @ 570.8 µs |
| B8 (c8) | 540 / 15 = 36/step | 110.3 µs | **3.971** | 36 × `[10240, 57, 1]` @ 1232.9 µs |

105 µs × 36 = 3.78 ms; 3.93 MB/rank ÷ 105 µs = **37 GB/s**, i.e. a small-M
rocBLAS fp16 GEMM at ~5 % of the 769 GB/s roof. The count (36), the fixed time
across batch (105→110 µs from M=1→8 = memory-bound), and the matching 36
prefill `Cijk` calls identify the projection uniquely.

For comparison, the same trace's GDN Q8 GEMVs run at 5–13 µs
(`mul_mat_vec_q` 7.1 µs, grouped 13.0 µs) and `_hc_gemv_kernel` on
`(512, 2560)` runs at **5.1 µs** (`0.500 ms / 98 calls`, B1) — 514 GB/s.
That is the kernel this fix reuses.

---

## 2. Two candidate fixes

### (a) Q8_0 block-permute (exact) + existing MMVQ

Because `value_head_dim = 128 = 4 × 32`, the value-head permutation is a
permutation of whole Q8_0 blocks (with their fp16 scales) inside each output
row: input block `(v·16 + k)·4 + db` → `(k·3 + v)·4 + db`. So the checkpoint's
own codes and scales can be carried straight through — **no requantisation**.
Per-rank packed weight `[2560, 816]` uint8 (24 blocks/row = 768 inputs), 2.09
MB/rank; decode M≤8 would take the existing MMVQ branch of `_fused_mul_mat_gguf`
(`x.shape[0] <= 8 = VLLM_GGUF_GFX906_SMALL_ROW_MMVQ_MAX_BATCH`):
`quantize_q8_1` + `mul_mat_vec_q` (two kernels/call).

* L1 (§5): M=1 **0.291 ms (8.1 µs/call)**, M=2 0.405, M=4 0.471,
  **M=8 1.052 ms (29.2 µs/call)** — the MMVQ kernel re-reads the weight per
  activation row (trace c8 `mul_mat_vec_q8_0_q8_1_multivec` is 29.0 µs/call
  too), so it only wins at M=1 and loses 1.9× to (b) at M=8. Per call it is
  two kernels: `mul_mat_vec_q` 7.9 µs + `quantize_q8_1` 3.3 µs (profiler).
* Numerics: weights exact, but the output sees a **new q8_1 activation
  quantisation** on `core_attn_out`. L0 (§4): **5.2–5.6e-3 rel-L2** vs fp64
  gold; L1 (§5): **5.3–5.5e-3 rel-L2** vs rocBLAS, max_abs 1.1–1.7e-2,
  cos 0.999985. That is ~26× the fp16 path's rounding error and lands on all
  36 GDN layers' residual writes — a real PPL risk.
* Risk: adapter + `qweight_type` (F16→Q8_0) change for the module; prefill
  path changes from fp16 rocBLAS to Q8 MMQ; extra quantise nodes; fallback
  needed for `value_head_dim % 32 != 0` variants; `mmvq_safe` / merge rules
  must be rechecked. **Rejected**: slower at c8 than (b), numerically worse,
  and much larger surface.

### (b) fp16 `_hc_gemv` row GEMV on the existing fp16 `(2560, 768)` weight — **chosen**

Reuse `_hc_gemv` (`vllm/models/qwen4_exp/amd/low_latency_gemm.py:114`) — the
Triton CTA-per-output-row GEMV already used for the HG/MLP gates, which
accumulates in fp32 and takes the weight row once per CTA:

* M∈{1,2,4}: `_hc_gemv_kernel`, `NUM_M` = rows, `BLOCK_K=1024` (768 masked),
  4 warps at N=2560; 2560 CTAs.
* M∈{5..8}: `_hc_gemv_wide_kernel` (weight row in registers, `static_range`
  over tokens), 4 warps.
* L1 (§5), **`num_warps=1`**: M=1 **0.325 ms (9.0 µs/call)**, M=2 0.343,
  M=4 0.418, **M=8 0.565 ms (15.7 µs/call)**. The default ladder picks 4 warps
  for `rows ≥ 2048`: 0.390 / 0.398 / 0.496 / **1.566** (M=8 wide kernel
  43.5 µs/call), hence the shape-keyed 1-warp override for `(2560, 768)`.
  One kernel node/call (same as rocBLAS), no quantise, no weight/adapter/qtype
  change, **prefill untouched** (rows > 8 stays on rocBLAS).
* Numerics: fp32 accumulation of fp16 operands, output fp16 rounding only.
  L1 vs fp64 gold: hc 2.07–2.11e-4 rel-L2 = rocBLAS's own error; hc-vs-rocblas
  rel-L2 7e-6…1.6e-5, cos 1.00000000, max_abs ≤ 4.9e-4 (~1 fp16 ulp).

Chosen because it is faster than (a) at every M ≥ 2 (M=8: 15.7 vs 29.2
µs/call), numerically identical to the shipped fp16 GEMM, and the change is a
shape-gate edit on a kernel/env path that already exists (upstream tested).

---

## 3. Implementation

Patch `scratch/gdn_outproj/tp8_gemv.patch` (committed as `…` on `gfx906-opt`):

* `vllm/envs.py`: new `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV`, default **0**
  (`False`); the upstream `VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV` stays default 1
  and keeps its `(2560, 3072)/(2048, 4096)`, `rows ≤ 4` allowlist.
* `vllm/model_executor/layers/quantization/gguf.py`:
  * `_GDN_OUT_PROJ_GEMV_SHAPES` / `_GDN_OUT_PROJ_TP8_GEMV_SHAPES = ((2560, 768),)`
  * `_gdn_out_proj_skinny_gemv(x, weight)` — the shape/dtype/stride/flag check
    (returns True for the upstream set with the old flag, or `(2560, 768)` with
    `rows ≤ 8` and the new flag).
  * `_fused_mul_mat_gguf`: the `UNQUANTIZED_TYPES` branch calls the helper and
    dispatches to `_hc_gemv` (eager, inference) or
    `torch.ops.vllm.qwen4_exp_gemv_gfx906` (compile/capture fallback) exactly
    as before. No other path changes.
* `vllm/models/qwen4_exp/amd/low_latency_gemm.py`: `_THIN_GEMV_WARPS =
  {(2560, 768): 1}` override in `_thin_gemv_ladder` (L1 §5). Only this shape is
  affected; HC, router-gate (`(512, 2560)`) and scalar-gate (`(1, 2560)`)
  shapes keep the default ladder.
* **Default-OFF**: any boot that does not set the env var takes the old branch
  (`x @ qweight.T`), so the commit is behaviour-neutral for concurrent
  boots/arms; the arm boot sets `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1` on top of
  the two-flag base env.
* **No build**: `_hc_gemv` is Triton (JIT at runtime) and the custom op is
  registered by Python import; `_C.abi3.so` stays `b4fe2226cb37…`. After the
  commit `git diff a154805d8d..HEAD -- csrc` stays empty; under the refined
  `quick_probe.binary_state()` (csrc/build-file-only staleness, build anchor
  `a154805d8d` from the venv dist-info) the row reads `bin_stale=0,
  csrc_dirty_since_build=0`, `build_commit=a154805d8d`; the older mtime rule
  would have flagged `bin_stale=1` for any Python-only commit.
* `hasattr(torch.ops.vllm, "qwen4_exp_gemv_gfx906")` still guards the dispatch,
  so a stale/foreign Python-only partial import cannot crash the layer.

---

## 4. L0 (CPU only) — `scratch/gdn_outproj/l0_cpu.py`

Real `blk.{0,1,2,4}.ssm_out.weight`; results `results/2026-12-15/gdn_outproj/l0.json`.

| check | result |
|---|---|
| (a) block-permuted Q8_0 vs dequant+permute | **max abs diff = 0.0** over 4 layers × 2560 × 6144; all 8 TP8 rank slices identical (checkpoint codes+scales recovered exactly) |
| (a) requantise-from-fp16 alternative | 0 code mismatches (all 8 ranks × 4 layers); weight rel-L2 from requant 2.6e-4; fp16 rounding alone 2.1e-4 |
| (b) fp32-accum fp16 GEMV (emulated) vs fp64 gold | rel-L2 **2.9e-4**, max abs 2.8e-4 over 8 runs (output fp16 rounding only) |
| (a) Q8 MMVQ (emulated, q8_1 activation) vs fp64 gold | rel-L2 **5.2–5.6e-3**, max abs 1.1–2.2e-2; q8-vs-fp32-accum rel-L2 5.2–5.6e-3 |

L0 verdict: the `(2560, 768)` fp16 weight the engine already holds is the
checkpoint dequantised; routing it through `_hc_gemv` introduces no new
quantisation (only fp32 vs fp16 reduction order, which §5 bounds against
rocBLAS on device). Candidate (a) buys nothing numerically and pays a q8_1
activation error an order of magnitude above the fp16 output rounding.

**CPU dispatch-gate test** (`scratch/gdn_outproj/test_gate_cpu.py`, run against
a patched *copy* of the tree in `/tmp/gdn_wt` so the serving tree stayed clean
while mtp/AR booted; log `results/2026-12-15/gdn_outproj/gate_cpu_test.log`):
**36/36 checks pass**. Covers: new flag default OFF and truthy parsing; the
`(2560, 768)` shape rows 1–8 → True, row 9 → False; flag OFF → rocBLAS;
upstream `(2560, 3072)/(2048, 4096)` rows ≤ 4 keep their old-flag behaviour
both ways; a non-GDN fp16 `(10240, 320)` shape is never routed; float32,
strided-x and non-ROCm rejected; `_fused_mul_mat_gguf` calls `_hc_gemv` for
M=1 and M=8 with the flag ON and `x @ w.T` for M=9 / flag OFF; the ladder
override only changes `(2560, 768)` (1 warp) and leaves `(512, 2560)`=2,
`(10240, 320)`=4, `(336, 10240)`=1, `(1, 2560)`=1, env override winning.

---

## 5. L1 (1 GPU PROBE) — `bench/gdn_outproj_l1.py`

**Setup.** GPU 0 (lease `20261215-014615-…-125f64a5`, 01:46:15–01:50:33, 1 GPU,
solo arm; prefill-attn held GPU 1 and mtp was pre-warming its GGUF on disk →
**relative** numbers, same run arms interleaved). Real weights:
`blk.{0,1,2,4}.ssm_out.weight` Q8_0 → per-rank fp16 `(2560, 768)` (adapter
dequant+permute, rank 0) and block-permuted Q8_0 `(2560, 816)`; 36-layer chain
of **distinct** tensors (4 real layers × 9 clones; 141 MB fp16 / 75 MB Q8, so
the chain streams from HBM like the step, not from L2). Timing = CUDA-graph
replay of the 36-call chain (median of 30 replays, `torch.cuda.Event`), plus
eager per-call. x ~ N(0,1) fp16, RMS ~1 like the `RMSNormGated` output.
Log `logs/gdn_outproj_l1_20261215T014703Z.log`; JSON
`results/2026-12-15/gdn_outproj/l1_20261215T014703Z.json`; second run
`…014920Z` / `…014954Z` (warps sweep). The tree was **clean/unpatched** for
this PROBE (commit held): `dispatch_on == rocblas` in the probe confirms the
old gate is dormant, as claimed.

**Timing (ms/step for 36 calls; µs/call in parentheses):**

| arm | M=1 | M=2 | M=4 | M=8 |
|---|---:|---:|---:|---:|
| rocBLAS fp16 `x @ w.T` (current) | 3.571 (99.2) | 3.572 (99.2) | 3.571 (99.2) | 3.573 (99.2) |
| `_hc_gemv` warps=1 (**chosen**) | **0.325 (9.0)** | 0.343 (9.5) | **0.418 (11.6)** | **0.565 (15.7)** |
| `_hc_gemv` warps=2 | 0.330 (9.2) | 0.329 (9.1) | 0.429 (11.9) | 0.767 (21.3) |
| `_hc_gemv` warps=4 (default ladder) | 0.390 (10.8) | 0.398 (11.1) | 0.496 (13.8) | 1.566 (43.5) |
| `_hc_gemv` warps=8 | 0.604 (16.8) | 0.629 (17.5) | — | 2.013 (55.9) |
| Q8 block-permute + MMVQ | 0.291 (8.1) | 0.405 (11.2) | 0.471 (13.1) | 1.052 (29.2) |

* L1 rocBLAS 99.2 µs/call vs trace in-engine **105.0 µs @c1 / 110.3 µs @c8**
  → the isolated 36-chain is 0.94× / 0.90× of the in-graph cost (the trace
  kernel is the same `Cijk…MT64x64x16_SN`, 540 in-graph calls / 15 steps).
* `_hc_gemv` is fastest at **1 warp** for this narrow-K shape: M=8 15.7 µs vs
  43.5 µs at the default 4 warps (single-warp shuffle vs cross-warp
  reduction over 8 unrolled token dots). M=2 is the one cell where 2 warps is
  marginally better (9.1 vs 9.5 µs = 0.014 ms/step) — not worth a branch.
* Q8 MMVQ is 8.1 µs/call at M=1 (kernel 7.9 + quantise 3.3 in eager profiler;
  graph overlaps/fuses the launches to 8.1) but scales ~linearly with M
  because `mul_mat_vec_q` re-reads the weight per row: 29.2 µs/call at M=8,
  the same per-call cost as the trace's c8 `mul_mat_vec_q8_0_q8_1_multivec`
  (29.0 µs, 110 calls). `_hc_gemv` reads the row once (wide kernel) → 15.7 µs.

**Numerics on device, real weights, M=1/2/4/8 (vs fp64 gold and pairwise):**

| quantity | rocBLAS | `_hc_gemv` | Q8 MMVQ |
|---|---:|---:|---:|
| rel-L2 vs fp64 gold | 2.07–2.11e-4 | 2.07–2.11e-4 | 5.29–5.48e-3 |
| max abs vs gold | 5.7–9.2e-4 | 5.7–9.2e-4 | 1.11–1.65e-2 |
| rel-L2 vs rocBLAS | — | **7.4e-6…1.6e-5** | 5.30–5.48e-3 |
| cos vs rocBLAS | — | **1.00000000** | 0.9999850–0.9999860 |
| max abs vs rocBLAS | — | 2.4–4.9e-4 | 1.1–1.7e-2 |

`_hc_gemv` reproduces the shipped rocBLAS GEMM to ~1 fp16 ulp: both
accumulate in fp32, so the only difference is reduction order at the final
fp16 rounding; error vs fp64 gold is output-fp16 rounding for both. The Q8
path's 5.4e-3 is the q8_1 activation quantisation, not the weights (weights
are exact, §4). **hc-gemv passes the pre-registered L1 gate (maxrel ≤ 2e-3,
cos ≥ 0.99999) with ~2 orders of margin; Q8 fails rel-L2 2e-3.**

**Expected e2e from L1:** out_proj 3.78→0.33 ms @c1 and 3.97→0.57 ms @c8 →
**−3.45 ms c1 / −3.40 ms c8 → c1 ~17.98 ms, c8 ~52.18 ms** (gate 18.5 / 52.5).
The c8 margin is ~0.3 ms; if the engine's wide kernel is >~10 % slower than
the isolated chain it lands in the 52.4–52.6 band.

### 5.3 In-engine config (warps=1) numerics + dispatch verification

Second 1-GPU run after the commit (`bench/gdn_outproj_l1.py`, 03:00:51,
`results/2026-12-15/gdn_outproj/l1_20261215T030051Z.json`, GPU 0 lease
`…-fc92ebae`, released 03:01:38, rocm 0 %). Tree = `95bee55420` + engine
`6cf14c8377`; env `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1` +
`VLLM_QWEN4EXP_THIN_GEMV_WARPS=1` (the exact in-engine setting, so the
`warps=1` kernels are the ones number-checked here; the first L1 run at 01:47
checked the default 4-warp ladder).

* **Dispatch gate on the committed tree:** `flag_on_equals_hc_gemv=true`,
  `flag_off_equals_rocblas=true`, on-vs-off max abs **4.88e-4** (1 fp16 ulp at
  the output scale). The gate fires for the `(2560, 768)` fp16 weight at rows
  1–8 and falls back to `x @ w.T` when OFF; the 36 rocBLAS calls become 36
  `_hc_gemv` calls 1:1.
* **Timing (graph, ms/step):** M=1 `_hc_gemv` 0.283 (7.8 µs/call), dispatch
  0.326 (9.1), rocBLAS 3.572; M=8 `_hc_gemv` 0.565 (15.7 µs/call), dispatch
  0.565, rocBLAS 3.573.
* **Numerics at warps=1 vs rocBLAS / fp64 gold:**

| M | hc vs rocBLAS rel-L2 | max abs | cos | rocBLAS vs gold | hc vs gold |
|---|---:|---:|---:|---:|---:|
| 1 | **5.9e-7** | 1.5e-5 | 1.00000000 | 2.09e-4 | 2.09e-4 |
| 8 | **8.0e-6** | 2.44e-4 | 1.00000000 | 2.08e-4 | 2.08e-4 |

Verdict: **the out_proj rows-5–8 wide kernel at 1 warp is rocBLAS-equivalent
to ≤1 fp16 ulp** (same as the 4-warp ladder, §5); it cannot produce the
batch-8 garbage seen in §6.4, and it is not the c8 corruptor.

---

## 6. e2e A/B — `bench/quick_probe.py`

### 6.1 Row (boot 02:31:22 → 02:34:41, 1 boot, warm cache 206 GB)

Two-flag base + `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1`, flags canonical
`-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`, label
`gdn-outproj`, port 8100. `env_sha=935ef39f`; `sha=08cccc14e9` (docs; engine
`6cf14c8377`); `.so` `b4fe2226cb37`; `dirty=0`; `bin_stale=0`,
`csrc_dirty_since_build=0`; KV 588,160; `allreduce=[]`; `boot_s=182.4`;
`env_delta` carries the new flag.

| quantity | `kfusion-gdn` control | arm | Δ | status |
|---|---:|---:|---:|---|
| step_c1_ms | 21.433 | **17.952** (attach 17.954) | **−3.48 (−16.2 %)** | **VALID** (coherent) |
| step_c8_ms | 55.580 | 52.314 (attach 52.292) | (−3.27) | **VOID** — both rows on corrupt base (c8 latency only) |
| agg_c8_tok_s | 143.94 | 152.92 (attach 152.99) | (+8.98) | VOID (follows c8) |
| prefill_4096_tok_s | 1666.5 | 1664.6 (attach 1669.2) | unchanged | valid |
| ttft_512_ms | 492.6 | 493.5 (attach 499.2) | unchanged | valid |

Control = `kfusion-gdn` boot row (same `.so`, same two-flag base, legacy grid;
its c1/c8-reachable graphs are identical to `[1..8]`) and its `pdprof` attach
replicate 21.441 / 55.676. No second clean control boot (borderline rule did
not fire: c1 17.95, c8 52.31 — the c8 value is void anyway). `--check` is a
no-op check pinned to reference windows and is expected to fail on the arm.

**Provenance confirmation:** the engine's linear-method summary lists 36
`linear_attn.out_proj` on `GGUFLinearMethod`; the 36 traced
`Cijk…MT64x64x16_SN` calls (3.779 ms @c1) are replaced by `_hc_gemv_kernel`;
the c1 arm lands at 21.433 − 3.48 = 17.95 and is coherent, so neither the
`[1..8]` grid nor the base tree adds a c1 residual (the `hc-mmq` c1 23.19
residual was its HC-layout decode leak, fixed by `e0098e0562`).

### 6.2 L1 → e2e (c1 only; c8 void)

c1: L1 model −3.45, measured −3.48 → **mask 1.01**. c8: L1 model −3.41
(3.973→0.565), measured latency delta −3.27 on the corrupt base → the
c8 delta is not usable until a fixed-base control exists; the isolated
36-chain rocBLAS baseline is 0.90× the trace (3.573 vs 3.971), so the trace-
bounded saving (3.97→0.57 = −3.40) remains the expectation *if* the base c8
cost is unchanged by the base fix (it may not be: the corrupt path is the
rows-5–8 GDN grouped in-proj, whose timing was part of the 55.58 base; if the
fix drops it, fixed-base c8 rises and the out_proj c8 delta must be measured
against that new control).

### 6.3 Numerics (run before teardown: `logs/44_shard/gdn-outproj.json` 02:35:11)

`scratch/sh_numerics.py --tag gdn-outproj --ref-tag A` + `--compare A gdn-outproj`
(copies `results/2026-12-15/gdn_outproj/numerics_*.json`):

| check | value | verdict |
|---|---|---|
| teacher-forced prompt PPL (short_512) | **1.2318803027669676** = A, rel 0.00 % | **PASS, bit-identical** |
| forced NLL on A's canary (nats/tok) | **0.16043566408468535** = A, rel 0.00 % | **PASS, bit-identical** |
| c1 greedy canary vs A | first div 49, match 39.8 % (128 tok) | not a clean gate (below) |
| c8 intra-stream identical | False | diagnostic only (control A also False) |
| errors/timeouts | none | PASS |

* The two real gates (notes/44 §2 gates 1 & 3) are **bit-identical**: the
  prefill / teacher-forced path is unchanged, as designed (fix takes only
  rows ≤ 8; prefill stays on rocBLAS).
* **c1 canary vs old-A** (old-A = `.so` `7d9d98fe` + pre-GDN env; old
  shipped/arm3/A are 100 % identical to each other): `qsa-maxm` and
  `iso-legacy` c1 first-8 logprobs are **identical to old-A**
  (−0.298, −0.1161, −0.0184, −0.0005) and their c1 canaries match old-A;
  the arm's differ at token 4 (−0.6504, −0.0806, −0.0170, −0.0004) while its
  greedy ids match the base for 48 tokens. A ≤1-ulp change to the out_proj
  output is enough to flip a MoE top-10 router near-tie at one step (512
  router logits; notes/44 gate-2 caveat), which shifts the step's logprobs
  and can cascade into a greedy divergence later — this is **not** evidence
  of a wrong c1 computation (L1: ≤1 ulp, §5.3; forced NLL/PPL bit-identical),
  but it means the greedy canary/logprobs are not a clean gate for this
  lever. A clean comparison would need the arm-OFF canary on the fixed base.
* For the final matrix: quote prompt PPL / forced NLL bit-identical +
  L1 warps=1 numerics (rel-L2 ≤ 8e-6, cos 1.0) + the fixed-base canary
  reference; do not gate on c1 ids vs old-A.

### 6.4 c8 incident — the two-flag base was batch-8 corrupt (VOID c8)

During the arm boot's post-run analysis (`logs/44_shard/gdn-outproj.json`):
`batch8_ppl = [2.88, 72.97, 3.36, 2.66, 4.51, 4.78, 2.99, 1.28]`, c8 texts
"0/vllms-vllms-night-night-night-…", coherence 8/8 garbage, while c1 text
and prompt PPL are coherent/identical. **Every two-flag-base boot on build#2
shows the same c8 corruption** (all c1–c4 and prefill exact): `hc-mmq`
(batch8_ppl 2.86–92.0), `qsa-maxm` (3.41, 91.02, …; **no out_proj flag, no
MMQ/HC flags**), `iso-legacy` (two-flag + legacy `[1,2,4,8]` grid; still
corrupt → **grid exonerated**), `gdn-outproj` (arm). Old-A (`7d9d98fe`,
pre-build#2, no GDN-grouped) is coherent → the corruption is in the
two-flag base / build#2 rows-5–8 decode path; `qsa-maxm` exonerates the
out_proj flag as the cause. Consequence: the arm's c8 row and the
`kfusion-gdn` c8 base row (55.580) — and the sched-E b5–b8 timings, which
were timing-only — were all measured on a base whose c8 *outputs* are
invalid; c8 **latency** comparisons are still meaningful only relative to a
fixed-base control row. The incident, bisects and fix are tracked in
notes/46 (addendum), notes/99 and the queue log:

* `95bee55420` (revert the `4 < rows <= 8` grouped-op split, keep GDN grouped
  at M=1) was the first fix attempt; it did **not** clear the corruption
  (`iso-fix` boot still corrupt — grouped-output-split hypothesis rejected).
* `iso-nogdn` (build#2 `_C` + `MULTIVEC` only, no GDN grouped) was **also
  corrupt** → the GDN-grouped path was exonerated too; the remainder was
  build#2 `_C` + MULTIVEC (rows-5–8 only).
* **Root cause (found 03:06, notes/99):** build#2's new grouped-multivec arm
  in `ggml_mul_mat_vec_q8_grouped_dispatch` is shared with
  `ggml_mul_mat_vec_q8_sharded[_out]`; it ignores `dst_stride`/row_offset and
  writes matrix-major output, so **every sharded same-type Q8 group at rows
  5–8 was corrupted, env-independent** (rows 1–4 and prefill never reach the
  arm).
* **Fix:** revert the csrc arm (`d8c175c0f0`: `_C` back to the pre-fusion
  state, including the `row >= 128` guard removal) + rebuild; the Python
  `95bee55420` keeps GDN grouped at M=1 only, so rows 5–8 in-proj returns to
  separate dense-multivec calls (the coherent old-A configuration). Fixed
  build + fixed-base control are being verified; the **fixed-base c8 is
  expected ≈57.4–58 ms** (grouped GDN rows-5–8 ≈+1.9 ms, buggy arm removed),
  the out_proj arm ≈54.1–54.7 ms → **c8 delta ≈ −3.3 ms** if the fixed-base
  batch-8 numerics gate is clean; absolute c8 and the 52.5 gate are re-based
  on that control (see §6.6, filled when measured).

This note only records what it means for the out_proj lever:

* **c1 (rows 1, and rows 2–4 via the same `_hc_gemv` path) is unaffected** and
  remains valid: c1–c4 are coherent in every boot.
* **c8 is now proven on the fixed base**: the out_proj rows-5–8 path is
  L1-verified rocBLAS-equivalent (§5.3) and the final bundle's batch-8
  numerics are GREEN with c8 52.195 vs fixed control 56.642 (§6.6).
* **Fallback if rows 5–8 cannot be validated cleanly:** restrict the new
  gate to `rows <= 4` (one-line change: `x_rows <= 8` → `<= 4`); c1 then
  keeps the full −3.48 ms win, rows 5–8 fall back to rocBLAS (c8 unchanged
  from the fixed base), and the `_THIN_GEMV_WARPS` override is harmless (the
  shape is not reached at rows ≥ 5). Not preferred: it gives up ~3 ms of c8
  credit.

### 6.5 Teardown

Server stopped + lease `gdn-outproj-boot` released 02:38:15: 0 containers,
0 live leases, rocm-smi 0 % on all 8 GPUs. A second 1-GPU probe (warps=1
numerics, §5.3) ran 03:00:51–03:01:38 and was released before the bisect
boots; no containers/leases remain from this agent.

### 6.6 FINAL RESULT on the fixed binary (`ff25938d`, csrc revert `d8c175c0f0`)

The final TP8 matrix (`tp8final`, 03:21–04:12, one boot, `.so` `ff25938d2c7d`,
engine `d8c175c0f0` + Python `95bee55420`, build anchor `d8c175c0f0`; env =
two-flag base + `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1` + `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`
+ `VLLM_GFX906_QSA_PREFILL_NARROW=1` + `VLLM_GFX906_FLA_CHUNK_H_TILE=16x4` +
`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`; flags `[1..8]`) ran the **batch-8 gate
first** (GREEN, 03:31:27) and then the full protocol. The fixed-base control is
`iso-revert` (same `.so`, two-flag base, `[1..8]`, no extra env; batch-8
coherent: b8 PPL 1.11–1.27; `logs/reval2/numerics-iso-revert.json`).

| quantity (quick_probe protocol) | fixed control `iso-revert` | **final bundle `tp8final`** | Δ |
|---|---:|---:|---:|
| step_c1_ms | 21.484 (boot 21.478) | **17.867** | **−3.62 (−16.8 %)** |
| step_c8_ms | 56.642 (boot 56.66) | **52.195** | **−4.45 (−7.9 %)** |
| agg_c8_tok_s | 141.24 (boot 141.19) | **153.27** | +12.03 (+8.5 %) |
| prefill_4096_tok_s | 1668.3 (boot 1665.0) | **2004.7** | +336 (+20.2 %) |
| ttft_512_ms | 491.3 (boot 493.2) | **462.0** | −29.3 ms |
| ttft_4096_ms | 2455.2 (boot 2460.1) | **2043.2** | −412.0 ms |

Provenance: `tp8final` attach 04:12:17, HEAD `551bce3909b0` (docs; engine
`d8c175c0f0`), `env_sha=a9cee315`, `.so ff25938d2c7d`, `dirty=0`,
`bin_stale=0`, `csrc_dirty_since_build=0`, KV 589,491, capture `[1..8]`,
`allreduce=[]`, `probe_s=14.2`. (`iso-revert`: HEAD `60e6e66ce5`,
`env_sha=9f208440`, `.so ff25938d2c7d`, KV 584,168.)

**Batch-8 gate (first measurement, GREEN):** prompt PPL **1.2318803027669676**
(= reference), batch1 decode PPL **[1.1195, 1.1195]** (old arm: 1.11947),
batch8 decode PPL **[1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15, 1.118] ×2**
(healthy control 1.07–1.31; corrupt 2.5–93), first divergence
[4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61], coherence 8/8; `bench/ppl.py`
b1 1.3732, b8 1.3119–1.3732 (all within `numerics_gate.py` F bands).
`logs/tp8final/numerics_gate-final.json`; `logs/reval2/numerics-final.json`.
(NB: the gate's own `--dir` default is `logs/tp8final` while `reval2_numerics.py`
writes `logs/reval2/numerics-final.json`; attempt 1 stopped on that path
mismatch, not numerics — archived `logs/tp8final/boot1-gatepath-bug/`. Attempt
2 copied the JSON into `logs/tp8final/` and went GREEN.)

**Timing cross-checks (same boot):** ladder S1 (512/256, warmup1+2 reps) c1
tpot **17.97 / 17.89 ms** (med 17.93), c8 tpot **52.92 / 52.86 ms** (med
52.89; ladder c8 agg 130.5 t/s = tokens/wall, distinct from the quick_probe
agg 8/c8_ms = 153.3); churn b1..b8 **17.9 / 24.3 / 27.5 / 31.0 / 41.2 / 43.6 /
49.5 / 50.7 ms**; M2 reps tpot 173.84 / 167.22 / 167.40 ms; M8 reps 499.73 /
500.19 / 500.79 ms; M4 (1 rep) 453.16 ms; S4 TTFT 70.64–70.68 s, P1 70.74–70.90 s.

**Decomposition / attribution (c8 delta −4.45 ms vs fixed control):**
* **out_proj ≈ −3.4 ms** — trace-bounded 3.971 → 0.565 ms (36 calls), L1
  36×99.3 → 15.7 µs = −3.01 ms at the isolated-chain price; the in-engine/L1
  rocBLAS factor (0.94 @c1 / 0.90 @c8) puts it at ≈−3.3…−3.4; c1 validates the
  model at −3.48 vs 17.952→17.867 (−3.62 measured, mask 1.04).
* **SMALL_M (`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`) residual ≈ −1.05 ms**
  (matches the corrupt-base `qsa-maxm`−`kfusion-gdn` c8 delta of −1.01 ms);
  attribution exact only by subtraction — the robust number is the bundle
  delta vs the fixed control.
* prefill/TTFT deltas belong to the co-bundled prefill flags (HC_PREFILL +
  QSA_PREFILL_NARROW + FLA_CHUNK_H), not to out_proj/SMALL_M.
* c1 delta −3.62 = out_proj −3.48 (L1/trace) + residual ≈ −0.14 (run/binary
  noise; fixed control c1 21.484 vs old `kfusion-gdn` 21.433 = +0.05).

**Gates:** old absolute bands c1 ≤ 18.5 (17.87 ✓) and c8 ≤ 52.5 (52.20 ✓) are
both met; the meaningful fixed-binary comparison is −3.62 / −4.45 ms vs
`iso-revert`. c8 numerics + timing are now both valid, so the out_proj lever
is **adopted at rows 1–8** (no rows≤4 fallback needed; `rows4_fallback.patch`
stays as the rollback option only).

---

## 7. Recommendation

**ADOPT `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1` at rows 1–8 — final bundle row
`tp8final` on the fixed binary: c1 17.867 (−3.62 ms, −16.8 %) and c8 52.195
(−4.45 ms, −7.9 %) vs fixed control `iso-revert` 21.484 / 56.642; agg +12.0
t/s (+8.5 %); both old absolute gates met (c1 ≤18.5, c8 ≤52.5); batch-8
numerics GREEN (prompt PPL identical 1.23188; b8 PPL 1.07–1.25; coherence
8/8).** L1 explains it (11× faster than rocBLAS at M=1, 6.3× at M=8), the c1
e2e matches the model to 1 %, and rows 5–8 are e2e-coherent on the fixed base.

Attribution: c8 delta −4.45 = out_proj ≈−3.4 (trace-bounded 3.971→0.565) +
SMALL_M ≈−1.05; c1 delta −3.62 = out_proj −3.48 + noise. To make it permanent:
add `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1` to the canonical env block (as with
`GDN_GROUPED_MMVQ`/`SMALL_M`), or flip the default in `envs.py` to `"1"`.
Keep the default-OFF flag + `scratch/gdn_outproj/rows4_fallback.patch` as the
rollback path (restrict to rows≤4 → c1-only lever) — not needed on the
evidence.

**c8 control note:** only the fixed-binary control (`iso-revert`, 56.66/56.642)
is admissible for c8; `kfusion-gdn` 55.580 and the sched-E b5–b8 timings were
measured with the corrupt build#2 rows-5–8 path active (outputs void, +1.08 ms
retires with it). The 01:11 FULL-graph trace's c8 column is build#2 timing;
re-trace on the fixed binary is optional — the delta vs fixed control is the
robust number (roofline notes/37 rev 5.12–5.13).

**Not a quantisation trade:** the out_proj weight is unchanged (checkpoint
Q8_0 → fp16 dequant + permutation; TP8 shard holds that exact fp16 copy); the
only arithmetic change is fp32-accumulated reduction order in the row GEMV
(≤1 fp16 ulp); prefill (rows > 8) stays on rocBLAS.

---

## 8. Provenance and artifacts

* **Commits on `gfx906-opt`:** engine `6cf14c8377bc3ddae694576b4650a23e22d96ca8`
  (3 files: `gguf.py` gate+helper, `envs.py` `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV`
  default 0, `low_latency_gemm.py` `_THIN_GEMV_WARPS={(2560,768):1}`); note-47
  draft `a303164a7b`; e2e fill `a5bf2da72e` (c8-win framing, superseded);
  corrections `acca6ffce1` (c1 valid/c8 void), `dc2ee21166` (root cause),
  and this final fill (after `551bce3909`/current HEAD at commit time).
  **Fixed binary for the c8 result:** csrc revert `d8c175c0f0` (engine; `_C`
  back to pre-fusion), Python fix `95bee55420` (M=1-only grouped GDN + no
  grouped matrix-major split), rebuild → `.so` `ff25938d2c7d`
  (`_rocm_C` `6997287e0925`), build log `logs/kfusion_rebuild_d8c175c0f0.log`.
  The 02:34 arm row ran on the corrupt build#2 `.so` `b4fe2226cb37`; only its
  c1 (17.952) carries over (reproduced at 17.867). `kfusion-gdn` (`b4fe2226cb37`)
  c1 21.433 valid timing; c8 55.580 void.
* **Boot provenance:** HEAD at boot `08cccc14e9c08efd7c07cf7257de1ae6061d9430`
  (docs; engine `6cf14c8377`), `env_sha=935ef39f`, `_C.abi3.so`
  `b4fe2226cb37…` (built from `a154805d8d`, mtime 00:27:57), `git diff
  a154805d8d..HEAD -- csrc` empty, `dirty=0`, `bin_stale=0`,
  `csrc_dirty_since_build=0` (csrc-only rule, build anchor `a154805d8d`);
  KV 588,160; capture `[1,2,3,4,5,6,7,8]`; `allreduce=[]`.
* L0: `scratch/gdn_outproj/l0_cpu.py` → `results/2026-12-15/gdn_outproj/l0.json`
* CPU gate test: `scratch/gdn_outproj/test_gate_cpu.py` → `results/2026-12-15/gdn_outproj/gate_cpu_test.log` (36/36)
* L1 (real weights, 36-call chain): `bench/gdn_outproj_l1.py` via
  `scratch/gdn_outproj/run_probe.sh <gpu>`:
  * 01:47 run (warps ladder, default-4 numerics): `l1_20261215T014703Z.json` (+ `…014920Z`, `…014954Z`)
  * **03:00:51 run (in-engine warps=1 numerics + dispatch gate): `l1_20261215T030051Z.json`**
* Patch: `scratch/gdn_outproj/tp8_gemv_full.patch`; e2e driver
  `scratch/gdn_outproj/e2e.sh` → `logs/gdn_outproj_e2e_20261215T023122Z.log`
* e2e: `results/quick_probe/<utc>.json`, `results/scoreboard.csv` rows
  `gdn-outproj` (boot 02:34:41, attach 02:34:56; c8 void),
  `iso-revert` (fixed control, boot 03:15:55, attach 03:16:12), and
  **`tp8final`** (final bundle, attach 04:12:17,
  `results/quick_probe/20261214T201217816499-attach-551bce3909b0.json`);
  `logs/ab/server-{gdn-outproj,iso-revert,tp8final}-8100.log`;
  numerics `logs/44_shard/gdn-outproj.json`, `logs/reval2/numerics-{iso-revert,final}.json`,
  `logs/tp8final/numerics_gate-final.json`, `logs/tp8final/quick_probe.log`,
  `logs/tp8final/run.log`; analysis `logs/tp8final/` tables + roofline
  notes/37 rev 5.12–5.13; `scratch/gdn_outproj/matrix_fill.py`.
* Incident evidence (other agents / boots, for the c8 void): `logs/reval2/numerics-{hc-mmq,qsa-maxm,iso-legacy,iso-fix,iso-nogdn}.json`,
  `logs/ab/server-{hc-mmq,qsa-maxm,iso-legacy,iso-fix}-8100.log*`,
  notes/46 addendum, notes/99, `notes/queue_status.md`; csrc fix
  `d8c175c0f0` (revert of `f81b1bc04b` csrc arm; `git diff f81b1bc04b^ == 0`),
  rebuild log `logs/kfusion_rebuild_d8c175c0f0.log`; rows≤4 fallback patch
  `scratch/gdn_outproj/rows4_fallback.patch` (prepared, applies cleanly to
  `95bee55420`, **not applied**).
