# 07 — Patch catalogue: what gfx906 actually needs, and why

Companion to `07_gfx906_ecosystem.md`. Two of the three "gfx906 forks" turn out to be
almost empty; the real gfx906 delta lives in two vLLM forks. Files saved verbatim under
`notes/07_patches/`.

All line numbers are from the trees named at the top of each section.

---

## 1. `ai-infos/triton-gfx906` — **8 lines, 3 files**. Superseded; do not use.

* Base: upstream Triton **v3.6.0** (`b9e30e97`, commit message literally `Commit triton v3.6.0 original`).
* gfx906 commit: `82957a51` "Add gfx906 support to triton v3.6.0", 2026-02-03.
* Saved verbatim: [`07_patches/triton-gfx906_v3.6.x_gfx906.patch`](07_patches/triton-gfx906_v3.6.x_gfx906.patch).

The whole delta **[F]**:

```c
// third_party/amd/include/TritonAMDGPUToLLVM/TargetUtils.h
 enum class ISAFamily {
   Unknown,
+  VEGA20,
   CDNA1, CDNA2, CDNA3, ...

// third_party/amd/lib/TritonAMDGPUToLLVM/TargetUtils.cpp  (deduceISAFamily)
   case llvm::AMDGPU::GK_GFX908: return ISAFamily::CDNA1;
+  case llvm::AMDGPU::GK_GFX906: return ISAFamily::VEGA20;
...
 // supportsVDot():  + case AMD::ISAFamily::VEGA20:
 // isCDNA():       + case AMD::ISAFamily::VEGA20:

// third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.cpp
 // getWarpSize():                        + case ISAFamily::VEGA20:   (falls through to 64)
 // supportsDirectToLdsLoadBitWidth():    + case ISAFamily::VEGA20:   (32-bit only, like CDNA3)
```

### What it means

`ISAFamily` is the single switch that gates the whole gfx9 lowering matrix: wave64, whether
`supportsVDot` is on (→ `v_dot4_i32_i8` for int8 `tl.dot`), whether direct-to-LDS is legal and at
what width. Without it gfx906 falls into `ISAFamily::Unknown`, which turns all of these off —
Triton still compiles but emits the slow scalar paths. Mapping gfx906 onto **CDNA1's** behaviour
is the entire trick: gfx906 is GCN5.1, not CDNA, but for these four questions it behaves like one.

### Why it is obsolete

Upstream Triton ≥3.8.0 carries the same support under the name `GCN5_1`, and the ai-infos fork's
own docs say so: *"Triton: stock upstream v3.8.0 (since 2026-09-15; upstream carries gfx906 as
`ISAFamily::GCN5_1`, so the old ai-infos fork is only a rollback)"* **[F]**
`docs/gfx906/running.md:31-34`, and `docker/gfx906-build.env` pins
`GFX906_TRITON_REV=c01b6774…` with the comment "Official Triton v3.8.0, including native
GCN5.1/gfx906 code generation".

**Backport effort: zero** (use upstream). **Action:** verify our `triton-3.9.0` from
`download.pytorch.org/whl/rocm7.14` has the `GCN5_1` family; if not, apply these 8 lines to 3.9.0
— it will still apply, the enum and the switch are stable.

---

## 2. `ai-infos/flash-attention-gfx906` — **3 lines, 1 file**

* Base: upstream Dao-AILab/flash-attention main-line, `gfx906/v2.8.3.x` = `0ac8e77b`, 2026-02-11.
* The entire gfx906 delta is the last commit: **"Add better config fallback in triton fwd_prefill
  for gfx906"**, 3 additions / 3 deletions in `flash_attn/flash_attn_triton_amd/fwd_prefill.py`
  **[F]**:

```python
-        else:
+        else: # Fallback to a gfx906 config friendly
             return [
                 triton.Config(
                     {
                         "BLOCK_M": 64,
-                        "BLOCK_N": 64,
-                        "waves_per_eu": 2,
+                        "BLOCK_N": 16,
+                        "waves_per_eu": 1,
                         "PRE_LOAD_V": False,
                     },
                     num_stages=1,
```

### What it means

This is the `flash_attn.flash_attn_triton_amd` **autotune fallback table** used only when
autotuning is disabled (`FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=0`, which is exactly what the
gfx906 Dockerfile sets — `vllm-v2/vllm.Dockerfile:29`). `BLOCK_N=64 / waves_per_eu=2` is a
CDNA-shaped guess; on gfx906 (60 CU, 64 KiB LDS, 256 VGPR) it produces register spills and poor
occupancy in the prefill tile. `BLOCK_N=16, waves_per_eu=1` is the smallest tile that still
fills the CU. **[I]** the "why" is register pressure per `tl.dot` tile on a chip with no MFMA —
consistent with everything else in this ecosystem.

### Why it barely matters now

Because the fork's *real* attention backend is not this repo at all. It is
`vllm/gfx906_fa/` + `csrc/gfx906_fa/` vendored **into the vLLM fork** (~6 051 lines of HIP),
registered as `AttentionBackendEnum.CUSTOM` and made the gfx906 default in
`vllm/platforms/rocm.py:386` (`on_gfx906()`) / `:505` (`_guard_gfx906_fa_fallback`) **[F]**
`CMakeLists.txt:1565-1617`. The FA fork is kept only so that `import flash_attn` works for the
ViT/multimodal wrapper when `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` **[F]** `running.md:56`.

**Backport effort: trivial** (3-line config table). **Action:** adopt the numbers only if we end
up using `flash_attn`'s Triton-AMD prefill at all. **Do not** expect it to give us paged KV, GQA at
head_dim 256, or cascade — it is a *dense varlen* Triton kernel. Our paged-KV need is served by
either (a) upstream `ROCM_ATTN`/`TRITON_ATTN`, (b) `ttdxq`'s
`vllm/v1/attention/ops/triton_unified_attention_gfx906.py` (85 KB), or (c) the ai-infos
`csrc/gfx906_fa/` (which *is* paged — `fattn-q8-paged.cuh`).

---

## 3. `ai-infos/vllm-gfx906-mobydick` — the big one

| item | value |
|---|---|
| fork head | `e7b96a5e` (2026-10-08), branch `main` |
| upstream base | **v0.30.0** = `ced6857a` |
| divergence | **1 376 commits ahead / 11 behind** v0.30.0 |
| change inventory | **250 added / 134 modified / 8 deleted** files vs v0.30.0 **[F]** `docs/gfx906/upgrade-0.30.0-inventory/official-0.30.0.tsv` (their own `git diff --name-status --find-renames`; GitHub's compare API truncates at 300 files, this file does not) |
| vs its previous line | 4 977 files, 891 926 added / 157 662 removed lines vs `v0.23.1` **[F]** `UPGRADE-0.30.0.x.md` |
| other branches | `gfx906/v0.30.0.x` `8f984e30`, `…v0.23.1rc0.x`, `…v0.20.1rc0.x`, `…v0.19.1rc0.x`, `…v0.18.1rc0.x`, `…v0.17.1rc0.x`, `…v0.16.x` |

**Backport verdict: do not rebase the tree; harvest five file families.** It is 5 upstream minors
and 1 torch minor behind us, and 134 modified upstream files means every one of those is a future
merge conflict.

### 3.1 Change family A — custom Q8 paged-KV FlashAttention (the crown jewel)

Files: `csrc/gfx906_fa/{gfx906_fa.cpp 1 531, gfx906_fa_launcher.cu 653, gfx906_fa_gather.cu 903, gfx906_fa_quant.cu 215}`
+ `csrc/gfx906_fa/kernel/{fattn-q8.cuh 1 273, fattn-q8-paged.cuh 768, gfx906-common.cuh 303, q8_0_quantize.cuh 114, ggml_shim.cuh 243, gfx906-config.h 48}`
+ Python: `vllm/gfx906_fa/{gfx906_fa_backend.py, gfx906_fa_paged.py, gfx906_fa_mm_encoder.py}`
+ build: `CMakeLists.txt:1565-1617` (`_gfx906_fa_C`, `ARCHITECTURES gfx906`, built only when
`VLLM_GPU_ARCHES MATCHES "gfx906"`), `setup.py:1193-1203,1385-1392` (`_targets_gfx906()`
relaxes to "gfx906 is the only arch this fork cares about")
+ dispatch: `vllm/platforms/rocm.py:258` (`_ON_GFX906`), `:386` (`on_gfx906()`),
`:436-443` (gfx906 is **not** CDNA → don't take the CDNA/AITER path), `:505-548`
(`_guard_gfx906_fa_fallback` — fails loudly if a non-CUSTOM backend is selected, because
"the fallback may also be unable to use CUDA graphs and is typically several times slower"),
`:550` (`_guard_gfx906_forced_backend`, `VLLM_GFX906_FA_STRICT=1` to hard-fail).

Provenance: vendored from `cassettesgoboom/gfx906-fa-vllm`, which itself ported **llama.cpp's
`fattn-q8.cuh`** through a ggml shim **[F]** `kernel/ggml_shim.cuh:1-10` ("This file ensures
`fattn-q8.cuh` (copied from llama.cpp-gfx906) builds in the PyTorch HIP cpp_extension context
WITHOUT linking ggml"). The shim's main job is undoing torch's forced
`-D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -D__HIP_NO_HALF2_OPERATORS__=1`
**[F]** ibid `:14-24` — **this is a landmine we would hit too**: any llama.cpp kernel we lift into
a torch extension needs those three `#undef`s before `hip_fp16.h`.

Why it matters / what it fixes **[F]** `docs/gfx906/README.md` §1:
* Q8_0 KV quantization **in-kernel** (LEGACY path) or fused into the paged-KV gather
  (`GFX906_FA_FUSED_QUANT`, default on, bit-equal).
* **B=1 decode parallelism**: GQA head-packing (NC2) + KV split with split-combine,
  245 → 58.3 µs/layer @Sk=2176 (**4.2×**).
* `NC2` fail-closed to `{1,2,8}`; `kv_split` clamped to 1 for prefill (`seq_q>2`).
* Native BSHD output (no transpose copy); decode per-layer copy pile 7→2.
* `CGSupport` default `UNIFORM_SINGLE_TOKEN_DECODE` — **this flip alone: 22.44 → 52.90 t/s**.
* Net: attention backend swap moved the MoE flagship 41.5 → 52.9 t/s.

The Q8_0 numerics contract, if we reimplement **[F]** `kernel/q8_0_quantize.cuh:10-13`:
block of 32 fp16 → 34 bytes (fp16 scale + 32 int8); `amax` via `shfl_xor` tree in fixed offset
order 16,8,4,2,1; `d = amax/127`, `id = d>0 ? 1/d : 0`, `qi = clamp(rintf(v*id), -128, 127)`;
one half-warp (32 lanes) per block, a 64-lane wavefront runs two blocks independently;
bit-exact requirement between `quantize(gather(x))` and `gather+quantize`.

### 3.2 Change family B — custom W4A16 MoE grouped GEMM

Files: `csrc/rocm/moe_q_gemm_gfx906.cu` (+ `moe_align_m1_gfx906.cu`),
`vllm/model_executor/layers/fused_moe/experts/gfx906_w4a16_moe.py`,
oracle gate `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py:116`
(`_gfx906_no_zp_reason`), `:159` (`_gfx906_asym_ct_reason`), `:222`, `:266`;
also `csrc/libtorch_stable/moe/{moe_wna16.cu, moe_wna16_utils.h, moe_ops.h, torch_bindings.cpp}`.

Why: *"Fixes the upstream modular pipeline's −71 % MoE regression (3.49 t/s) on gfx906. AWQ int4,
128-group, load-time repack (~65 s). Handles both MoeWNA16 (N-first uint8) and AutoAWQ
(K-first int32) layouts."* **[F]** `README.md` §2. The saved perf history is 3.49 → 41.5 t/s
(custom kernel, graphs) → the rest of the ladder to 67.39.

**Relevance to us: low.** We are on Q8_0 GGUF, not AWQ int4. Read it for the *grouped-GEMM
structure* (expert-major tiling, zeroed workspace requirement, `block_size_m`/group guards added
in `UPGRADE-0.30.0.x.md` defect #7), not for the arithmetic.

### 3.3 Change family C — dense W16A16 GEMV family (highest reuse value after A)

File: `csrc/rocm/dense_gemv_gfx906.cu` (~1 250 lines). Dispatch:
`vllm/model_executor/layers/utils.py` (`_llmm1_tiny_m`, `_gfx906_gemv_long_k`,
`_gfx906_spec_gemv_m4`, `waves_per_eu=1` "best for gfx906" at `:225`, `NOTE(gfx906): b.shape inv`
/ `b.stride inv` at `:223-235`); kill switch `VLLM_GFX906_DENSE_GEMV=0`.

Four kernels, each with a *measured floor* claim **[F]** `README.md` §3:

| kernel | shape regime | measured |
|---|---|---|
| padded LLMM1 / GEMV | m<4 decode GEMMs | −401 µs/step on MoE |
| GEMV RPT=1 | m==1 rows (shared-expert gate) | 4.7× isolated, bit-equal |
| long-K n==1 GEMV (KCHUNK=1024, RPT=2, fp16 atomic K-split) | K=17408 down_proj | 227.6 µs = **100 % of HBM floor** vs 794 µs `triton_matmul` |
| W4 skinny M=5..16, weight-row-parallel, grid (N, ksplit) | N=8 serving | +14.5 % (35B) / +6.1 % (27B); gate is M-dependent (M≤7 all sizes, M=8 ≤32 MB, M≥9 ≤10 MB) |

And family C′ — **W8A16 int8-weight GEMV/GEMM** (`dense_gemv_gfx906.cu:593-1250`): int8 weights
pre-shifted signed, **per-output-channel fp16 scale** (`s[n]`), in-register dequant via
`dequant_i8_to_h2(uint4)` → 8× `half2`, then fp16 math; M=1 and M≤4 variants + an fp16-atomic
K-split epilogue. Measured **400–790 GB/s**. doc: *"P2 measured per-128-group scales cost 28 %
more than per-channel"* **[F]** `:604-618`, `docs/gfx906/DEAD-ENDS.md` T1 row.

> **This is the closest thing in the ecosystem to a Q8_0 GEMM.** The changes a Q8_0 port needs:
> (a) scale becomes `s[n][k/32]` (a 32-block index), (b) the 34-byte block layout (fp16 scale +
> 32 int8, *interleaved*) instead of a pure int8 plane + separate scale array, (c) for M>1,
> swap the fp16 multiply for `v_dot4_i32_i8` and dequantize the **result**, not the operands
> (see `07_quant_kernels.md` for why: the dequant-then-dot path is 0.17× the dot rate).

### 3.4 Change family D — MAX-ILP / scheduler and generic gfx906 plumbing

* `csrc/libtorch_stable/quantization/gptq/q_gemm_m1_maxilp.cu` — max-ILP twin of the M=1 GPTQ GEMM;
  dispatch via `VLLM_GFX906_QGEMM_M1_MAXILP`. Final +0.37 t/s on the flagship (`c6247f729e`).
* `CMAKE_HIP_FLAGS=-mllvm -amdgpu-sched-strategy=max-ilp` per-file for W4/FA/skinny.
* `csrc/libtorch_stable/quantization/gptq/q_gemm.cu` + `qdq_4/8/util.cuh` — split-K init repair
  (defect #6: "GPTQ split-K CTAs raced when z=0 cleared output inside the same launch as other
  CTAs' atomic adds"; now `empty` + `torch::stable::zero_` on the stream first, in-kernel clearing
  removed from all four variants). **This is a real bug fix, not a tuning tweak.**
* `cmake/hipify.py` — out-of-tree HIP conversion processed *original* source paths instead of the
  copied build tree, so quoted headers were not converted and `cuda_runtime.h` survived into
  `torch_utils.h` → native build failure (defect #9).
* `csrc/quantization/w8a8/fp8/amd/quant_utils.cuh` — software E4M3 decode: subnormal bytes were
  mapped to FP16 subnormal bits (byte 1 → 2^-17 instead of E4M3FN 2^-9) and NaNs became finite
  (defect #4).
* `vllm/model_executor/model_loader/weight_utils.py` — catch bare `Exception` for the
  fastsafetensors GDS-unsupported path (2.6× faster loads; previously engine death).
* `vllm/platforms/rocm.py:157` — on ROCm 7.14 importing torch breaks amdsmi (0 handles), so
  device name is derived from the GCN arch instead of amdsmi.

### 3.5 Change family E — Qwen3.8-Flash-Next / `qwen4_exp` QSA enablement

This is *our* model. Files: `vllm/models/qwen4_exp/amd/{qsa.py, indexer_qsa.py, ops/qsa.py, model.py, mtp.py, ple_layer.py}`,
`common/qsa_cache.py`, `config.py`; tests `tests/models/qwen4_exp/{test_qsa_amd.py, test_qsa_reference.py, test_config.py}`.
Evidence: `docs/gfx906/RECON-qwen38-flash-qsa.md` (355 lines), `DEVLOG-qwen38-flash-qsa.md` (300),
`DEAD-ENDS.md` QSA-FN rows.

The failure they hit and fixed **[F]** `RECON-qwen38-flash-qsa.md` §1:

```
vllm/platforms/rocm.py:645   supports_native_bf16 -> not _ON_GFX906   (False)
vllm/config/model.py:2294    "Checkpoint dtype is bfloat16, but this device has no
                              native bfloat16 support; auto-selecting float16"
→ Qwen4ExpQSAAttention.__init__ raises NotImplementedError: Qwen4Exp QSA currently requires BF16
```

Their pre-fix bf16-only inventory was 12 sites across `qsa.py` (:70,71,113,151,**188**,190,272),
`indexer_qsa.py` (:95,130,139), `common/qsa_cache.py` (:662,663,725), `ops/qsa.py` (:849),
`model.py`/`mtp.py` (HyperConnectionConfig `params_dtype=bfloat16`).

**Status on our tree: mostly already fixed upstream [F].** In
`/home/powerfulghost/dsh_inference_optimize/vllm`:

* `vllm/models/qwen4_exp/amd/qsa.py:157` → `_QSA_DTYPES = (torch.bfloat16, torch.float16)`
* `:491`, `:536` → `"Qwen4Exp QSA requires BF16 or FP16"`
* `vllm/models/qwen4_exp/amd/qsa_indexer.py:97` → `if model_dtype not in (torch.bfloat16, torch.float16)`
* **but** `vllm/models/qwen4_exp/amd/hyperconnection.py:183` still gates a fast path on
  `config.params_dtype == act_dtype == torch.bfloat16` → **[I]** on fp16 we silently take the slow
  HyperConnection path. Worth a 5-minute check with `torch.profiler` before touching it.

The other measured QSA facts, all of which we can use without porting code **[F]** §4/§5:

| finding | number |
|---|---|
| `tl.dot` lowering on gfx906 | fp16→`v_dot2_f32_f16` (32 instr per 16×16×16); **bf16→60× `v_fmac_f32` + 4× `v_fma_f32`** (no bf16 instruction); int8→`v_dot4_i32_i8` + `v_perm_b32` (16 instr) |
| QSA kernel pair bf16 vs fp16 | 116.5 + 6.9 ms vs 26.5 + 5.4 ms → **~3.9× cheaper in fp16** |
| CDNA tiled indexer ported | **1.39×** in fp16, **0.42×** in bf16 → must be dtype-gated, not just `q.shape[0]>=64` |
| quality of tiled indexer | logits NRMSE 1.3e-7, top-2048 membership agreement **1.00000** |
| `int8_per_token_head` KV | capacity only: 1.67× tokens, decode 0.99×, prefill 2.5–2.7× **slower** |
| int8-QK | does not port: **IMA** at the production dispatch profile (`block_n=64, num_splits=1, num_warps=2` for `rows×kv_heads>512`), and 2.4× slower where it runs. `num_warps=8` or `BLOCK_M=8` clears the fault. Root cause not found; suspected VGPR-pair packing for `v_dot4_i32_i8` under spills |
| PLE is CPU-resident by design | `MmapShardedNGramEmbedding` at `amd/ple_layer.py:166`, `set_shard()` at `:199` refuses non-CPU tensors; "the mmap layout *is* the offload" |
| full CUDA graph on the PLE path | **impossible**: `hipErrorStreamCaptureUnsupported` inside `determine_available_memory()` — the PLE host gather + blocking D2H is what HIP refuses; hatch `VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH` (default 0) |

**Backport effort for family E: zero** — upstream v0.35 already accepts fp16 QSA. Keep the RECON
doc as the map of what will break next.

### 3.6 Net performance the fork claims (so we know the ceiling)

Single MI50, ROCm 7.14, torch 2.13, `pp=2048/tg=256`, single request, `cudagraph_mode=FULL_DECODE_ONLY`
**[F]** `docs/gfx906/README.md`:

| workload | fork base (`gfx906/main`) | fork head | llama.cpp ref |
|---|---|---|---|
| Qwen3.5-35B-A3B-AWQ MoE decode | 3.49 t/s | **67.39** (19.3×) | 70.3 (1.04× gap) |
| same, prefill pp2048 | ~450 t/s | **~2140** | 806.5 (2.7× ahead) |
| Qwen3.5-27B-AWQ dense decode | 18.89 | **25.60** | — |
| MoE N=8 concurrent decode | 166.9 | 191.0 (+14.5 %) | — |
| MTP k=2 spec decode (35B) | — | 88.6 (1.16× vs greedy graph) | — |

Qwen3.8-27B dense (same family as our model), TP=2: **79.1 @2k / 42.0 @64k / 40.7 @120k t/s**
with MTP k=3 and `GFX906_FA_LEGACY=0`; TP=1 record 28.62 @4k; N=8 104.2 t/s **[F]** README table.

---

## 4. `ttdxq/gfx906-vllm` — the maintained fork with GGUF (our real target)

| item | value |
|---|---|
| head | `gfx906/main` = `2d34adc8`, 2026-12-11 (2 days before our master) |
| lineage | fork of `nalanzeyu/vllm-gfx906`; "the original author has archived his work, but this branch continues to be updated" **[F]** README_EN |
| sync cadence | `sync/mainline-20261018`, `sync/mainline-20261108`, **`sync/mainline-20261129`** → **[I]** its base is upstream vLLM main as of 2026-11-29, i.e. **~2 weeks behind our master** (vs ai-infos' 5 minors) |
| pinned stack | ROCm **10.2**, PyTorch `2.15.0+rocm10.2.0.gfx906`, Triton `3.9.0+git0a6e13e6.rocm10.2`, AMD SMI 27.2.0, RCCL 2.32.3, **Python 3.11** **[F]** README_EN §Requirements — *not* our 7.14 / 2.14.1 / py3.12 |
| release branches | `release/qwen4exp-gguf-20261204`, `release/gguf-mtp-20261206`, `release/gguf-prefill-20261207`, `release/qsa-int8-kv-20261208`, **`release/qsa-int4-gguf-20261211`**, `release/gemma4-gfx906-20261021`, `release/gfx906-20261028`, `rocm102-adaptive-gguf-20261204` |
| install | prebuilt wheel + `tools/install-gfx906.sh` from GitHub Releases; launcher `./.venv/bin/vllm-gfx906` |

### Its GGUF stack, file by file (sizes from the GitHub contents API **[F]**)

```
csrc/quantization/gguf/gguf_kernel.cu      168 KB   bindings + launchers
csrc/quantization/gguf/mmvq.cuh            132 KB   mat-vec (decode) ;  mmvq_prepared.cuh, mmvq_schedule.cuh
csrc/quantization/gguf/vecdotq.cuh         128 KB   per-format dot products (q8_0 dot = __dp4a / v_dot4)
csrc/quantization/gguf/mmq.cuh              50 KB   mat-mat (prefill)
csrc/quantization/gguf/moe.cuh              43 KB   MoE routing+expert loop ; moe_common.cuh, moe_vec.cuh, moe_prefill{,_32,_64}.cuh
csrc/quantization/gguf/dequantize.cuh               fallback dequant
csrc/quantization/gguf/ggml-common.h                block layout constants (QK8_0 = 32, type ids)
vllm/model_executor/layers/quantization/gguf.py                     126 KB  GGUFConfig + method + weight loader
vllm/model_executor/layers/quantization/gguf_moe_expert_cache.py     37 KB
vllm/model_executor/layers/quantization/gguf_moe_staging.py          12.5 KB
vllm/model_executor/model_loader/gguf_loader.py                      13 KB
vllm/model_executor/model_loader/gguf_adapters/{base,generic,qwen3_5,qwen4_exp,gemma4}.py   ← qwen4_exp = 28.5 KB
vllm/transformers_utils/gguf_utils.py                               58 KB
benchmarks/kernels/benchmark_gguf_mmvq.py
tests/kernels/quantization/test_gguf.py, test_gguf_fixed_cols_gfx906.py, test_gguf_mmvq.py
tests/kernels/test_gguf_expert_cache.py
tests/model_executor/model_loader/test_gguf_loader.py, test_gguf_dense_fallback.py,
tests/model_executor/test_gguf_sigmoid_gated_projection.py, test_qwen3_5_mtp_gguf.py
```

Plus, outside GGUF but gfx906-specific and useful to us:

```
csrc/attention/gfx906_prefill_attn.cu                       39 KB
vllm/v1/attention/ops/triton_unified_attention_gfx906.py    85 KB
csrc/mamba/gfx906_decode_kernels.cu
vllm/model_executor/kernels/linear/mixed_precision/gfx906_gptq_wna16.py
vllm/model_executor/layers/fused_moe/configs/E=*device_name=AMD_GFX906,dtype={int4_w4a16,int8_w8a16}.json
tools/install-gfx906.sh
```

**Tested-and-working models (their list) [F]**: includes
`unsloth/Qwen3.8-Flash-Next-GGUF (UD-IQ4_XS)` and `ukisai/Swift-1.5-Qwen3.8-Flash-Next-GGUF (IQ2_XS)`,
plus `unsloth/Qwen4-35B-A3B-GGUF`, `Qwen3.6-35B-A3B-GGUF`, `Qwen3.8-27B-GGUF`, `Qwen3.5-27B-GGUF`.
**Known-not-to-work**: Qwen3.5-35B-A3B-AWQ-4bit (output all `!`), Qwen3.5-35B-A3B-GPTQ-Int4.

**Backport effort: large but bounded.** The kernels are CUDA-source (`mmq.cuh` etc.) that vLLM used
to ship before deleting them; `ttdxq` has already done the gfx906 adaptation (that is what
`test_gguf_fixed_cols_gfx906.py` and the `AMD_GFX906` fused-MoE config JSONs are). What we cannot
take is their `pyproject`/`requirements`/`docker` layer (ROCm 10.2). Estimate from file sizes:
~600 KB of kernels+loader, 5 adapter modules, and the `qwen4_exp` name map (28.5 KB — the single
highest-value file in the ecosystem for us, because it is exactly the map ai-infos documented as
un-authored).

**Order of work [I]:** (1) `gguf_utils.py` + `gguf_loader.py` + `gguf.py` + `gguf_adapters/qwen4_exp.py`
to get the model *loading* on our master; (2) `vecdotq.cuh` + `mmvq.cuh` for Q8_0 decode GEMV;
(3) `mmq.cuh` + `moe.cuh` for prefill/MoE; (4) `gguf_moe_expert_cache.py` + `staging` for 512-expert
residency on 32 GiB.

---

## 5. `0c33/mi50-vllm-lab` — small, sharp, `git am`-ready patches

vLLM 0.30.0-based, 2026-10-26, 5 custom HIP kernels + a patch series in `upstream/` **[F]** README:

| fix | what | cost |
|---|---|---|
| DFlash2 drafter overflows fp16 | gfx906 has no bf16 → bf16-trained drafter's residual passes 65504 → inf/NaN → acceptance 10.2 t/s → **73.7 t/s** | divide the residual stream by a power of two once, at load time; safe because every branch reads it through an RMSNorm |
| drafter read freed KV blocks | fork's non-causal attention dropped the drafter's 2048-token sliding window → attended freed blocks past ~2–4k ctx | keep the window inside the existing kernel mask, **Python only** |
| int8 KV crashed at boot | `triton_attn.py` read a field vLLM 0.30.0 removed | one line — and it is what unlocks their 200k profile |
| Triton attention on int8 KV was slow | 1.1–1.3 TFLOPS | 64 query rows/program instead of 16 (**1.8×**); then route chunks to the fork's gfx906 FA taught to read vLLM's int8 per-token-head cache in place → **4.45 TFLOPS, 3.5×**; cold 63k prompt 90 → **160 tok/s** |
| MTP decode is compute-bound at long ctx | 24 rows share each KV head | new split-K kernel `kernels/pth_dec/`, fp16 dots, no Q quant, safe inside captured HIP graphs: **3.2–4.5×**, 61k-ctx decode 29 → **48 t/s** |
| TP=2 has no P2P | RCCL ~72 µs | **push-based custom all-reduce, 28 µs, bit-identical** |

For our 8× PCIe box the last row is the interesting one: it is an all-reduce that *works* on
PCIe, unlike vLLM's `CustomAllreduce` (see `07_gfx906_ecosystem.md` §0 finding 5).

---

## 6. Backport-effort summary for our target (vLLM master `fbf80a62`, torch 2.14.1, ROCm 7.14)

| source | what to take | size | effort | risk |
|---|---|---|---|---|
| `ttdxq/gfx906-vllm` | GGUF loader + `qwen4_exp` adapter | ~230 KB py | 1–2 days | low (pure python, no ABI) |
| `ttdxq/gfx906-vllm` | `csrc/quantization/gguf/*` kernels | ~600 KB | 3–5 days | medium: kernel ABI (`ggml-common.h` block layout, `vecdotq` signatures) must match the loader; needs PYTORCH_ROCM_ARCH=gfx906 build + numeric gate |
| `ttdxq/gfx906-vllm` | GGUF MoE expert cache + staging | 50 KB | 1–2 days | low |
| `ttdxq/gfx906-vllm` | `triton_unified_attention_gfx906.py` (85 KB) | 85 KB | 0.5 day | low (pure Triton) |
| `ai-infos` | `csrc/gfx906_fa/` Q8 paged-KV FA | 6 051 lines HIP + 3 py | 1–2 weeks | high: ggml shim, half-operator undefs, paged-KV metadata contract, needs its own test suite (97 FA tests upstream of it) |
| `ai-infos` | W8A16 int8 GEMV as Q8_0 template | ~650 lines | 2–3 days | low |
| `ai-infos` | GPTQ split-K race fix, E4M3 subnormal fix, hipify fix, fastsafetensors fix | tens of lines | hours | low, and they are real bugs |
| `ai-infos` | `docs/gfx906/` corpus | 10 k lines | read | — |
| `0c33` | DFlash2 fp16 fix, sliding-window fix, `triton_attn.py` one-liner, push-AR | small | hours | low |
| `ai-infos/triton-gfx906` | 8 lines, only if our triton lacks `GCN5_1` | 8 lines | minutes | none |
| `ai-infos/flash-attention-gfx906` | 3-line config table, only if we use that path | 3 lines | minutes | none |
