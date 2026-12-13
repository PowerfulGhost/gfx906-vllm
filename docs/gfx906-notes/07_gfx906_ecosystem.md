# 07 — gfx906 / MI50 ML ecosystem: what exists, what to steal, what to ignore

Agent: `gfx906-eco`. Date: 2026-12-13. Sources cloned under `scratch/`:
`scratch/mlgfx/ML-gfx906` (depth 1, master `13f…`, 2026-11-28),
`scratch/aic/tb/vllm-gfx906-mobydick-main` (codeload tarball of `main` = `e7b96a5e`, 2026-10-08),
`scratch/aic/tb/vllm-0.30.0` (upstream tag `v0.30.0` = `ced6857a`, for diffing),
`scratch/aic/triton-gfx906`, `scratch/aic/flash-attention-gfx906` (blobless).

Legend: **[F]** = fact read out of a file/URL (link given). **[I]** = my inference.

---

## 0. TL;DR — the five things that matter

1. **`ttdxq/gfx906-vllm` is the fork we want**, not `ai-infos/vllm-gfx906-mobydick`.
   It is a *maintained* gfx906 vLLM that has been re-synced with upstream vLLM main
   (`sync/mainline-20261129`) and, uniquely, it **has GGUF weight loading working on
   gfx906 for exactly our architecture** — `vllm/model_executor/model_loader/gguf_adapters/qwen4_exp.py`
   (28.5 KB) plus the full `csrc/quantization/gguf/{mmq,mmvq,vecdotq,moe}.cuh` kernel set,
   and its README lists **`unsloth/Qwen3.8-Flash-Next-GGUF` (UD-IQ4_XS) as tested-and-working**
   **[F]** <https://github.com/ttdxq/gfx906-vllm/blob/gfx906/main/README_EN.md>.
2. **The `ai-infos` fork has no GGUF/Q8_0 weight path at all** (only Q8_0 *KV cache* in its
   custom FA). Its own dead-end log documents that the third-party `vllm-gguf-plugin` fails on
   `qwen4exp` for five independent reasons — including that no GGUF→HF name map exists for
   `qwen4_exp` **[F]** `docs/gfx906/DEAD-ENDS.md` (WHT-1 arm A1 row). `ttdxq` wrote that map.
3. **Neither the `triton-gfx906` nor the `flash-attention-gfx906` fork is needed any more.**
   `triton-gfx906`'s entire gfx906 delta is **8 lines in 3 files** and upstream Triton carries
   the same support since 3.8.0 (`ISAFamily::GCN5_1`) **[F]** `docs/gfx906/running.md:31-34`,
   `docker/gfx906-build.env`. `flash-attention-gfx906`'s delta is **3 lines in 1 file** and the
   real gfx906 attention kernel in the vLLM fork is *vendored into vLLM*
   (`vllm/gfx906_fa/`, `csrc/gfx906_fa/`), not taken from that repo **[F]** `docs/gfx906/README.md`.
4. **A large body of hard, measured gfx906 ISA/roofline evidence exists** and it directly
   constrains our Q8_0 GEMM design: `v_dot4_i32_i8` = 25 877 GMAC/s (4.44× fp32 FMA,
   51.8 TOPS — matches AMD's 53 TOPS spec), `v_dot8_i32_i4` = 49 600 GMAC/s, packed fp16 FMA =
   13 210 GMAC/s (26.4 TFLOPS), and **int8→fp16 expansion + `fdot2` = 1 002 GMAC/s (0.17×)**, i.e.
   a Q8_0 kernel that dequantizes to fp16 and then uses fp16 dots is *dead on arrival*
   **[F]** `docs/gfx906/dequant-instructions.md:19-40`.
5. **On 8× PCIe with no XGMI, do not enable vLLM's custom all-reduce.** Measured on 2× MI50:
   it "looked +17.1 % (B=1) / +6.4 % (B=4), but the custom-AR arm emits garbage — 4/4 greedy
   requests word salad, 1/96 token agreement" and was reverted **[F]** `docs/gfx906/DEAD-ENDS.md`
   (P2P-1 row). `0c33/mi50-vllm-lab` independently wrote a *push-based* AR that is 28 µs vs
   RCCL 72 µs and bit-identical **[F]** <https://github.com/0c33/mi50-vllm-lab>.

---

## 1. Component matrix

| component | source repo | version / commit | artifact | gfx906-specific changes | how to obtain | compatible with vLLM master Dec-2026 + torch 2.14.1? |
|---|---|---|---|---|---|---|
| ROCm runtime | `mixa3607/ML-gfx906` → `rocm/` | 7.14 (`complete` images), also 10.0/10.1/10.2 | docker image, apt deb repo | gfx906 tensile files, patched ROCr/hipcc, clang 23 | `docker pull mixa3607/rocm-gfx906:7.14-complete-*`; apt repo `https://s3.arkprojects.space/apt-gfx906/ubuntu` **[F]** `scratch/mlgfx/ML-gfx906/README.md:16-32` | **Yes** — we already run it (HIP 7.14.60850). `HSA_OVERRIDE_GFX_VERSION` must **not** be set on 7.14 **[F]** `docs/gfx906/running.md` §1 table |
| torch | `mixa3607/ML-gfx906` → `pytorch/` | `2.14.1+gfx906.20261018172427` | wheels cp312 + image `mixa3607/pytorch-gfx906:v2.14.1-rocm-7.14` | built with `ROCM_ARCH=gfx906`, version suffix `+gfx906.<ref>` | index `https://s3.arkprojects.space/py-gfx906/rocm7.14/torch-v2.14.1+gfx906.20261018172427/index.txt` — **only torch/torchvision/torchaudio, no triton** **[F]** (fetched index, 3 lines) | **Yes** (target). NB the ai-infos fork's canonical build asserts torch `2.13`/HIP `7.14`; 2.14.1 is one minor ahead of anything they validated **[F]** `docker/Dockerfile.gfx906:16-19` |
| triton | upstream `triton-lang/triton` | 3.8.0 (`c01b6774`) built from source **or** 3.9.0 from pytorch-rocm7.14 | source→wheel | *none needed*: upstream maps gfx906→`GCN5_1`, enables `supportsVDot`, wave64, `v_dot4_i32_i8` | build: `TRITON_CODEGEN_BACKENDS=amd uv build --wheel --no-build-isolation` **[F]** `docker/Dockerfile.gfx906:44-52` | **Probably yes.** ai-infos pins 3.8.0 exactly; ours is 3.9.0 (unverified for gfx906 — **open gate**) |
| triton (**fork**) | `ai-infos/triton-gfx906` | branch `gfx906/v3.6.x` | source | **8 lines / 3 files**: add `ISAFamily::VEGA20`, map `GK_GFX906`, allow `supportsVDot`/direct-to-lds-32 (full patch in `07_patch_catalogue.md`) | `git clone -b gfx906/v3.6.x` | **Obsolete** — superseded by upstream 3.8.0 **[F]** `docs/gfx906/running.md:31-34` |
| vLLM (**ai-infos**) | `ai-infos/vllm-gfx906-mobydick` | `main` `e7b96a5e` (2026-10-08), base **upstream v0.30.0** `ced6857a`; 1 376 commits ahead / 11 behind; other branches `gfx906/v0.30.0.x`, `…v0.23.1rc0.x` | docker image `mixa3607/vllm-gfx906:0.20.1-rocm-{6.3.3,7.2.1}-aiinfos`, source | 250 added / 134 modified / 8 deleted files vs v0.30.0: custom Q8 FA backend, W4A16 MoE GEMM, dense GEMV family, W8A16 int8 family, gfx906 platform quirks | clone / tarball (see §4) | **No, not directly.** 5 upstream minors behind (v0.30 → v0.35) and 1.5 torch minors. Its *ideas and kernels* port; the tree does not |
| vLLM (**ttdxq**) | `ttdxq/gfx906-vllm` | `gfx906/main` `2d34adc8` (2026-12-11); sync branches up to `sync/mainline-20261129` | **prebuilt wheel + `tools/install-gfx906.sh`** on GitHub Releases | **GGUF weight quant for gfx906** (mmq/mmvq/vecdotq/moe), `gguf_adapters/qwen4_exp.py`, GGUF MoE expert cache + offload staging, `gfx906_prefill_attn.cu`, `triton_unified_attention_gfx906.py`, QSA int8-KV and int4-GGUF release branches, push-based PCIe TP2 all-reduce | clone / Releases | **Best match for the model+quant path**, but pinned to **ROCm 10.2 / torch 2.15.0+rocm10.2 / triton 3.9.0 / py3.11** **[F]** README_EN §Requirements. Source-portable to our 7.14/2.14.1/py3.12 stack — that is a real port, not a drop-in |
| vLLM (**0c33 lab**) | `0c33/mi50-vllm-lab` | 2026-10-26, vLLM 0.30.0-based | Docker build + patch series + 5 HIP kernels | int8-KV attention kernels (`kernels/fa_pth`, `kernels/pth_dec`), TP2 push-AR (28 µs), DFlash2 fp16-overflow fix, sliding-window fix | clone | **High-value patches**, small and documented; `upstream/` has `git am`-ready series |
| vLLM (**nlzy**) | `nlzy/vllm-gfx906` | archived | source | the *original* gfx906 port both forks descend from | clone | reference only |
| flash-attention | `ai-infos/flash-attention-gfx906` | `0ac8e77b` (2026-02-11), base upstream FA main | source→wheel (`FLASH_ATTENTION_FORCE_BUILD=TRUE`) | **3 lines / 1 file**: `fwd_prefill.py` gfx906 config fallback `BLOCK_N 64→16, waves_per_eu 2→1` | clone | Needed only because `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` imports a `flash_attn` package for the ViT/MM wrapper **[F]** `docs/gfx906/running.md:56` |
| gfx906 FA (real one) | **vendored inside** `ai-infos/vllm-gfx906-mobydick` | `vllm/gfx906_fa/` + `csrc/gfx906_fa/` (6 051 lines of HIP) | compiled into the vLLM wheel as `_gfx906_fa_C*.so` | Q8_0 **paged-KV** attention (fattn-q8.cuh 1 273 lines, fattn-q8-paged.cuh 768, q8_0_quantize.cuh 114), GQA head-packing NC2, KV split, fused gather+quant | part of that fork; `setup.py`/`CMakeLists.txt` gate on gfx906 | The single biggest reusable kernel asset we have. Derived from llama.cpp `fattn-q8.cuh` via a ggml shim **[F]** `csrc/gfx906_fa/kernel/ggml_shim.cuh:1-10` |
| GGUF quant kernels | `ttdxq/gfx906-vllm` | as above | source→wheel | `csrc/quantization/gguf/{gguf_kernel.cu 168 KB, mmq.cuh 50 KB, mmvq.cuh 132 KB, vecdotq.cuh 128 KB, moe.cuh 43 KB}`, `benchmark_gguf_mmvq.py`, `test_gguf_fixed_cols_gfx906.py` | clone | **Adopt.** This is the Q8_0 GEMM/GEMV path we must not reinvent |
| llama.cpp (gfx906) | `mixa3607/ML-gfx906` → `llama.cpp`, `llama.cpp-multiruntime` | presets `b10951`, `v0.6.0-rocm-7.14` | docker images | upstream llama.cpp HIP build for gfx906 | image | reference impl for MMQ/MMVQ (our own fork is `qwen38-flash-next/llama.cpp@gfx906-opt`) |
| Q8_0 dp4a weight kernels (3rd party) | `mxxm-t/mx-llama.cpp` PR #4 "q8 repack" (merged 2026-08-18) | — | source | two-plane Q8_0 weight layout (int8 quants plane + f16 scale plane per 32-block), dp4a | clone | **Read before writing our own.** Measured: single-token neutral (−1.1…+6.4 %), multi-token GEMM **+21…+51 %** **[F]** `docs/gfx906/dequant-instructions.md:68-80` |
| memory tuning | `mixa3607/ML-gfx906` → `amd-memory-tweak`, `amd-tuning` | deb `v0.1.9.1` | deb (apt repo) | MI50 Vega20 device-id fix, JSON output, HBM timing presets, PPTable | `apt-get install amd-memory-tweak` | Useful for HBM timing; **safety**: `RCDRD=12` → ECC errors, `RDRDSCL=2` → hang+reboot **[F]** `amd-memory-tweak/README.md:69-76` |
| telemetry | `vega20-metrics-exporter` | — | deb+image | MI50/MI60 telemetry Prometheus exporter | apt/image | optional |
| other | `dc740/gfx906` (HIP FA ≤1.6× MATH SDPA), `NnnHU/sglang-mi50`, `Wulfsta/vllm-flake` (Nix), `joe2gaan/localaiservers`, `shjszwh/mi50-Strata` | — | — | cross-check only | — | — |

---

## 2. Env vars and runtime flags that provably matter on gfx906/MI50

All rows: **[F]** unless marked **[I]**. "Evidence" is the file+line or the doc row.

### 2.1 Mandatory / high-impact

| var / flag | recommended value | why (evidence) |
|---|---|---|
| `PYTORCH_ROCM_ARCH` | `gfx906` | Required or the build produces no gfx906 code objects; "Without cmake/pkg-config/PKG_CONFIG_PATH the `amdgpu-arch` probe fails and the build produces no kernel/extension. Build the wheel for gfx906" **[F]** `docs/gfx906/running.md` §4. Upstream v0.35 already lists gfx906 first in `HIP_SUPPORTED_ARCHS` **[F]** `vllm/CMakeLists.txt:55` |
| `VLLM_TARGET_DEVICE` | `rocm` | **[F]** `docker/Dockerfile.gfx906:15` |
| `USE_ROCM` | `1` | **[F]** ibid. |
| `HSA_OVERRIDE_GFX_VERSION` | **unset on ROCm 7.14**; `9.0.6` **required** on the 7.2.1 images | "the 7.2.1 images are built for a different arch and need `-e HSA_OVERRIDE_GFX_VERSION=9.0.6`; the 7.14 image must **NOT** get that env var" **[F]** `docs/gfx906/running.md` §1 arch-override rule |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | `TRUE` | "**required** at import time: the venv's `flash_attn` is the … fork without a built C ext; the env selects the Triton-AMD path the ViT attention wrapper needs" **[F]** `running.md:56`. Also `FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=0` **[F]** `vllm.Dockerfile:29-30` |
| `HIP_VISIBLE_DEVICES` | our device list | used in every recipe **[F]** `running.md` passim. On 8 cards: `CUDA_VISIBLE_DEVICES` is *not* the ROCm-idiomatic one, but vLLM/torch honour `HIP_VISIBLE_DEVICES` first |
| `VLLM_GFX906_HIP_LIB_PATH` + `gfx906-blocking-sync.pth` | absolute path to `libamdhip64.so.7`; `.pth` copied into site-packages | **TP≥2 only.** Without it "every TP worker permanently pegs 1-2 host cores at ~100 %" because `hipDeviceScheduleAuto` resolves to active-wait **[F]** `running.md` §0. The shim is 1 file, 3 lines of `ctypes` calling `hipSetDeviceFlags(4)` (= `hipDeviceScheduleBlockingSync`) before torch import **[F]** `docs/gfx906/gfx906-blocking-sync.pth`. Disable with `VLLM_GFX906_HIP_BLOCKING_SYNC=0` |
| `--dtype float16` (explicit) | always | gfx906 has no native bf16; **bf16 `tl.dot` lowers to scalar `v_fmac_f32` — 60 instructions vs 32 for fp16 → the QSA kernel pair is 3.9× slower in bf16** **[F]** `docs/gfx906/RECON-qwen38-flash-qsa.md` §4/§5.2. Our v0.35 tree no longer contains a `supports_native_bf16`/auto-fallback hook (**[F]**: grep for `native_bf16` in `vllm/` finds only CPU/AVX512 hits), so on our tree the fallback will **not** happen silently — we must pass `--dtype float16` — **[I]** from those two facts |
| `--attention-backend ROCM_ATTN` / `VLLM_ATTENTION_BACKEND` | escape hatch only | **[F]** `running.md` §5 |
| `VLLM_WORKER_MULTIPROC_METHOD` | `fork` | "required because vLLM's engine-core spawns a subprocess; spawn forces `__main__`-guard requirements" **[F]** `running.md` §4 |
| `--gpu-memory-utilization` | `0.82` spec-decode serving / `0.93` dense TP=1 / `0.95`+explicit `--kv-cache-memory-bytes` for bench | "0.95 OOMs on the second request with a warm inductor cache — the warm-cache profiling peak is ~0.16 GiB lower than cold" **[F]** `running.md` §2 |

### 2.2 Build-time

| var | value | evidence |
|---|---|---|
| `MAX_JOBS` / `CMAKE_BUILD_PARALLEL_LEVEL` | nproc (16 in their build) | **[F]** `docker/Dockerfile.gfx906:23-24` |
| `CMAKE_HIP_FLAGS` | `-mllvm -amdgpu-sched-strategy=max-ilp` | max-ILP scheduler is worth the last few % (67.02→67.39 t/s on the MoE flagship, `c6247f729e`) **[F]** `docs/gfx906/README.md` perf history + `strata/README.md:87`. **NB** "`CMAKE_HIP_FLAGS` env var is NOT imported into the CMake cache — pass via `CMAKE_ARGS` (no spaces) or edit `CMakeCache.txt`" **[F]** `running.md` §0 |
| `FETCHCONTENT_BASE_DIR` | `/tmp/vllm-deps` | in-tree `.deps` root-owned in docker-era trees **[F]** `running.md` §0 |
| `TRITON_KERNELS_SRC_DIR` | `$PWD/.deps/triton_kernels-src/python/triton_kernels/triton_kernels` | skips a git clone at build **[F]** ibid. |
| `VLLM_VERSION_OVERRIDE` | `0.3x.0+gfx906.<sha12>` | setuptools_scm crashes on branch tags that do not parse as versions **[F]** ibid. |
| `UV_EXCLUDE` / constraints file | pin `torch==<base>` `triton==3.8.0` | keeps the gfx906 torch build from being replaced by a PyPI wheel **[F]** `docker/gfx906-excludes.txt`, `Dockerfile.gfx906:19` |
| `PKG_CONFIG_PATH` | `/opt/rocm/core-7.14/lib/rocm_sysdeps/lib/pkgconfig` | libdrm for the `amdgpu-arch` probe **[F]** `running.md` §4 |

### 2.3 Fork-specific switches worth knowing (all default-on unless stated)

`VLLM_GFX906_*` (declared in `vllm/envs.py:1445-1497` **[F]**):

`ALIGN_M1`, `DENSE_GEMV`, `DOWN_GEMV`, `SKINNY_M16`, `QUANT_LAYER0_MOE`, `QGEMM_M1_MAXILP`,
`W8A16_INT8` (**default 0**), `W8A16_INT8_CUDA` (0), `MOE_BM`, `MOE_M1`, `MOE_NPT`, `GEMV_RPT`,
`GEMV_I8_RPT`, `SPEC_GEMM`, `SPEC_CG_SMALL`, `TOPK_SINGLE_GROUP`, `SORT_FREE_SMALL_K`,
`MAMBA_FUSED_GROUP_NORM` (0), `FA_STRICT` (0), `FUSED_DRAFT` (0), `QWEN4_EXP_ALLOW_FULL_CUDAGRAPH` (0),
`PLE_STRICT` (0).

Non-`VLLM_` prefix: `GFX906_FA_LEGACY` (**0 since 2026-09-16**, `=1` is the ~6 %-faster-at-B=1-greedy
rollback), `GFX906_FA_DIRECT_PAGED`, `GFX906_FA_FUSED`, `GFX906_FA_PAD`, `GFX906_FA_PAD96`,
`GFX906_FA_GATHER_EXACT`, `GFX906_FA_NO_NONCAUSAL`, `GFX906_FA_VIT`, `QSA_INT8_QK`,
`T1_INT8_MASS`, `VLLM_GFX906_CUSTOM_AR` (**reverted, do not use**)
**[F]** `docs/gfx906/UPGRADE-0.30.0.x.md` §"Escape switches", `running.md` §5, `DEAD-ENDS.md`.

### 2.3b GGUF-specific switches (only in `ttdxq/gfx906-vllm` — see `07_quant_kernels.md` §2.2)

`VLLM_GGUF_Q8_0_FAST_MMVQ` (**0**), `VLLM_GGUF_GFX906_SMALL_BATCH_MMVQ` (**1**),
`VLLM_GGUF_GFX906_MMVQ_MAX_BATCH` (**8**), `VLLM_GGUF_GFX906_{Q4,Q6}_MMVQ_MAX_BATCH` (16),
`VLLM_GGUF_REPACK_IQ4_XS_TO_Q8_0` (0) **[F]** `vllm/model_executor/layers/quantization/gguf.py:87-152`.
These are the only *existing* GGUF-on-gfx906 tuning values in the ecosystem — start from them
instead of sweeping.

### 2.4 Things the ecosystem says *not* to bother with

* `ROCBLAS_LAYER`, `HSA_ENABLE_SDMA`, `GPU_MAX_HW_QUEUES`, `AMD_SERIALIZE_KERNEL`,
  `TORCH_BLAS_PREFER_HIPBLASLT`, `MIOPEN_*`: **no mention anywhere** in ~10 000 lines of gfx906
  docs I read, across two independent forks that benchmark at µs granularity. **[I]** absence of
  evidence, not evidence of absence — but they are clearly not load-bearing for this community,
  and rocBLAS is not on the hot path of any of their decode kernels (their hot path is their own HIP).
* `HSA_OVERRIDE_GFX_VERSION=9.0.6`: legacy (ROCm ≤7.2.1) only **[F]** `running.md` §1.
* vLLM custom all-reduce on PCIe: **broken** (garbage output) **[F]** `DEAD-ENDS.md` P2P-1.
* `--cpu-offload-gb … --cpu-offload-params ngram_embedding`: engages but moves nothing for PLE
  (the mmap shard *is* the offload) **[F]** `DEAD-ENDS.md` QSA-FN-15.

### 2.5 cudagraph / spec-decode sizing rule (costs nothing, saves a day)

`cudagraph_capture_sizes` entries are rounded **up** to multiples of `uniform_decode_query_len = k+1`,
and the list you pass is authoritative. Size the ladder to `max_num_seqs × (k+1)`;
`[1,2,3,4]` with k=3 silently collapses to `[4]` (B=1 only). TP does not enter it; with `enable_sp`
`multiple_of = max(k+1, tp)`. **[F]** `running.md` §"Spec-decode capture ladder".

---

## 3. MI50 (gfx906) performance envelope — measured, not spec-sheet

From `docs/gfx906/dequant-instructions.md:19-40` (SCEV-proof dot-rate probe, 960×256 threads,
60 CUs, ROCm 7.14 clang 23, best-of-7 `hipEvent`) **[F]**:

| op | GMAC/s | vs fp32 FMA | equivalent TFLOPS/TOPS | AMD spec |
|---|---|---|---|---|
| fp32 FMA | 5 824 | 1.00× | 11.6 TFLOPS | 13.3 |
| packed half2 FMA | 13 210 | 2.27× | **26.4 TFLOPS** | 26.5 |
| `v_dot2_f32_f16` | 3 349 (latency-chained floor) / ~10 000 at ILP≥2 | 0.58× / ~1.7× | — | — |
| `v_dot4_i32_i8` | **25 877** | 4.44× | **51.8 TOPS** | 53.3 |
| `v_dot8_i32_i4` | **49 600** | 8.52× | 99 TOPS | — |
| i8→half2 expand + 2×`fdot2` | 1 002 | 0.17× | — | — |
| i4→i8 unpack + 2×`sdot4` | 1 375 | 0.24× | — | — |

**Real achieved, not peak** **[F]** same doc + `DEAD-ENDS.md`:
* hipBLAS fp16 at `[4096,34816,5120]`: **7.57 TFLOPS** = 57 % of record.
* Triton int8 `tl.dot` A8W8 prefill GEMM: **1.10–1.18× Triton fp16, 0.59–0.68× hipBLAS fp16**;
  reaches only **19 %** of the dot4 record. `dot4` *is* emitted (2048 `v_dot4_i32_i8` vs
  4096 `v_dot2_f32_f16` for the same work) — so **the gap is compiler codegen, not ISA**.
* The fork's own W4A16 prefill sits at **5.46 TFLOPS = 0.93× the scalar fp32-FMA record**
  (i.e. ~1 MAC per issued instruction).
* `0c33/mi50-vllm-lab` measured vLLM's Triton attention reading an int8 KV cache at
  **1.1–1.3 TFLOPS** on gfx906, and 4.45 TFLOPS after their rewrite **[F]** lab README.
* llama.cpp reference on the same box: Q4_K_XL full offload **70.3 t/s decode / 806.5 t/s prefill**
  **[F]** `docs/gfx906/README.md`.

---

## 4. Verdict — adopt / port / ignore, and the exact commands for our container

### 4.1 Adopt as-is (zero or near-zero work)

| item | action |
|---|---|
| ROCm 7.14 gfx906 image | we already run it |
| torch 2.14.1+gfx906 wheel index | install from the S3 index (3 wheels, cp312) |
| `gfx906-blocking-sync.pth` | copy into site-packages **before** any TP≥2 run; export `VLLM_GFX906_HIP_LIB_PATH` |
| vLLM `HIP_SUPPORTED_ARCHS` | nothing to do — gfx906 is already first in v0.35's list |
| `--dtype float16`, `--attention-backend` choice, cudagraph ladder, `gpu-memory-utilization` | pass the flags (§2.1, §2.5) |
| linux `amdmemtweak` + `amd-tuning` presets | optional HBM-timing experiments; respect the two forbidden settings |

### 4.2 Port (ranked by value per hour)

1. **`ttdxq/gfx906-vllm` GGUF stack** → `csrc/quantization/gguf/*` + `vllm/model_executor/layers/quantization/gguf.py`
   (126 KB) + `model_loader/gguf_loader.py` (13 KB) + `gguf_adapters/qwen4_exp.py` (28.5 KB) +
   `transformers_utils/gguf_utils.py` (58 KB). This *is* the Q8_0 weight path; it also gives the
   `qwen4_exp` GGUF→HF map (hyper-connections, PLE/ngram embedding, GDN `ssm_a`→`A_log`, QSA
   indexer, MoE+shared experts) that the ai-infos fork documented as un-authored.
2. **`ttdxq` GGUF MoE expert cache + offload staging** (`gguf_moe_expert_cache.py` 37 KB,
   `gguf_moe_staging.py` 12.5 KB, `test_gguf_expert_cache.py`) — directly addresses 512-expert
   × 48-layer residency on 32 GiB.
3. **ai-infos `csrc/gfx906_fa/`** (6 051 lines: Q8_0 paged-KV FA) if we want a Q8 KV cache on
   gfx906 — but note our model's KV is small relative to weights (weights 191 GB dominate), so
   this is a *second-order* win for us. Read it for the `v_dot4_i32_i8` QK-loop + fused
   gather-and-quantize pattern.
4. **ai-infos W8A16 int8 GEMV/GEMM** (`csrc/rocm/dense_gemv_gfx906.cu:593-1250`) — the closest
   existing template for a blockwise-scaled Q8_0 dense GEMV; it is per-*channel* scale, so a Q8_0
   port means swapping `s[n]` for `s[n, k/32]` plus the `Q8_0` 34-byte block layout.
5. **`0c33` patches**: TP2 push-AR (28 µs, bit-identical), DFlash2 fp16-residual overflow fix,
   int8-KV `triton_attn.py` one-liner. Cheap, documented, `git am`-ready.

### 4.3 Ignore / obsolete

* `ai-infos/triton-gfx906` (8-line patch, superseded by upstream Triton ≥3.8.0).
* `ai-infos/flash-attention-gfx906` as a *kernel* source (3-line config tweak); keep it only if
  something in our stack needs the `flash_attn` python package to import.
* `ai-infos/vllm-gfx906-mobydick` *as a tree* (v0.30.0 base, torch 2.13, 5 minors behind) — but
  its `docs/gfx906/` is the best-written gfx906 engineering corpus in existence; mine it.
* Nix/Strata/SGLang routes; `HSA_OVERRIDE_GFX_VERSION`; vLLM custom all-reduce.

### 4.4 Exact install commands for the target container

Base image (already local): `mixa3607/rocm-gfx906:7.14-complete-20260802001858`.

```bash
# --- 0. container ---
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 \
  --ipc=host --network host \
  -v /home/powerfulghost/dsh_inference_optimize:/w \
  -v /home/powerfulghost/qwen38-flash-next/models:/models:ro \
  mixa3607/rocm-gfx906:7.14-complete-20260802001858 bash

# --- 1. python 3.12 + pip (image ships python3.12 without pip) ---
apt-get update && apt-get install -y --no-install-recommends \
  python3.12-venv python3-pip build-essential git curl ninja-build \
  pkg-config protobuf-compiler libprotobuf-dev libdrm-dev ca-certificates
python3.12 -m venv /opt/venv --system-site-packages && . /opt/venv/bin/activate

# --- 2. torch 2.14.1+gfx906 (the ONLY gfx906 torch; do not let pip resolve torch) ---
export https_proxy=http://127.0.0.1:10808 http_proxy=http://127.0.0.1:10808
P=https://s3.arkprojects.space/py-gfx906/rocm7.14/torch-v2.14.1+gfx906.20261018172427
mkdir -p /wheels && cd /wheels && curl -sSLO $P/index.txt
while read -r f; do curl -sSLO "$P/$f"; done < index.txt
pip install --no-deps /wheels/*.whl
python -c "import torch;print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
# expect: 2.14.1+gfx906.20261018172427  7.14.60850  AMD Instinct MI50 32GB

# --- 3. triton: prefer the pytorch-rocm7.14 wheel (verify gfx906 first), else build 3.8.0 from src ---
pip install --no-deps "triton @ https://download.pytorch.org/whl/rocm7.14/triton-3.9.0-cp312-cp312-manylinux_2_28_x86_64.whl"
python - <<'EOF'
import torch, triton, triton.language as tl
@triton.jit
def k(a,b,c, N: tl.constexpr):
    i = tl.program_id(0)*64 + tl.arange(0,64)
    tl.store(c+i, tl.sum(tl.load(a+i)[:,None]*tl.load(b+i)[None,:], axis=0), mask=i<N)
x=torch.randn(256,device='cuda',dtype=torch.float16); y=x.clone(); z=torch.empty(64,device='cuda',dtype=torch.float32)
k[(4,)](x,y,z,256); print("triton gfx906 OK", z[:3])
EOF
# if that fails: build upstream 3.8.0 from source exactly as the fork does (see §2.2 Dockerfile.gfx906:44-52)

# --- 4. vLLM (our own master tree + the gfx906 kernel grafts) ---
cd /w/vllm
export PYTORCH_ROCM_ARCH=gfx906 VLLM_TARGET_DEVICE=rocm USE_ROCM=1
export MAX_JOBS=$(nproc) CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
export FETCHCONTENT_BASE_DIR=/tmp/vllm-deps
export VLLM_VERSION_OVERRIDE="0.35.0+gfx906.$(git rev-parse --short=12 HEAD)"
pip install -r requirements/rocm.txt
# CMAKE_HIP_FLAGS must go through CMAKE_ARGS (no spaces) - max-ilp scheduler
export CMAKE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm;-amgpu-sched-strategy=max-ilp"
python setup.py build_ext --inplace     # NOT `pip install -e .` (that does not compile)
python -c "import vllm; print(vllm.__version__)"

# --- 5. TP>=2 only: blocking-sync shim (one-time per venv) ---
cp /w/notes/07_patches/gfx906-blocking-sync.pth /opt/venv/lib/python3.12/site-packages/
export VLLM_GFX906_HIP_LIB_PATH=/opt/rocm/lib/libamdhip64.so.7

# --- 6. serve (shape of the command, not a validated config for our 191 GB model) ---
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_GFX906_HIP_LIB_PATH=/opt/rocm/lib/libamdhip64.so.7 \
VLLM_WORKER_MULTIPROC_METHOD=fork FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
vllm serve /models/Q8_0 --dtype float16 \
  --tensor-parallel-size 8 --max-model-len 32768 --max-num-seqs 4 \
  --max-num-batched-tokens 4096 --gpu-memory-utilization 0.82 \
  --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16]}'
```

### 4.5 Open gates this survey could not close

1. Does `triton-3.9.0` from `download.pytorch.org/whl/rocm7.14` contain gfx906 codegen (i.e. the
   `GCN5_1` ISA family)? The ai-infos fork pins **3.8.0 built from source** and explicitly records
   that "a fresh Triton *version* recompiles every Triton kernel on first boot (~450 s with a cold
   cache)" — so a version change is *supported*, just slow **[F]** `running.md:34-36`.
2. Whether `torch 2.14.1+gfx906` (one minor past anything either fork validated) breaks any of the
   `csrc/libtorch_stable/*` patches the ai-infos fork carries.
3. Whether Q8_0 (block-32 scale) MMVQ is fast enough on gfx906 with `v_dot4_i32_i8` at M=1 —
   `ttdxq` has `test_gguf_fixed_cols_gfx906.py` and `benchmark_gguf_mmvq.py` ready to answer it,
   but publishes no numbers in the README.
