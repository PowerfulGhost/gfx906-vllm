# 10 — Building & running vLLM on gfx906 (MI50): recipe, patches, numbers

Owner: agent `vllm-build`. Status: **in progress — major pivot at 17:05** (see §0).
Everything here is reproducible from `infra/` + the trees named in each section.

---

## 0. Base-tree pivot (2026-12-13 17:05, per coordinator)

| phase | base | outcome |
|---|---|---|
| A (abandoned) | vLLM master `fbf80a62a` branch `gfx906-opt`, tree `scratch/vllm-build` branch `feat/build-gfx906` | gfx906 platform gates written + verified on hardware; **no build attempted** (pivoted before compiling) |
| B (current) | `ttdxq/gfx906-vllm` `gfx906/main` @ `2d34adc8` (2026-12-11), tree `gfx906-vllm/` | contains the Qwen4Exp GGUF path, gfx906 HIP kernels, custom AR; build it against our stack |

The phase-A platform work is kept in `scratch/vllm-build` (branch `feat/build-gfx906`) and its
hardware-verified findings are still valid for the fork (§2), but the fork is the deliverable now.

---

## 1. Verified runtime stack (do not change without re-measuring)

Everything below was produced *inside* the container, never on the host (the host has no ROCm; the
venv's `bin/python` is a symlink to the host's python3.13 and cannot import torch).

```
$ ./infra/drun.sh --gpus 0 -- python3 -c "import torch,triton; ..."
torch   2.14.1+gfx906.20261018172427   torch.version.hip 7.14.60850
arch    torch.cuda.get_arch_list() == ['gfx906']    devices 1 (when --gpus 0)
triton  3.9.0                          (stock wheel from download.pytorch.org/whl/rocm7.14)
hipcc   HIP version: 7.14.60850-0000000  (clang 23)
image   gfx906-py:v2  (v1 lacks libhipfile.so.0, which libtorch_python.so needs)
tools   cmake 3.28.3, ninja 1.11.1, 32 host cores
```

* `gfx906-py:v2` = the 20260802 ROCm-7.14 gfx906 image **plus** one hand-placed
  `libhipfile.so{,.0,.0.3.0}` from `amdrocm-hipfile7.14_7.14.0-gfx906+20261018172427_amd64.deb`
  (`infra/Dockerfile.py`). There is no `/opt/rocm/.info/version`; use `hipcc --version`.
* hipBLASLt ships **0 gfx906 kernels** → rocBLAS only (`USE_HIPBLASLT=0`). rocBLAS has a gfx906
  Tensile file, so GEMM works.
* RCCL 2.30.4. **P2P works** on this box (peer access 0→1..7 True, 27–28 GB/s `copy_` vs 9–10 GB/s
  host-staged); an 8-rank all-reduce reaches 22.2 GB/s busbw @256 MB. → **do not** set
  `NCCL_P2P_DISABLE=1`.
* Baseline numbers to compare kernels against: HBM `hipMemcpy` 512 MiB = 809.4 GB/s; torch fp16
  4096³ matmul = 10.87 TFLOPS; rocBLAS fp16 4096³ = 12.69 TFLOPS; triton fp16 `tl.dot`
  1024³ = 6.70 TFLOPS (1.29× off rocBLAS).

## 2. gfx906 facts that bite vLLM (verified on hardware, phase A tree)

1. **amdsmi reports `gfx9006`** for MI50 on this stack. Any gfx-string parser must normalize it to
   `gfx906`, otherwise `_capability_from_gcn_arch` raises (`>4 digits`) or mis-parses. Verified:
   `R._query_gcn_arch_from_amdsmi()` → `'gfx9006'` before the patch.
2. **`_ON_CDNA` matches `gfx906` by substring** (`"gfx9" in "gfx906"`), so stock vLLM classifies the
   MI50 as CDNA while `get_cdna_version() == 0`. Consequences on the stock tree, all measured:
   `supports_fp8()` True (wrong), `use_rocm_custom_paged_attention(...)` True for head 128/block 16
   (wrong → would call a kernel whose body is `UNREACHABLE_CODE` on gfx906), aiter gates mis-evaluated.
   Fix: exclude gfx906 from `_ON_CDNA` and add `on_gfx906()`.
3. **No bf16 ALU.** bf16 runs (emulated) but is ~2× slower: fp16 vs bf16 matmul 8.65 vs 4.42 TFLOPS
   @1024³, 0.174 vs 0.056 TFLOPS @M=1; bf16 rel-err 2.9e-3 vs 3.6e-4. → **model weights must be
   fp16**; `--dtype auto` must not pick bf16.
4. **Attention**: the native ROCm paged-attention kernel does not exist for gfx906;
   `csrc/rocm/attention_kernels.cuh`'s gfx9 branch is gfx90a/gfx942/gfx950 only and everything else
   aborts. Use `TRITON_ATTN` (pure Triton, `tl.dot`, works — runtime measured `tl.dot` fp16 on gfx906).
5. **Skinny GEMMs / wvSplitK** are gfx9(=90a/942/950)/gfx11 only in upstream's Python gate
   (`on_gfx9()` is False for gfx906), and `csrc/rocm/skinny_gemms.cuh` **cannot compile for gfx906**:
   `DOT2C` is only defined for `__HIP__GFX1X__`/gfx950/`__HIP__GFX9__`, so gfx906 is an undeclared
   identifier. Exclude gfx906 from `VLLM_SKINNY_ARCHES` (same mechanism as gfx1250) if it breaks.
6. `NCCL_RAS_ENABLE=0` is set automatically by vLLM on any ROCm build (RCCL 2.30 abort-at-exit bug).

## 3. Phase-A patches (master tree, kept for reference)

File: `scratch/vllm-build/vllm/platforms/rocm.py`, branch `feat/build-gfx906`, 35 insertions.
Each item was checked by importing the module in the container on GPU 0.

| # | change | why |
|---|---|---|
| 1 | `_query_gcn_arch_from_amdsmi`: `gfx9006 -> gfx906` | fact §2.1 |
| 2 | `_ON_GFX906`, `on_gfx906()` | needed by all gates below |
| 3 | `_ON_CDNA = (…"gfx9"… or gfx1250) and not _ON_GFX906` | fact §2.2 |
| 4 | `use_rocm_custom_paged_attention()` → `False` on gfx906 | fact §4 |
| 5 | `supports_fp8()` → `... and not on_gfx906()` | gfx906 has no fp8 matrix cores |
| 6 | backend priority: TRITON_ATTN swapped before ROCM_ATTN on gfx906 | fact §4 |
| 7 | `RocmPlatform.supported_dtypes` → `[float16, float32]` on gfx906 | fact §3 (drives `--dtype auto`) |
| 8 | `check_and_update_config`: explicit `bfloat16` → `float16` + warning | fact §3 (safety net) |

## 4. Phase-B build (fork `ttdxq/gfx906-vllm`) — **SUCCESS**

Command (single entry point, reproducible):

```bash
./infra/build_vllm_gfx906.sh --deps    # python deps into /opt/venv (torch/triton pinned)
./infra/build_vllm_gfx906.sh --build   # cmake+ninja HIP build, editable install
./infra/build_vllm_gfx906.sh --check   # import + platform checks on GPU 0
```

Inside the container the build stage is exactly:

```bash
export VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx906 CMAKE_HIP_ARCHITECTURES=gfx906
export MAX_JOBS=28 CMAKE_BUILD_PARALLEL_LEVEL=28 VLLM_ROCM_USE_AITER=0 VLLM_USE_PRECOMPILED=0
export CMAKE_PREFIX_PATH=<repo>/infra/cmake/hipfile-prefix
python3 -m pip install -e . --no-build-isolation --no-deps -v
```

Result: `Successfully installed vllm-0.1.dev12444+g2d34adc8c.rocm714` (log
`logs/gfx906vllm_build.log`). Extensions built in the tree: `_C.abi3.so`,
`_C_stable_libtorch.abi3.so`, `_moe_C_stable_libtorch.abi3.so`, `_rocm_C.abi3.so`,
`cumem_allocator.abi3.so`, `spinloop.abi3.so`, `fs_io_C.abi3.so`. **Zero HIP/C++ compile
errors on gfx906 with ROCm 7.14** — the fork's `csrc/quantization/gguf`, `csrc/rocm/skinny_gemms*`
and the gfx906 attention kernels all compile. The slowest object was
`csrc/quantization/gguf/gguf_kernel.cu` (~6 min of clang/ptxas on its own).

### Build issues found and fixed (in order)

| # | symptom | root cause | fix |
|---|---|---|---|
| B1 | `pip install -r requirements/common.txt` → `ResolutionImpossible` | `mistral_common[image]` requires `numpy<2.4` on py3.12; numpy 2.5.5 is part of the verified torch stack | generated `infra/reqs/fork-common-gfx906.txt` = common.txt minus that one line (only Mistral model code imports it) |
| B2 | `cmake` configure: `Could not find a package configuration file provided by "hipfile"` from `torch/share/cmake/Caffe2/public/LoadHIP.cmake:79` | torch 2.14.1+gfx906 does `find_package(hipfile REQUIRED)` for ROCm >= 7.14; the image has only the runtime `.so` (`/opt/rocm/lib/libhipfile.so.0`), no CMake package | `infra/cmake/hipfile-prefix/lib/cmake/hipfile/hipfileConfig.cmake` (stub: torch uses nothing but the version) + `CMAKE_PREFIX_PATH` |
| B3 | `import vllm; import triton` → SIGSEGV | `vllm/env_override.py::_maybe_promote_torch_symbols_for_rocm()` dlopen()s `libtorch_cpu.so` `RTLD_GLOBAL` before `import torch`; poisons `triton._C.libtriton` load (reported by agent `gguf-loader`) | `HSA_TOOLS_LIB=1` (the promotion is explicitly skipped when it is set, env_override.py:122). Costs only torch.profiler GPU tracing. Set in both wrappers. No source patch needed |

Deps note: `requirements/rocm.txt` extras (conch-triton-kernels, amd-quark, tilelang,
mooncake, fastsafetensors, datasets, peft, runai-model-streamer, numba, timm, grpcio) are
deliberately not installed; none is imported by the text-only serve path so far
(list kept in `infra/reqs/skip-gfx906.md`).

### Runtime environment that must be set for every run

```
PYTHONPATH=/opt/rocm/share/amd_smi   # image ships amdsmi 26.5.0 python bindings; not in venv
HSA_TOOLS_LIB=1                      # build/run wrapper (triton load-order segfault)
```

`infra/run_vllm_gfx906.sh` sets these plus `VLLM_ROCM_USE_AITER=0`,
`VLLM_WORKER_MULTIPROC_METHOD=fork`, `--dtype float16`, `--enforce-eager` (disable with
`--no-enforce-eager`).

## 4b. What the fork actually adds for gfx906 (evidence, not README claims)

17 files under `csrc/` contain gfx906-specific code:

```
csrc/mamba/gfx906_decode_kernels.cu          GDN decode (single-token) kernels
csrc/attention/gfx906_prefill_attn.cu        prefill attention
csrc/quantization/gguf/{gguf_kernel.cu,mmq.cuh,mmvq.cuh,mmvq_prepared.cuh,
                        moe.cuh,moe_vec.cuh,vecdotq.cuh}   Q8_0/other MMQ+MMVQ+MoE
csrc/custom_all_reduce.cuh, custom_collective_common.cuh   push-based custom AR
csrc/rocm/skinny_gemms_llmm1.cu, csrc/layernorm_kernels.cu, csrc/ops.h,
csrc/torch_bindings.cpp, csrc/libtorch_stable/moe/*
```

Python side (`vllm/platforms/rocm.py`): the fork already has `on_gfx906()`, excludes gfx906
from `_ON_CDNA`, forces `TRITON_ATTN` first in `_get_backend_priorities`, returns
`[float16, float32]` from `_rocmsupported_dtypes()` (bf16 opt-in via
`VLLM_ROCM_GFX906_ALLOW_BF16=1`), and enables `use_custom_allreduce()` for gfx906.
`vllm/v1/attention/ops/triton_unified_attention_gfx906.py` is a dedicated gfx906-tuned
Triton unified-attention kernel with decode/prefill scheduling knobs.

gfx906/GGUF/Qwen4Exp env knobs (defaults in `vllm/envs.py`, all on unless noted):
`VLLM_ROCM_USE_GFX906_TRITON_CAUSAL_CONV1D_UPDATE` (off),
`VLLM_ROCM_GFX906_ALLOW_BF16` (off), `VLLM_QWEN4EXP_{GDN_CHUNK_PREFILL,HC_GEMV,
SHARED_EXPERT_GATE_GEMV,GDN_OUT_PROJ_GEMV,SMALL_M_GEMV,GDN_KV_STATE}`,
`VLLM_GGUF_{MOE_EXPERT_GRAPH,MOE_PREFILL_REUSE,MOE_PREFILL_FUSED_ACT,MOE_WIDE_MMQ}` (on),
`VLLM_GGUF_{MMQ_GRIDSWAP,Q8_0_M1_SPECIALIZE,SHARED_ACTIVATION,PREFILL_BLOCK_ALIGN}` (off).

## 5. Runtime results (measured 2026-12-13 17:26-18:05, GPU0/GPU3, image gfx906-py:v2)

See `notes/10_runtime_matrix.csv` for the machine-readable matrix.

### 5.1 TP1 dense model — WORKS

```
./infra/run_vllm_gfx906.sh --mode offline --model scratch/models/Qwen3-0.6B --gpus 0 \
    --max-model-len 2048 --prompt "The capital of France is"        # --max-tokens 64
```

| run | load s | 64 tok | decode tok/s | output (greedy, temperature 0) |
|---|---|---|---|---|
| cold (JIT) | 14.7 | 3.35 s (32 tok) | 9.54 | " Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijing. The capital of Japan is Tokyo. The capital" |
| warm | 9.4 | 1.46 s | **43.71** | " Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijing. The capital of Japan is Tokyo. The capital of India is New Delhi. The capital of Brazil is Brasilia. The capital of Egypt is Cairo. The capital of South Africa is Cape Town. The capital" |

Engine facts from the log: V1 engine, `dtype=torch.float16`, `enforce_eager=True`,
`quantization=None`, KV cache 26.43 GiB = 247,360 tokens @2048 ctx, LBNHC KV layout,
`gfx906 HIP spec scan skipped … hs=128 qh=16 kvh=8 bs=64` (the fork's gfx906
unified-attention tuning path was used).

### 5.2 OpenAI API server — WORKS

`./infra/run_vllm_gfx906.sh --model scratch/models/Qwen3-0.6B --gpus 0 --port 8000`
→ `/v1/models` OK; `POST /v1/completions` 32 tokens in 0.80 s = **40.0 tok/s**, same text as
the offline run.

### 5.3 Qwen4Exp dummy weights — MODEL PATH WORKS

```
./infra/run_vllm_gfx906.sh --mode offline --model scratch/models/qwen4exp-dummy --gpus 0 \
    --max-model-len 1024 --prompt "Hello" -- --load-format dummy
```
Resolved `Qwen4ExpForCausalLM`, load_format=dummy, hybrid **BLNHC** KV cache layout, all four
gfx906 kernel families exercised (GDN chunk/decode, QSA indexer + sparse attention, fused
MoE, hyper-connection, PLE n-gram embedding). Generated 32 tokens of `HelloHello…`
(random weights → meaningless text, as expected), status ok. First-run cost: load 238.7 s
(the FLA/QSA/MoE Triton kernels autotune on gfx906 and the results are cached in
`~/.triton/cache`; 300+ cache entries), generate 35.4 s, 0.90 tok/s.

### 5.3b Server latency (measured by agent `bench`, L3 harness, same server)

512-token prompt (exact ids), concurrency 1, 256 output tokens, greedy, 3 reps + warmup:

| metric | median | notes |
|---|---|---|
| TTFT | **30.61 ms** | client-side, includes HTTP + queue |
| TPOT | **21.73 ms** | → **46.0 tok/s/user** decode |
| output tok/s (decode only) | **46.20** | n_out verified 256 every rep |
| aggregate out tok/s | 45.93 | |

Artifact: `results/2026-12-13/l3/20261213T095414Z-qwen3-0.6b-s1/metrics.json`
(`bench/runner.py l3 --cell S1 --reps 3 --warmup 1`, tag `qwen3-0.6b-s1`). My own 5-request
streaming check on the same server: median TTFT 37.2 ms, TPOT 21.7 ms (consistent).

### 5.4 TP>1 — **HANG (open blocker)**

TP2 on GPUs 0+3, Qwen3-0.6B fp16, `--enforce-eager`, 64 tokens:
engine init succeeds (KV cache 505,536 tokens, 2 ranks, `world_size=2 backend=nccl`), then the
first `sample_tokens` RPC never returns:

* default (fork's custom AR): `cuda_communicator` logs `Using ['CUSTOM', 'PYNCCL'] all-reduce
  backends`; one rank's GPU sits at **97-100 %** utilization (spin-wait), the main process is
  blocked in `EngineCore.step → MultiprocExecutor.sample_tokens → get_response`, rank 1 waits in
  its shm queue.
* `--disable-custom-all-reduce` (RCCL only): same hang, **no** GPU spin; rank 0's worker is
  blocked in `AsyncOutput.get_output → copy_event.synchronize()` while rank 1 is idle.
* Control: plain `torch.distributed` 2-rank `all_reduce` on the same two GPUs works
  (`x[0] == 2.0` on both ranks, RCCL 2.30.4), so it is not a broken RCCL.

Not yet root-caused; candidates: the fork's async-output/`sample_tokens` path in TP mode, or a
collective divergence between ranks. `gguf-loader`'s TP4 run on the same tree shows the same
signature (one GPU pinned at 100 %). Note the fork's own README pairs TP with a **self-compiled
RCCL 2.32.3 for gfx906**, which we do not have. TP8 not attempted (board busy; same blocker).

Also tried and still hangs: `--async-scheduling` (API server, `--no-...` symmetric flag
accepted, server started and answered `/v1/models`, but a 4-token `/v1/completions` never
completed). So it is not the async-output handoff. Server-side TP2 log evidence:
`world_size=2 rank=0/1 … backend=nccl`, `Using ['PYNCCL'] all-reduce backends`, KV cache
505,536 tokens allocated, then silence after the first `gfx906 HIP spec scan` line.

Reproduce: `./infra/run_vllm_gfx906.sh --mode offline --model scratch/models/Qwen3-0.6B
--gpus 0,3 --tp 2 --max-model-len 2048 --prompt "The capital of France is"`. Planned rows and the exact commands:

| model | weights | TP | GPUs | dtype | cmd |
|---|---|---|---|---|---|
| Qwen3-0.6B | f16 (loaded from bf16 ckpt) | 1 | 0 | float16 | `./infra/run_vllm_gfx906.sh --mode offline --model scratch/models/Qwen3-0.6B --gpus 0` |
| Qwen3-0.6B | f16 | 2 | 0,1 | float16 | same + `--tp 2` |
| Qwen3-0.6B | f16 | 8 | 0-7 | float16 | same + `--tp 8` |
| qwen4exp-dummy | dummy (random) | 1 | 0 | float16 | `--model scratch/models/qwen4exp-dummy --load-format dummy` |
| Qwen3.8-Flash-Next Q8_0 | GGUF (real) | 8 | 0-7 | float16 | delegated to agent `gguf-loader` |

Environment checks that do **not** need a GPU (all verified green before the first run):

```
python3 -c "import vllm; import triton"            # with HSA_TOOLS_LIB=1
import vllm._C / _rocm_C / _C_stable_libtorch      # load OK
torch.ops._C.ggml_dequantize, ggml_mul_mat_vec_a8, paged_attention_v1,
torch.ops._rocm_C.qwen4exp_hc_mix                  # registered
AutoTokenizer.from_pretrained(Qwen3-0.6B)          # [785, 6722, 315, 9625, 374]
AutoConfig.from_pretrained(qwen4exp-dummy)         # Qwen4ExpTextConfig, ple_layer_ids [1]
```

### Dummy Qwen4Exp configs for `--load-format dummy`

`scratch/models/qwen4exp-dummy/` is a hand-written tiny Qwen4Exp text config
(`Qwen4ExpTextConfig`, 2 layers = 1 GDN (`linear_attention`) + 1 QSA (`indexed_attention`),
hidden 256, 4 Q / 2 KV heads, head_dim 64, 4 experts top-2, hc 4/32, indexer 2/1/64,
budget 64, ngram size 3 x 8 heads, `ngram_vocab_size_base` 1024 so the PLE table is ~0.3 M
params instead of 51 B, PLE on layer 1). `scratch/models/qwen4exp-dummy-nople/` is the same
with `ple_layer_ids: []` (no host-mmap'd n-gram table) as a fallback if the PLE dummy path
needs a real checkpoint file.
