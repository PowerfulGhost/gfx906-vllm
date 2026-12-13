# 01 — RUNTIME report: working PyTorch/Triton/RCCL compute stack on AMD MI50 (gfx906)

Author: runtime agent. Date: 2026-12-13. Workspace: `/home/powerfulghost/dsh_inference_optimize`.

**Bottom line:** we have a *working and fast* GPU compute stack on 8x MI50 (gfx906) —
`torch 2.14.1+gfx906` (ROCm 7.14.60850) + `triton 3.9.0` + RCCL 2.30.4 in image
`gfx906-py:v2`, driven by `infra/drun.sh`. rocBLAS fp16 reaches 12.69 TFLOPS, HBM 1.3 TB/s,
P2P 27-28 GB/s, 8-rank all-reduce 22.2 GB/s busbw, Triton and torch.compile both work.
The one hard constraint: **the official `torch 2.15.0+rocm7.14` wheel must not be used — it has
zero gfx906 device code.**

---

## 1. The first gate: official torch 2.15.0+rocm7.14 has NO gfx906 code objects

The task said to inspect the wheel for gfx906 code objects before installing. That inspection
killed the wheel:

```
/tmp/torch-2.15.0-rocm714-cp312.whl   1,732,070,547 B
unzip -l  -> torch/lib/libtorch_hip.so = 504,557,825 B
readelf -S -W libtorch_hip.so:
  [11] .hip_fatbin PROGBITS 0x5f7d000 off=0x5f7d000 size=0x13503922 (324,024,610 B)
od -j 0x5f7d000 : 43 43 4f 42 03 00 01 00 ... 28 b5 2f fd
```

`CCOB` is clang's **compressed** offload-bundle magic (`OffloadBundleCompressedMagic`) followed by
zstd frames (`28 b5 2f fd`). This is why naive inspection is misleading:

- `grep -c __CLANG_OFFLOAD_BUNDLE__ libtorch_hip.so` → **0** (bundles are compressed)
- `strings | grep gfx906` → **1** hit, at file offset 70,894,390, inside a *marketing-name table*
  (`gfx803\0gfx900\0gfx906\0...\0MI350X\0MI325X\0...\0RX 9070\0`) — not device code.

Decompressing all 1252 `CCOB` blobs (zstd) and extracting `amdhsa--<arch>` target IDs:

| Bundles | Arch set |
|---|---|
| 1022 | `gfx942`, `gfx950` |
| 220 | `gfx908`, `gfx90a`, `gfx942`, `gfx950`, `gfx1030`, `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201`, `gfx1250` |
| **0** | **gfx906** |

gfx908 (MI100) is supported, gfx906 (MI50) was explicitly dropped from that build's arch list.
Also `torch/lib/aotriton.images/` contains only `amd-gfx110x/115x/120x/1250` → no gfx906
FlashAttention either. **Reported to the coordinator immediately** (as instructed); the plan changed
from "use the official wheel" to "get a gfx906 build".

### The build we do use
`https://s3.arkprojects.space/py-gfx906/rocm7.14/torch-v2.14.1+gfx906.20261018172427/index.txt`
(discovered by the lead) provides gfx906-only wheels built against this exact ROCm 7.14:

```
torch-2.14.1+gfx906.20261018172427-cp312-cp312-linux_x86_64.whl       273,467,134 B
torchvision-0.29.0+gfx906.20261018172427-cp312-cp312-linux_x86_64.whl   1,194,766 B
torchaudio-2.11.0+gfx906.20261018172427-cp312-cp312-linux_x86_64.whl    1,454,691 B
```
Same static analysis on that `libtorch_hip.so` (182,880,880 B): **229/229 `CCOB` blobs contain
`gfx906`** (and nothing else). Confirmed at runtime: `torch.cuda.get_arch_list() == ["gfx906"]`.

A source build (`infra/build_torch_gfx906.sh`, `infra/torch_build_env.sh`, prepared and **not
launched** — cancelled when the prebuilt wheels were found) remains as a fallback for a future
torch version bump.

---

## 2. Images

| Tag | What | Where |
|---|---|---|
| `mixa3607/rocm-gfx906:7.14-complete-20260802001858` | base ROCm 7.14.60850 / clang 23 / Ubuntu 24.04 / python3.12, no pip | upstream |
| `gfx906-py:v1` | base + `python3-pip python3-venv python3-dev build-essential cmake ninja-build pkg-config git curl ca-certificates jq numactl libnuma-dev procps vim less` | `infra/Dockerfile.py` |
| **`gfx906-py:v2`** | v1 + `libhipfile.so.0` | `infra/Dockerfile.py` (default in drun.sh) |

Build command (build args are passed explicitly into the `RUN` env because `ARG` is not an env var):

```
docker build --network host -f infra/Dockerfile.py \
  --build-arg http_proxy=http://127.0.0.1:10808 \
  --build-arg https_proxy=http://127.0.0.1:10808 \
  --build-arg no_proxy=localhost,127.0.0.1,192.168.2.0/24 -t gfx906-py:v2 .
```
The base image's `ENV ROCM_PATH=/opt/rocm`, `PATH=/opt/rocm/bin:...`, `ROCM_BUILD=...` are kept
untouched.

### Why v2 exists (a real blocker, hit and fixed)
`import torch` on v1 died with:

```
ImportError: libhipfile.so.0: cannot open shared object file: No such file or directory
```
`ldd torch/lib/libtorch_python.so` → `libhipfile.so.0 => not found`. torch 2.14 has a hard
`DT_NEEDED` on hipFile (ROCm 7.1+ async file API). The 20260802 image predates hipFile in the
gfx906 apt repo, and `apt-cache search hipfile` inside the image found nothing (the repo *now*
has `amdrocm-hipfile7.14`). Installing that package with apt would have pulled the October rebuild
of the whole ROCm stack, so instead `infra/Dockerfile.py` downloads the single `.deb`
(`pool/main/a/amdrocm-hipfile7.14/amdrocm-hipfile7.14_7.14.0-gfx906+20261018172427_amd64.deb`,
101,296 B) and extracts **only** `libhipfile.so{,.0,.0.3.0}` into `/opt/rocm/lib/` and
`/opt/rocm/core-7.14/lib/`. Note the package installs into `core-7.14/lib`, not `lib`.

---

## 3. The venv (persistent, container-visible)

`/home/powerfulghost/dsh_inference_optimize/venv`, mounted at `/opt/venv`.
Created by the *container's* python3.12 (3.12.3); `venv/pyvenv.cfg` → `executable=/usr/bin/python3.12`.

> **Trap:** `venv/bin/python3 -> /usr/bin/python3` is an absolute symlink, so running
> `venv/bin/python` **on the host** gives the host's python 3.13 and no ROCm libs. Always go through
> `infra/drun.sh`.

Reproducible: `infra/setup_venv.sh` (`./infra/drun.sh --gpus none -- bash infra/setup_venv.sh`).
Pins: `infra/requirements-lock.txt`. Note the official `triton==3.9.0` wheel from
`download.pytorch.org/whl/rocm7.14` (285.7 MB) works as-is — no gfx906 fork was needed
(searched: `s3.arkprojects.space/py-gfx906/rocm7.14/` (5 path guesses, all 404; bucket listing
denied), GitHub releases of `nlzy/triton-gfx906` and `ai-infos/triton-gfx906` (none); the only
public gfx906 triton is source under branch `gfx906/v3.x.x`, unforked for 3.9).

---

## 4. Validation results (each item = one script under `infra/bench/`)

Container flags for every GPU run:
`--device=/dev/kfd --device=/dev/dri --group-add video --group-add 992 --group-add 993
--user 1000:1000 --ipc=host --network host --shm-size=64g`, env
`LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib/llvm/lib`, `PATH=/opt/venv/bin:/opt/rocm/bin:...`,
`PYTORCH_ROCM_ARCH=gfx906` — all wrapped by `infra/drun.sh`.

### 4.1 Environment (`bench_env.py`) — PASS
```json
{"torch_version":"2.14.1+gfx906.20261018172427","torch_hip":"7.14.60850","is_available":true,
 "device_count":1,"arch_list":["gfx906"],"device_name":"AMD Instinct MI60 / MI50",
 "gcnArchName":"gfx906:sramecc+:xnack-","total_memory_bytes":34342961152,
 "total_memory_gib":31.98,"multi_processor_count":60,"warp_size":64}
```
Command: `./infra/drun.sh --gpus 0 -- python infra/bench/bench_env.py`

### 4.2 dtypes / correctness (`bench_dtypes.py`) — PASS (fp16, bf16, fp32 all run)
Elementwise `x+y`, `normal_()`, `randn`, `.float()` all OK in fp16/bf16/fp32 (this is what the
official 2.15 wheel could not do). 1024^3 matmul vs fp32 CPU reference:

| dtype | rel_err_mean | rel_fro | ms | TFLOPS |
|---|---|---|---|---|
| fp32 | 5.4e-7 | 6.1e-7 | 0.332 | 6.47 |
| fp16 | 3.5e-4 | 3.6e-4 | 0.248 | **8.65** |
| bf16 | 2.8e-3 | 2.9e-3 | 0.486 | **4.42** |

**bf16 works but is 1.96x slower than fp16** (gfx906 has no native bf16 → emulated) and ~8x less
accurate. **Plan-level fact: force fp16, never bf16.**

### 4.3 HBM bandwidth (`bench_hbm.py`) — PASS
| op | buffer | ms | GB/s |
|---|---|---|---|
| `copy_` fp32 | 512 MiB | 1.333 | 805 |
| `copy_` fp32 | 1 GiB | 2.673 | **803** |
| `copy_` fp16 | 256 MiB | 0.656 | 819 |
| `add` (out-of-place) fp32 | 512 MiB | 1.223 | **1317** |
| `add` fp16 | 256 MiB | 0.612 | 1316 |

(MI50 HBM2 spec is 1024 GB/s; 803 GB/s on a 1 GiB copy and 1317 GB/s for 3-byte-per-element add are
consistent with that, i.e. the memory path is healthy.)

### 4.4 Compute, rocBLAS via torch (`bench_gemm.py`) — PASS
N=K=4096:

| M | fp16 ms | fp16 TFLOPS | bf16 TFLOPS | fp32 TFLOPS |
|---|---|---|---|---|
| 1 | 0.1939 | 0.173 (173 GB/s mem-bound) | 0.056 | 0.273 |
| 16 | 0.2198 | **2.44** | 0.90 | 4.20 |
| 512 | 1.3058 | **13.16** | 5.37 | 7.83 |
| 4096 | 12.644 | 10.87 | 5.92 | 10.41 |

Direct `hipblasGemmEx` (HIP C++ cross-check, `bench/hip_smoke.cc`): fp16 4096^3 = **10.835 ms =
12.69 TFLOPS**, i.e. torch's dispatch costs ~17% at that shape vs calling rocBLAS directly.

### 4.5 P2P (`bench_p2p.py`) — PASS, and P2P is worth using
| path | 256 MiB | GB/s |
|---|---|---|
| `can_device_access_peer(0,i)`, i=1..7 | — | **all True** |
| `tensor.copy_` GPU0→GPU1 | 9.436 ms | 28.45 |
| `tensor.copy_` GPU0→GPU2..7 | 9.81-9.86 ms | 27.2-27.4 |
| host-staged via pinned memory | 25.6-29.0 ms | 9.3-10.5 |

**P2P works and is 2.9x faster than host staging.** Note: the published 8x-MI50 recipe sets
`NCCL_P2P_DISABLE=1`; on *this* rig that is unnecessary and costs ~2.9x on peer traffic. (Keep it
in mind if RCCL ever hangs — that is the fallback switch, but our runs completed cleanly.)

### 4.6 RCCL (`bench_rccl.py`) — PASS
backend `nccl` (= RCCL 2.30.4), one rank per GPU, all-reduce:

| world | 64KB | 1MB | 16MB | 256MB |
|---|---|---|---|---|
| 8 | 0.119 ms / 0.97 GB/s | 0.217 ms / 8.47 | 1.398 ms / 21.00 | 21.15 ms / **22.21** |
| 4 | 0.078 ms / 1.26 | 0.157 ms / 10.00 | 1.255 ms / 20.05 | 19.31 ms / 20.85 |
| 2 | 0.053 ms / 1.23 | 0.125 ms / 8.38 | 1.027 ms / 16.34 | 15.55 ms / 17.26 |

(ms / **busbw GB/s**, `busbw = algbw * 2(n-1)/n`.)
Ring vs tree at 8 ranks: `NCCL_ALGO=Ring` **22.21** GB/s @256MB (= the auto choice, identical
numbers) vs `NCCL_ALGO=Tree` **18.45** GB/s. At 64KB Ring is worse (0.54 vs 0.77 busbw) — leave
small-message algorithm selection on auto. 22 GB/s busbw on PCIe matches the measured 27-28 GB/s
per-link P2P.

### 4.7 Triton 3.9.0 (`bench_triton.py`) — PASS
```
triton_target = GPUTarget(backend='hip', arch='gfx906', warp_size=64)
vector_add : ok, max_err 0.0, first compile 0.50 s
matmul 1024^3 fp16, block (64,64,32,8): compile 0.36 s
   triton 0.320 ms = 6.70 TFLOPS | rocBLAS 0.247 ms = 8.68 TFLOPS | ratio 1.29x | rel_err 0.0
```
**Triton is viable on gfx906** and is within 29% of rocBLAS with a *default, untuned* tutorial
kernel — so there is headroom. (4096^3 comparison not run: the GPUs were handed to another agent's
llama.cpp baseline at that moment; the 1024^3 ratio is the relevant signal and the script takes
`--M/--N/--K` to reproduce it.)

### 4.8 torch.compile (`bench_compile.py`) — PASS
```
elementwise gelu(x+y)*2 fp16 4096^2 : compile 3.7 s, max_err 0.0078, eager 0.360 ms -> compiled 0.156 ms  (2.3x)
matmul+bias 2048x4096x2048 fp16      : ok, compile 0.1 s, max_err 0.25
```
Inductor's triton backend works; no gfx906-specific fallbacks needed.

### 4.9 HIP C++ (`bench/hip_smoke.cc`) — PASS
`hipcc -O3 --offload-arch=gfx906 -o /tmp/hip_smoke hip_smoke.cc -lhipblas` compiles clean and runs:
```
hipGetDeviceCount=1
dev0: AMD Instinct MI60 / MI50 arch=gfx906:sramecc+:xnack- mem=31.98 GiB CUs=60 warp=64
add  512MiB: 2.339 ms -> 688.6 GB/s (3 B/elem)      # naive 1024x256 grid, not tuned
copy 512MiB: 1.327 ms -> 809.4 GB/s (2 B/elem)      # matches torch's 803-805
rocBLAS fp16 gemm 4096^3: 10.835 ms -> 12.69 TFLOPS
HIP_SMOKE_OK
```
Gotcha recorded: `hipblasGemmEx` in ROCm 7.14 takes `hipDataType` + `hipblasComputeType_t`
(`HIP_R_16F`, `HIPBLAS_COMPUTE_32F`) — the old `hipblasDatatype_t`/`HIPBLAS_R_32F` form no longer
compiles; and `__half` needs `<hip/hip_fp16.h>`.

---

## 5. Verdict: what kernel technology to use on gfx906

| Technology | Verdict | Evidence |
|---|---|---|
| **rocBLAS** (`torch.matmul`, `hipblasGemmEx`) | **VIABLE, primary GEMM** | 12.69 TFLOPS fp16 @4096^3 direct; 13.16 @M=512; gfx906 Tensile lib present |
| **Triton 3.9.0** | **VIABLE** for custom/fused kernels | compiles for gfx906, `tl.dot` correct, 1.29x off rocBLAS untuned |
| **HIP C++** | **VIABLE**, full control | `hipcc --offload-arch=gfx906` clean; hipBLAS/RCCL usable |
| **torch.compile (inductor)** | **VIABLE** | 2.3x on elementwise, triton codegen OK |
| torch aten GPU kernels | viable **only** with the gfx906 wheel | official 2.15 wheel: 0 gfx906 objects |
| **hipBLASLt** | **NOT available** on gfx906 | 0 gfx906 kernel files; must force rocBLAS |
| **aotriton FlashAttention** | **NOT available** on gfx906 | wheel only has gfx110x/115x/120x/1250 |
| **bf16** | works but **avoid** | 1.96x slower, 8x worse error than fp16 |
| **P2P / RCCL** | **works, keep enabled** | 27-28 GB/s P2P vs 9-10 host-staged; 22.2 GB/s busbw 8-rank |

Implications for the vLLM port: GEMM (the dominant cost) is fine; attention must come from a
Triton FA kernel (or math), not aotriton; MoE grouped-GEMM must go through rocBLAS/Triton (no CK,
no hipBLASLt); dtype must be fp16; tensor-parallel collectives are usable at 22 GB/s.

---

## 6. Deliverables in this repo

| Path | What |
|---|---|
| `infra/Dockerfile.py` | builds `gfx906-py:v1` (python toolchain) and `:v2` (+hipfile) |
| `infra/drun.sh` | the one way to run GPU jobs; flags/env/topology/venv/userns all handled |
| `infra/setup_venv.sh` | reproducible venv install (prebuilt gfx906 wheels + triton 3.9.0) |
| `infra/requirements-lock.txt` | pinned package set |
| `infra/gpu_alloc.sh` | lease-based GPU pool: `acquire/release/status/reap`, flock-atomic |
| `infra/sysinfo.md` | one-page facts + numbers table |
| `infra/bench/bench_env.py` … `bench_compile.py`, `hip_smoke.cc` | the 8 validations + HIP cross-check |
| `infra/build_torch_gfx906.sh`, `infra/torch_build_env.sh` | source-build fallback (not used) |

### drun.sh contract (used by every other agent)
```
./infra/drun.sh [--gpus 0,1 | all | none] [--name X] [--env K=V] -- <cmd...>
```
mounts `$HOME`, the repo, `/tmp` at identical absolute paths + `venv` at `/opt/venv`, runs as
`uid:gid` with supplementary groups 44/992/993, `--ipc=host --network host --shm-size=64g`,
`PATH=/opt/venv/bin:/opt/rocm/bin:...`, `LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib/llvm/lib`,
`PYTORCH_ROCM_ARCH=gfx906`, `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES`, proxy vars,
`HSA_ENABLE_SDMA=1`, `GPU_MAX_HW_QUEUES=4`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0`.
Verified: `rocm-smi` works as uid 1000 and `python -c "a@b"` runs on GPU.

### gpu_alloc.sh contract
```
eval "$(./infra/gpu_alloc.sh acquire 2 myjob 30)"   # DEVICES=0,1  LEASE=<id>
./infra/gpu_alloc.sh release <id> | status | reap
```
JSON lease in `scratch/gpu_leases/<id>.json` = `{id,devices,count,label,owner_pid,hostname,
created,expires,ttl_minutes}`; all mutations under `flock` on `scratch/gpu_leases/.pool.lock`.
Tested: two concurrent acquires get **disjoint** devices (`0,1` and `2,3,4`); a 4-GPU request with
3 free is refused (`exit 1`, `error: need 4 GPU(s), only 3 free (free: 5 6 7)`); expired/orphaned
leases are reaped (60 s pid grace so a lease taken through `$(...)` is not stolen at startup).

---

## 7. Failures / gotchas worth remembering

1. **Official torch 2.15.0+rocm7.14 → no gfx906 code** (§1). Fatal for that wheel; use the s3 build.
2. **`ImportError: libhipfile.so.0`** → image v2 (§2).
3. `docker run` without `-w` starts in `/` and relative paths break → `drun.sh` passes `-w "$PWD"`.
4. `values: 'gfx906'` in the *official* wheel is only a marketing-name string; never trust
   `strings` for arch support — decompress `.hip_fatbin` (CCOB/zstd) or check
   `torch.cuda.get_arch_list()` at runtime.
5. `apt-cache search hipfile` needs `apt-get update` first; and the gfx906 repo only got hipFile
   after the 2026-08-02 image was built.
6. `rocm-smi` works inside the container as uid 1000 with `--group-add 44 --group-add 992`
   (`render` gid is **992** on this host, not 993 — 992 is the one that matters for `/dev/kfd`;
   993 is harmless).
7. bf16 silently "works" — the speed/accuracy penalty only shows up if you measure it (§4.2).
8. There is no `/opt/rocm/.info/version` in this image; use `hipcc --version`.

## 8. Open items / suggested next steps
- Triton vs rocBLAS at 4096^3 and a tuned Triton GEMM/FA config sweep (deferred only because the
  GPUs were busy; `bench_triton.py --M 4096 --N 4096 --K 4096` reproduces it in ~1 min).
- Whether `triton`'s `tl.dot` uses MFMA on gfx906 or falls back to FMA (would explain the 1.29x gap;
  `TRITON_PRINT_AUTOTUNING=1` / `AMDGCN_ENABLE_DUMP=1` dumps would tell).
- RCCL 8-rank all-reduce at 22 GB/s is below the 27-28 GB/s single-link rate — worth trying
  `NCCL_PROTO=LL/Simple` and `NCCL_MIN_NCHANNELS` tuning for the TP8 all-reduce in decode.
- The prebuilt `mixa3607/vllm-gfx906` images were being pulled for a ground-truth package list
  (`docker.io/mixa3607/vllm-gfx906:0.20.1-rocm-7.2.1-aiinfos`); the pull had not completed at the
  time of writing (proxy throughput ~2-3 MB/s), so that comparison is still open. The equivalent
  information is already captured: torch 2.14.1+gfx906, triton 3.9.0 stock, fp16, rocBLAS-only.

---

## 9. Addendum (same day, after the first report)

### 9.1 Read-only streaming bandwidth — the real Q8-GEMV decode ceiling
`infra/bench/bench_read.py` (GPU0, `drun.sh --gpus 0`):

| op | size | ms | read GB/s |
|---|---|---|---|
| `sum` fp16 | 128 MiB | 0.2111 | 636 |
| `max` fp16 | 128 MiB | 0.1995 | 673 |
| `sum` fp32 | 128 MiB | 0.1868 | 718 |
| `max` fp32 | 128 MiB | 0.1871 | 717 |
| **`sum` fp16** | **1 GiB** | 1.396 | **769** |
| `sum(abs(x))` fp16 | 128 MiB | 0.5304 | 253 (materializes a temp — don't fuse this way) |
| `copy_` fp16 (2 B/elem) | 1 GiB | 2.898 | 741 |

**Take-away: a bandwidth-bound decode kernel tops out at ~770 GB/s of weights read.** For Q8_0
(8.5 bits/weight ≈ 1.06 B/param) that is a hard ceiling of ~725 G param-reads/s → e.g. a
6B-active-param token would need ≥8.3 ms/token if it were purely weight-bound (≈120 tok/s), and
the measurement says reads run *below* the 803 GB/s copy rate, so budget ~770 GB/s, not 1 TB/s.
`torch.sum` is a two-pass reduction, so ~770 GB/s is the practical (not theoretical) number.

### 9.2 Small-message all-reduce (TP decode shape)
`RCCL_SIZES=5120,12288,32768,65536 python infra/bench/bench_rccl.py --world-size 2`:

| size | ms | us/call | busbw GB/s |
|---|---|---|---|
| 5 KB (hidden 2560 fp16) | 0.04285 | **42.9** | 0.119 |
| 12 KB | 0.05498 | 55.0 | 0.224 |
| 32 KB | 0.05882 | 58.8 | 0.557 |
| 64 KB | 0.05103 | 51.0 | 1.284 |

At 2 ranks the collective is pure latency: **~43-59 us per all-reduce**, which is 2-3x the whole
per-token GEMV budget at decode — so for TP, latency of the collective (not bandwidth) is the
constraint at 5 KB, and a push-based custom all-reduce (as the ttdxq fork enables for gfx906) is
the right call. 4-rank/8-rank 5 KB numbers are pending (board was fully leased by other agents).

### 9.3 Two bugs found and fixed in the shared infra
1. **`drun.sh` double-filtered GPUs** (reported by bench): it set both `ROCR_VISIBLE_DEVICES` and
   `HIP_VISIBLE_DEVICES` to the *absolute* id list; ROCR filters first and HIP then indexes into the
   filtered set, so `--gpus 1` produced **0** visible devices. Fixed: only
   `HIP_VISIBLE_DEVICES=<absolute list>` is set now. Verified: `--gpus 1` → 1,
   `--gpus 2` → 1, `--gpus 0` → 1, `--gpus 0,1,3,4` → 4, `--gpus all` → 8.
2. **`gpu_alloc.sh` false "DEAD" leases**: leases were being marked dead because the recorded
   `owner_pid` belonged to a short-lived wrapper (or pid 1), so two agents could be handed the same
   GPU. Fixed: **PID liveness is off by default** (`GPU_LEASE_PID_CHECK=1` to enable); expiry (TTL)
   is the authoritative signal, with a 60 s grace period when pid checking is on.

### 9.4 Reference stack of the public gfx906 vLLM image (ground truth)
`docker.io/mixa3607/vllm-gfx906:0.20.1-rocm-7.2.1-aiinfos` (dump:
`notes/gfx906_vllm_image_freeze.txt`):
python 3.12.3 · **torch 2.11.0a0+git70d99e9 (HIP 7.2.53211)** · **triton 3.6.0** ·
vllm 0.1.dev1+geb450bdfb.rocm721 · **flash-attn 2.8.3 (`py3-none-any` → Triton kernels)** ·
transformers 5.7.0 · numpy 2.1.3 · ROCm 7.2.1 at `/opt/rocm` (not `core-7.2.1`).
Our 7.14 stack is newer than this on every axis; the one component worth copying is
**`flash_attn==2.8.3`**, because it is Triton-based and therefore can run on gfx906 where aotriton
has no code objects.

### 9.5 Track B (ROCm 10.2 exact stack) — stopped, see `notes/01_runtime_rocm102.md`
Short version: ROCm 10.2 for gfx906 **does not exist** (repo has 7.14/10.0/10.1; radeon apt 404;
docker hub stops at 10.1), and the published cp311 torch wheel **requires glibc 2.43** while every
gfx906 image is noble (glibc 2.39) → `ImportError: libm.so.6: version GLIBC_2.43 not found`. A
`ubuntu:26.04` rebuild (glibc 2.43 exactly) then could not resolve the gfx906 apt repo at all.
Track A is unaffected and green.
