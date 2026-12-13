# 01b — Track B: ROCm 10.2 / python 3.11 / torch 2.15 "exact stack" (BLOCKED, documented)

Date: 2026-12-13. Status: **stopped at the 45-minute cap. Track B is not constructible from the
artifacts that exist today.** Track A (ttdxq source build on our ROCm 7.14 + torch 2.14.1 stack)
is green and is the path — see `notes/10_build_gfx906.md` (vllm-build).

Deliverables produced anyway: `infra/Dockerfile.rocm102` (two-stage history, both attempts
documented), `infra/drun102.sh`, images `gfx906-rocm102:v1` (noble, unusable) and
`gfx906-rocm102:v2` (26.04, build blocked at the ROCm layer). Logs: `logs/build_rocm102.log`,
`logs/build_rocm102_v2.log`.

## What Track B asked for

`ttdxq/gfx906-vllm` @ `gfx906/main` (`README.md` + `tools/install-gfx906.sh`):
ROCm **10.2** in `/opt/rocm/core-10.2` (`.info/version` must be `10.2*`, `bin/hipcc` and
`lib/libamdhip64.so` must exist), the **gfx906 Tensile** library present
(`$ROCm/lib/rocblas/library/TensileLibrary*gfx906*.dat`), Python **3.11** (`uv venv --python 3.11`),
and these released wheels:

| Wheel | Size | Released at |
|---|---|---|
| `torch-2.15.0+rocm10.2.0.gfx906-cp311-cp311-linux_x86_64.whl` | 191,692,250 B | tag `rocm10.2-beta1-wheel` |
| `torchvision-0.29.2+rocm10.2.0.gfx906-py3-none-linux_x86_64.whl` | 1,137,521 B | same |
| `torchaudio-2.11.1+rocm10.2.0.gfx906-py3-none-linux_x86_64.whl` | 409,651 B | same |
| `triton-3.9.0+git0a6e13e6.rocm10.2.0-cp311-cp311-linux_x86_64.whl` | 466,633,118 B | same |
| `rccl-gfx906-2.32.3-rocm10.2.tar.gz` | 18,390,422 B | same |
| `vllm-0.26.1rc1.dev6705+g32b28fcf0f.rocm102.gfx906-cp311-cp311-linux_x86_64.whl` | 83,759,309 B | tag `rocm10.2-12/11` |

All six downloaded successfully (checksums/sizes verified against the release API) into `/tmp/w102`.
There is no wheel for x86_64 + Python 3.11 published anywhere else, and no gfx906 triton fork on
`s3.arkprojects.space` or in GitHub releases (see §"searched" below).

## Blocker 1 — ROCm 10.2 does not exist for gfx906

| Source | Result |
|---|---|
| `https://s3.arkprojects.space/apt-gfx906/ubuntu` (dists/noble, 960 packages, `Packages` index downloaded and grepped) | `amdrocm` versions **7.14.0, 10.0.0, 10.1.0** — **zero** `10.2` packages (`grep -c '^Version: 10.2'` → 0) |
| `https://repo.radeon.com/rocm/apt/10.2/` (also `/10.1/`, `/10.0/`) | **HTTP 404** |
| Docker Hub `mixa3607/rocm-gfx906` tags | 37 tags, newest `10.1-complete`, `10.0-complete`, `7.14-complete` — **no 10.2** |

So the newest gfx906-built ROCm obtainable is **10.1**. Its HIP library is
`libamdhip64.so.7.16.26385-0000000` and `/opt/rocm/core-10.1/.info/version` is `10.1.0`, which means
`tools/install-gfx906.sh` **refuses it by design**:

```
die "ROCm 10.2 is required. Found $rocm_version under $rocm_dir."
```

Workaround is possible by installing the wheels manually (which is what I did) — that is not the
blocker. The blocker is #2.

## Blocker 2 — the published torch wheel requires glibc 2.43 (HARD)

```
objdump -T .../torch/lib/libtorch_cpu.so   | grep -oE 'GLIBC_[0-9.]+' | sort -uV | tail -1  ->  GLIBC_2.43
objdump -T .../torch/lib/libtorch_hip.so   | ...                                          ->  GLIBC_2.43
objdump -T .../torch/lib/libtorch_python.so| ...                                          ->  GLIBC_2.38
ldd --version (ubuntu:24.04 noble / gfx906-py:v2 / mixa3607 base)                          ->  GLIBC 2.39
```

and at import time, on the noble-based `gfx906-rocm102:v1`:

```
ImportError: /lib/x86_64-linux-gnu/libm.so.6: version `GLIBC_2.43' not found
  (required by /opt/venv311/lib/python3.11/site-packages/torch/lib/libtorch_cpu.so)
```

The wheels are tagged **`linux_x86_64`** (no manylinux floor), consistent with being built on a
newer distro. Every gfx906 image available to us is noble-based, so **the whole Track-B stack cannot
run on them** — this is not a packaging detail, it is a userspace version wall.

### The only viable route, and where it stopped

`ubuntu:26.04` ships **glibc 2.43** exactly (verified: `ldd --version` → `2.43-2ubuntu2.7`), so
`infra/Dockerfile.rocm102` was rewritten with `ARG BASE=ubuntu:26.04`. That build gets through
base + toolchain + python 3.11.18, and then fails at the ROCm layer:

```
E: Unable to locate package amdrocm-base10.1        (and -sysdeps/-runtime/-blas/-rand/
E: Unable to locate package amdrocm-sysdeps10.1      -solver/-sparse/-dnn/-llvm/-hipfile...)
```

i.e. on 26.04 the gfx906 apt repo's `dists/noble` index is not picked up by apt (the same repo
resolves fine in a noble container), so ROCm 10.1 cannot be installed there either. Finishing this
would need the repo re-hosted for a 26.04 suite, or a hand-rolled `dpkg -i` of ~22 debs with
`--force-depends` and then hoping the noble-built HIP runtime works against glibc 2.43 — plausible
but a further 1-2 h with no guarantee, on a *fallback* track, while Track A is already green.

Other evidence collected while attempting this:
- `libhipfile.so.0` (the thing that forced `gfx906-py:v2` on the 7.14 stack) is irrelevant here —
  the 10.2 stack bundles/ships its own ROCm 10.1 libs, and `amdrocm-hipfile10.1` is available.
- The uv-managed python 3.11 lives under `/root/.local/share/uv/...` with `0700`, so a non-root
  container user gets `Permission denied` on `/opt/venv311/bin/python`; the Dockerfile now
  `chmod -R a+rX` the uv tree. `drun102.sh` no longer mounts over the in-image venv (that mistake
  made `/opt/venv311` vanish in the first verification).
- The repo GPG key was extracted from `gfx906-py:v2` (`/etc/apt/keyrings/apt-gfx906.asc`) and is
  copied into the build context as `apt-gfx906.asc`.

## Searched for a prebuilt gfx906 triton (for the 7.14 stack, and for Track B)

| Location | Result |
|---|---|
| `s3.arkprojects.space/py-gfx906/rocm7.14/` | 5 path guesses → 404; bucket listing → AccessDenied |
| `nlzy/triton-gfx906` | branches `gfx906/main`, `gfx906/v3.3.x`, `gfx906/v3.4.x`, `gfx906/v3.5.x`; **0 releases** (source only) |
| `ai-infos/triton-gfx906` | branches `gfx906/main`, `gfx906/v3.5.x`, `gfx906/v3.6.x`; **0 releases** |
| stock `triton==3.9.0` from `download.pytorch.org/whl/rocm7.14` | **works** on gfx906 (`arch='gfx906'`, `tl.dot` correct) → no fork needed for Track A |

## Recommendation

1. **Do not pursue Track B further.** It needs a ROCm 10.2 that does not exist plus a
   userspace (glibc ≥ 2.43) that no gfx906 image provides, and ttdxq's own installer rejects the
   only ROCm we could give it (10.1).
2. Track A (build `ttdxq/gfx906-vllm` source against ROCm 7.14 + torch 2.14.1 + triton 3.9.0) is
   green per vllm-build. Keep it.
3. Worth stealing from the reference stack regardless of track: **`flash_attn==2.8.3`** is published
   as a `py3-none-any` wheel in the public gfx906 vLLM image — i.e. its kernels are Triton, not
   aotriton, so it can work on gfx906 where aotriton has no code objects.
4. If a future torch/gfx906 wheel again demands a newer glibc, the check to run *before* building
   anything is:
   `objdump -T <wheel>/torch/lib/libtorch_cpu.so | grep -oE 'GLIBC_[0-9.]+' | sort -uV | tail -1`
   versus `ldd --version` of the base image.
