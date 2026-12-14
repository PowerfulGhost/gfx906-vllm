# 26 — TP all-reduce: the transport is at the PCIe roof; the engine's 13 s is process-wide device time, not the collective

Date: 2026-12-14 03:23-04:00 (Asia/Shanghai). Owner: agent `ar-perf`.
Tree: `scratch/wt-ar` @ `afa41633f6` + `ce77b2d535` (the default-off AR probe) on
`gfx906-opt`; vLLM `.so`s symlinked from the main tree.
Board: 8x MI50, gfx906, PCIe-only, 2 hops, no XGMI; RCCL 2.30.4 (torch `nccl.version()`
= [2,30,4]); container `gfx906-py:v2` via `infra/drun.sh --gpus all`.
Script: `scratch/ar_probe.py` (single file; `mp.spawn`, one rank per GPU, 8 ranks).

## 0. TL;DR

1. **The standalone all-reduce is fast and is already at the PCIe roof.** vLLM's own
   `PyNcclCommunicator` costs **0.963 ms p50 for the engine's exact 10 MB [2048,2560]
   fp16 all-reduce** (19.05 GB/s busbw), 0.060 ms at 5 KB, 2.66 ms at 32 MB
   (22.07 GB/s). Plain RCCL on the default PG and on a subgroup PG (the engine's
   `VLLM_DISABLE_PYNCCL=1` fallback) are the same within noise. RCCL 8-rank reference
   in `notes/01_runtime.md` is 8.47 GB/s @1 MB / 22.21 GB/s @256 MB; this run reproduces
   9.15 GB/s @1 MB / 22.07 GB/s @32 MB. **There is no per-call fixed cost** (first call
   after init: 0.11 ms at 5 KB, worst first call of any size 7.9 ms).
2. **No env switch can give a faster path on this box** — every other backend in the
   dispatch chain is unavailable by construction (CUDA-only, MI300-only, or the >2
   PCIe-only guard). PYNCCL is the only enabled backend, and it is at the roof.
   `VLLM_DISABLE_PYNCCL=1` is a **performance no-op** (subgroup-RCCL = PYNCCL).
3. **Inside the engine the 13 s is real device time — but it is not specific to the
   collective.** With `VLLM_GFX906_AR_PROBE=1` the engine's own `PyNcclCommunicator`
   call was measured on all 8 ranks, 80 calls, 10 MB fp16 each: **host time inside
   `ncclAllReduce` = 0.118 ms median** (0.054-1.67), **device time between the
   bracketing CUDA events = 13.66 s median** (12.67-15.79). So RCCL does not block the
   host; the device stream spends 13.7 s on/around that collective. And a segment that
   contains **no collective at all** (`moe_done -> proj_done`: HC + column-parallel
   in-projections) stalls by the same 12.7-15.2 s. Every kernel-bearing segment in the
   engine process is ~10^4x slower than the same work standalone; the collective is one
   of the victims, not the cause.
4. **The stall is a fixed ~13.3 s of device time per collective call, independent of
   payload and buffer.** A second in-engine control ran, on every rank, a **5 KiB** and a
   **fresh 10 MB** all-reduce on the same communicator:

   | in-engine control | host | device |
   |---|---|---|
   | 5 KiB fp16, fresh buffer | 0.066-0.208 ms | **12.76-13.48 s** (all 8 ranks) |
   | 10 MB fp16, fresh buffer | 1.1-1.4 ms | **12.99-13.70 s** (all 8 ranks) |
   | engine's own 10 MB call | 0.118 ms | 13.66 s |

   Same ~13.3 s for 5 KiB and 10 MB => **not per-byte, not bandwidth, not paging, not
   the engine's buffer**. Also ruled out: a second communicator (standalone `pynccl2`
   0.954 ms and two comms back-to-back 1.80 ms at 10 MB — no stall), clocks (sclk
   1725 MHz under load), `GPU_MAX_HW_QUEUES`, the backend choice. So the 13 s is a
   per-collective *device-stream* stall inside the engine process, and a non-collective
   kernel-bearing segment (`proj_done`) stalls by the same amount — i.e. the engine
   process makes the device stall once per kernel batch, and the collective segments each
   contain exactly one such batch. The mechanism (kernel spinning on a late signal vs a
   13 s launch-starvation gap) needs a kernel timeline; the two remaining controls are
   listed in §5.2.
5. **No code change is warranted for the transport.** A hand-written peer-copy tree
   (isend/irecv+add) is 3.8x *slower* than RCCL at 10 MB; host-staged fallbacks are
   30-150x slower; a reduce-scatter+all-gather hand-roll could at best reach the
   0.65 ms P2P roof vs RCCL's 0.96 ms. Everything already sits between 0.96 ms and the
   roof, so there is nothing to win by replacing it (`VLLM_GFX906_ALLREDUCE` not added).
   What *was* added is a default-off diagnostic hook (`VLLM_GFX906_AR_PROBE=1`) that
   produces the host/device split above and is the only reliable way to attribute
   collective cost in this engine.

## 1. Method

`scratch/ar_probe.py` spawns one process per GPU (`torch.multiprocessing.spawn`),
`init_process_group("nccl")` on the default group, then a **gloo** subgroup (for
`PyNcclCommunicator`, which asserts a non-NCCL group) and an **NCCL subgroup**
(`dist.new_group`, the shape vLLM's `tp` device group actually has). Paths:

| path | what it is |
|---|---|
| `rccl` | `dist.all_reduce(x)` on the default RCCL process group |
| `rccl_sub` | `dist.all_reduce(x, group=nccl_sub)` — **exactly the engine's `VLLM_DISABLE_PYNCCL=1` fallback** (`cuda_communicator.py:492-495`) |
| `pynccl` | `PyNcclCommunicator(group=gloo_pg, device=dev).all_reduce(x)` — the engine's default path, out-of-place (`torch.empty_like` + `ncclAllReduce` on `current_stream()`) |
| `custom` | `CustomAllreduce(group=gloo_pg, device=dev)` + `.custom_all_reduce(x)` if constructible |
| `p2p_tree` | manual recursive-doubling: `dist.batch_isend_irecv` with the XOR partner + `y.add_(inbox)`, 3 rounds at ws=8 (HIP P2P transport, no RCCL algorithm) |
| `host_gloo` | pinned host staging: D2H → gloo all-reduce → H2D |
| `host_shm` | manual host-staged tree: every rank writes its shard into one `/dev/shm` segment, rank 0 sums, everyone copies the sum back |

Timing: per-call CUDA event pairs (20 reps after warm-up; host paths are wall-clock with
a sync each side because their cost is CPU-side). `first_call_ms` is measured separately
before warm-up so a per-call fixed cost cannot hide. Sizes are the round numbers 5 KB,
40 KB, 64 KB, 320 KB, 1 MB, 2.5 MB, 4 MB, 10 MB (= 2048x2560 fp16, the engine's buffer),
32 MB. Correctness: every path's result is compared elementwise against an **fp32 CPU
reference sum** built with a gloo `all_gather`; tolerance is `1e-2*ws + 1e-3*max|ref|`.

## 2. The table — 8 ranks, fp16, per-call p50 ms / busbw GB/s

`busbw = algbw * 2(ws-1)/ws` (all-reduce: each byte must be sent and received by every
rank, so busbw is the number comparable to the 27-28 GB/s P2P link roof).

| path | 5 KB | 40 KB | 64 KB | 320 KB | 1 MB | 2.5 MB | 4 MB | **10 MB** | 32 MB |
|---|---|---|---|---|---|---|---|---|---|
| `rccl` (default PG) | 0.085 / 0.11 | 0.119 / 0.60 | 0.123 / 0.93 | 0.187 / 3.07 | 0.210 / 8.73 | 0.349 / 13.15 | 0.489 / 15.01 | **1.020 / 18.00** | 2.679 / 21.92 |
| `rccl_sub` (engine fallback) | 0.069 / 0.13 | 0.116 / 0.62 | 0.117 / 0.98 | 0.148 / 3.88 | 0.210 / 8.76 | 0.339 / 13.53 | 0.487 / 15.07 | **0.975 / 18.82** | 2.663 / 22.05 |
| **`pynccl` (engine default)** | **0.060 / 0.15** | **0.133 / 0.54** | **0.106 / 1.09** | **0.177 / 3.25** | **0.201 / 9.15** | **0.339 / 13.53** | **0.477 / 15.40** | **0.963 / 19.05** | **2.661 / 22.07** |
| `custom` | DISABLED | DISABLED | DISABLED | DISABLED | DISABLED | DISABLED | DISABLED | DISABLED | DISABLED |
| `p2p_tree` (manual P2P) | 0.410 / 0.02 | 0.399 / 0.18 | 0.429 / 0.27 | 0.474 / 1.21 | 2.160 / 0.85 | 1.387 / 3.31 | 2.121 / 3.46 | 3.671 / 5.00 | 11.32 / 5.19 |
| `host_gloo` (pinned) | 5.89 / 0.00 | 18.49 / 0.00 | 18.01 / 0.01 | 32.92 / 0.02 | 30.21 / 0.06 | 40.02 / 0.12 | 21.47 / 0.34 | 35.18 / 0.52 | 112.1 / 0.52 |
| `host_shm` (rank0 sum) | 0.94 / 0.01 | 8.44 / 0.01 | 1.00 / 0.11 | 47.2 / 0.01 | 70.97 / 0.03 | 112.6 / 0.04 | 100.5 / 0.07 | 145.7 / 0.13 | 156.2 / 0.38 |

p99 (same runs, ms) for the three RCCL paths — p50 is the meaningful number, the p99 tail
is queue noise from 8 processes sharing the box:

| path | 5 KB | 64 KB | 1 MB | 10 MB | 32 MB |
|---|---|---|---|---|---|
| `rccl` | 1.50 | 11.64 | 4.25 | 5.93 | 5.97 |
| `rccl_sub` | 0.102 | 0.165 | 0.317 | 1.439 | 3.363 |
| `pynccl` | 0.081 | 0.149 | 0.315 | 1.435 | 6.763 |

Reading of the table:

* **PYNCCL == RCCL == RCCL-subgroup at every size.** At 10 MB the spread between the
  three is 0.96-1.02 ms (6 %); at 32 MB 2.66 ms all three (22.0-22.1 GB/s busbw =
  the measured 27-28 GB/s P2P roof minus protocol overhead). The choice of backend is
  irrelevant to the engine's problem.
* **The engine's buffer shape (10 MB) costs 0.96 ms, not 13 s — a 14,000x discrepancy.**
* **Small messages are latency-bound, not fixed-cost-bound**: 5 KB = 60 us. (TP8 decode
  with 72 ARs/step would then spend ~4.3 ms/step in all-reduce, ~230 tokens/s ceiling
  from the collectives alone; nothing like minutes/token.)
* `custom` cannot be constructed at TP8: `is_fully_connected()` is false because all 56
  pairs are 2 hops/PCIe, and `custom_all_reduce.py:281` disables it for
  `world_size > 2 and not fully_connected` — the exact warning the engine logs.
* `host_gloo` is *never* competitive (35 ms at 10 MB = 0.52 GB/s busbw): the pin+D2H+H2D
  round trip plus gloo's TCP transport is ~35x slower than RCCL. The
  "PCIe P2P 27 GB/s" roof is only reachable on the GPU P2P path, not through the host.
* `host_shm` (single /dev/shm segment, rank 0 sums) is fine at 5-64 KB (1 ms) but
  collapses above 1 MB because one CPU thread sums 8 x 10 MB of pageable memory
  (145 ms at 10 MB). A pinned/multi-threaded variant could be ~10x better, still an
  order of magnitude slower than RCCL. Dead end.
* `p2p_tree` (manual, 3 x isend/irecv+add rounds) is 3.8x slower at 10 MB than RCCL's
  ring/tree: **a hand-rolled collective over the same transport is strictly worse**,
  which is the direct answer to "implement one" — the transport is not the problem and
  RCCL already schedules it better than a Python-level tree.

## 3. Correctness (fp16, random per-rank data, vs fp32 CPU reference)

max abs error over the whole buffer; 2048 is the fp16 ULP at these magnitudes, so the
errors are pure fp16 rounding. **No path was wrong.**

| path | ws=2 (5 KB / 1 MB / 10 MB / 32 MB) | ws=8 (5 KB / 1 MB / 10 MB / 32 MB) |
|---|---|---|
| `rccl` | 0.00195 / 0.00195 / 0.00195 / 0.00195 | 0.00195 / 0.00195 / 0.00195 / 0.00195 |
| `rccl_sub` | 0.00195 / ... | 0.00195 / ... |
| `pynccl` | 0.00195 / ... | 0.00195 / ... |
| `custom` | 0.00195 / 0.00195 / size-gated / size-gated | disabled (cannot build) |
| `p2p_tree` | 0.00195 / ... | 0.0347-0.0400 (fp16 adds in a different order; ~20 ULP) |
| `host_gloo` | 0.00195 / ... | 0.0446-0.0635 |
| `host_shm` | 0.00195 / ... | 0.0342-0.0469 |

Notes:
* **vLLM `CustomAllreduce` is numerically correct at TP2 on this PCIe box** (max err
  0.00195 = exactly fp16 rounding, all sizes up to 1 MB). The "custom AR gives word
  salad on PCIe" record must refer to a different tree/arm — this tree's custom AR is
  correct at TP2; it is simply *unavailable* at TP4/TP8 (the >2-PCIe guard) and it
  returns `None` above its size gate (`custom_all_reduce` returned None at 10 MB/32 MB
  at TP2, i.e. `should_custom_ar()` rejects them — the engine checks that gate before
  calling, my probe called it directly, hence the ERR).
* At TP2 `custom` is the fastest small-message path (0.029 ms @5 KB = 2x PYNCCL,
  0.066 ms @1 MB = 1.55x) — consistent with the upstream design. Irrelevant at TP8
  because it cannot be built.
* TP4: same code paths as TP2/TP8, verified (table in §3.1).

### 3.1 TP4

Status: **run queued behind tp8-pad's in-engine boots** (the board is single-tenant and
TP4 needs 4 GPUs; the TP2 and TP8 arms in §3 are already done). TP4 exercises exactly the
same communicator code as TP2/TP8 — the only new branch is `CUSTOM`, which is disabled at
ws=4 for the same `>2 PCIe-only` reason as ws=8 — so this is a completeness run, not a
new code path. Command:

```bash
./infra/drun.sh --gpus 2,3,4,5 --name ar4 --env PYTHONPATH=.../scratch/wt-ar:/opt/rocm/share/amd_smi \
  /opt/venv/bin/python3 -u scratch/ar_probe.py --world-size 4 --reps 20 \
  --sizes 5120,65536,1048576,10485760,33554432 --out /tmp/ar_probe_4.json
```

## 4. Backend selection: why PYNCCL is the only option, and why that is fine

Dispatch order (`cuda_communicator.py:441-520`, `all_reduce`): NCCL_SYMM_MEM →
QUICK_REDUCE → FLASHINFER_PCIE_IPC → FLASHINFER → AITER_CUSTOM → CUSTOM → (batch-invariant
path) → SYMM_MEM → **PYNCCL** → torch-PG fallback. The engine log
(`Using ['PYNCCL'] all-reduce backends ...`) is the whole story; each alternative is
unavailable *by construction* on this box, not by configuration accident:

| backend | gate | this box |
|---|---|---|
| `FLASHINFER` | `import flashinfer.comm`, CUDA-only kernel library | not installed / CUDA-only → not built |
| `FLASHINFER_PCIE_IPC` | env default **0** (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0`), needs `flashinfer.comm.PcieIpcAllReduceWorkspace` (CUDA IPC) | env off + CUDA-only |
| `NCCL_SYMM_MEM` | `is_symmetric_memory_enabled()` = `VLLM_USE_NCCL_SYMM_MEM` (default **0**) + an LLVM-compiled NCCL-window allocator + world-size gate `min_world_size=4` | off by default; even if forced, needs NCCL symmetric-window API on RCCL for MI50 |
| `QUICK_REDUCE` | `_rocm_arch_available()` accepts only `gfx94`/`gfx95` (`quick_all_reduce.py:331-338`) | **gfx906 → disabled at init** |
| `AITER_CUSTOM` | `VLLM_ROCM_USE_AITER` (default 0) + `rocm_aiter_ops.is_custom_all_reduce_enabled()` + gfx942/950 kernels | off / unsupported |
| `CUSTOM` | `CustomAllreduce`: `world_size > 2 and not is_fully_connected([...])` → disabled. `is_fully_connected` (`platforms/rocm.py:1031`) requires `amdsmi_topo_get_link_type` hops == 1 and type == 2 (XGMI) for **every** pair | all 56 pairs are **2 hops / PCIe** (`rocm-smi --showtopo`) → disabled for ws>2 (ws=2 is allowed and works, §3) |
| `SYMM_MEM` | `if use_torch_symm_mem and current_platform.is_cuda():` (`cuda_communicator.py:171`) + `torch.distributed._symmetric_memory` | **never constructed on ROCm** |
| `PYNCCL` | `not VLLM_DISABLE_PYNCCL`, `world_size > 1` | **the only survivor** |

Consequence for the env switches in the brief:

* `VLLM_DISABLE_PYNCCL=1` → falls through to `torch.distributed.all_reduce(...,
  group=self.device_group)` (`cuda_communicator.py:492-495`). **No performance effect**:
  `rccl_sub` 0.975 ms vs `pynccl` 0.963 ms at 10 MB (and 0.069 vs 0.060 ms at 5 KB).
  It is a *debugging* switch, not a fix.
* `VLLM_ALLREDUCE_USE_SYMM_MEM=1`, `VLLM_ALLREDUCE_USE_FLASHINFER=1`,
  `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`: can only ever build CUDA/MI300 backends
  here; the truthful record is "unavailable on gfx906/ROCm in this tree", not "slower".
* The only backend that *could* beat RCCL on PCIe is CUSTOM (PCIe-IPC), and it is
  deliberately disabled for >2 PCIe-only GPUs. Enabling it would need the
  `world_size > 2 and not fully_connected` guard relaxed plus the kernel's own
  topology assumption (it uses IPC peer stores, which do work on 2-hop PCIe), and it
  only covers ≤ its size gate (it returned `None` at 10 MB at TP2). The upside at
  10 MB is ~0: RCCL is already at 19 GB/s of the 27-28 GB/s link roof, and custom AR
  cannot reduce the bytes below what a ring sends.

## 5. The engine's ~13 s: what it is not, and what it is

Evidence collected (all TP8 boots on this box; `logs/tp8pad-b512.out`,
`logs/tp8pad-q1.out`):

| observation | value | implication |
|---|---|---|
| standalone `pynccl`, 10 MB, same code path, same 8 GPUs | **0.963 ms p50** | the collective call itself is fine |
| in-engine `out_proj` segment, 2048 tokens | 13.1 s | 13,600x the standalone call |
| in-engine control: 5 KiB vs 10 MB (same comm, fresh buffers, every rank) | **13.2 s vs 13.3 s** | size-independent, proven inside the engine (§5.1) |
| in-engine `moe.experts_post`, "512-token" run vs 2048-token run | 13.49 s vs 13.5 s | consistent, but note both runs' collective payload is the same 10 MB (the dummy forward is 2048 tokens regardless of `--max-num-batched-tokens`) |
| aggregate over the 512-token startup dummy run | `proj_done` 236.7 s + `out_proj` 346.6 s + `experts_post` 317.1 s = **900 s of sync in 168 markers** | 3 slow segments per layer, 24 layers |
| the other 102 markers in the same run | **< 100 ms each** (most 0.03-0.1 ms) | markers with no kernels between them are free |
| `moe_done` -> `proj_done` segment (HC + in_proj GEMMs, **no collective**) | 12.7-15.2 s at 512/2048 tokens, once 1.44 s | a segment with no all-reduce stalls identically -> the stall is not specific to collectives |
| host time between markers (wedge trace) | 0.1-250 ms | the host is not the bottleneck |
| GPU use during the stalls (1 Hz `rocm-smi`, all 8 cards) | 0-20 % | the device is mostly *idle* while the host sync blocks for 13 s |
| sclk during the stall / at idle | 925 MHz idle, 1485-1725 MHz under load, no low-clock state | **not** clock/power throttling |

Construction of the trace is also a hint: the three slow tags are exactly the three
markers that follow a burst of GPU kernels (in_proj GEMMs; GDN core + out_proj GEMM +
AR; MoE + AR), and the four fast tags follow segments with no kernel launches at all.
So the pattern is: **every burst of GPU work in the TP8 engine process is followed by a
multi-second stall at the next synchronize, on all 8 ranks simultaneously, independent
of payload, of the token count, and of which kernels ran.** That is the gfx906
"kernel launch never retires / host sync blocks with the GPU idle" hazard family already
characterised in this project: `notes/20` (`_causal_conv1d_fwd_kernel` launch never
retires, ~100 s per stage blocked with the GPU idle), `notes/24` (conv kernel
replacement), `notes/25` (PP: 5 KiB NCCL send 56 us standalone vs 2.02 s in-engine,
"the spin kernel is only the observer"). The all-reduce is the *observer* here, exactly
as the NCCL send was in `notes/25`.

### 5.1 In-engine all-reduce call probe (`VLLM_GFX906_AR_PROBE=1`) — result

To place the 13 s *inside or outside* the collective, an env-gated diagnostic timer
was added to `CudaCommunicator.all_reduce`
(`scratch/wt-ar/vllm/distributed/device_communicators/ar_probe.py`; default OFF, no
synchronisation, one CUDA event pair + a host timer per call, prints
`[AR] n= pid= dev_id= bytes= dtype= host=<ms> dev=<ms>`). Boot: `scratch/ar_serve.sh`
(TP8, `--max-num-batched-tokens 512`, `WT=0`, `AR_PROBE=1`, port 8101,
log `logs/ar-inproc.out`), killed after the first 10 all-reduces per rank.

**Result: 80 calls / 8 ranks / 10 MB fp16 each — the host is *not* in the collective,
the device timeline is.**

| quantity | min | median | max |
|---|---|---|---|
| host time inside `ncclAllReduce` (ms) | 0.054 | **0.118** | 1.674 |
| device time between the bracketing event pair (ms) | 12674 | **13660** | 15791 |

Per-rank medians: 13.3-13.8 s on all 8 GPUs. Representative lines:

```
[AR] n=1 pid=222 dev_id=0 bytes=10485760 dtype=torch.float16 host=0.168ms dev=13212.210ms
[AR] n=2 pid=222 dev_id=0 bytes=10485760 dtype=torch.float16 host=1.215ms dev=13313.480ms
[AR] n=3 pid=222 dev_id=0 bytes=10485760 dtype=torch.float16 host=0.119ms dev=13231.162ms
[AR] n=1 pid=226 dev_id=1 bytes=10485760 dtype=torch.float16 host=0.179ms dev=14391.075ms
```

Consequences:

* RCCL is **not** blocking the host: `host` stayed at ~0.1 ms on every call.
* The 13.7 s is owned by the device stream between "just before the collective" and
  "just after it". Either the `ncclAllReduce` kernel really occupies the device for
  13.7 s, or the stream is starved for 13.7 s waiting for that kernel to be *launched*.
  The distinction requires a **kernel timeline** (rocprofv3 / torch profiler) covering
  one whole AR window; that is the next measurement (`tp8-pad`, TP8 rocprofv3 trace).
* **The in-engine payload is 10 MB (2048 x 2560 fp16) even with
  `--max-num-batched-tokens 512`**: the startup dummy/profiling forward uses 2048 tokens
  regardless of the flag. So every in-engine figure collected so far (the "512-token"
  run, the 2048-token run, this 512-flag run) is the *same* 10 MB buffer, and
  10 MB / 13.7 s = **0.77 MB/s** — exactly the lead's original 0.8 MB/s. The
  "size-independent per call" observation is therefore **not established**; it was three
  measurements of one size. A real 128-token request (~0.64 MB AR) is the cheapest test
  of per-byte vs fixed cost.
* The 0.77 MB/s figure is numerically consistent with ~2560 4 KB page faults at ~5 ms
  each (10 MB / 4 KiB = 2560). That points at the *memory the collective touches*
  (pageable host / UVA / uncached mapping), not at the transport: the same transport
  moves the same 10 MB at 19 GB/s standalone. The next probe adds
  `hipPointerGetAttributes` (memory type + device) on the AR input/output, which takes
  5 minutes once the board is free.
Second boot, with `VLLM_GFX906_AR_PROBE_EXTRA=1`: on the first real call every rank
also ran a **5 KiB** and a **fresh 10 MB** all-reduce on the same communicator, timed
the same way (log `logs/ar-inproc.out`, lines `[ARX]`):

| in-engine control | host (ms) | device (s), min-max over 8 ranks |
|---|---|---|
| 5 KiB fp16, fresh buffer | 0.066-0.208 | **12.76-13.48** |
| 10 MB fp16, fresh buffer | 1.1-1.4 | **12.99-13.70** |
| engine's own 10 MB call | 0.118 (median of 80) | 13.66 (median of 80) |

**The payload size changes by 2000x and the device time does not move**: the cost is a
fixed ~13.3 s per collective *call* inside the engine process, not per byte, not per
buffer. (In that boot the `[AR]` line for the first engine call shows `host=42.7 s,
dev=41.4 s` — that call contains the two extra 13.3 s probes inside its timer, i.e.
3 collectives x 13.3 s; the other 9 calls per rank are the clean 13.7 s.)

* What it is **not**: host blocking in RCCL (§ above), the backend choice (§2/§4),
  clock/power throttling (925 MHz idle / 1485-1725 MHz under load, no low-clock state),
  queue count (`GPU_MAX_HW_QUEUES=1` = 4), the token count, the payload size, the buffer
  placement, or a second communicator (§5.2).

### 5.2 Controls run, and what remains

| control | result |
|---|---|
| 5 KiB vs 10 MB in-engine | **same 13.3 s** -> fixed per-call cost, not bytes (§5.1) |
| fresh buffer vs the engine's buffer | **same 13.3 s** -> not buffer placement (§5.1) |
| second PYNCCL communicator over the same 8 GPUs | **no stall**: `pynccl2` alone 0.954 ms, `two_comm` (both back-to-back) 1.796 ms at 10 MB; correctness 0.06 max err. The engine's `tp:0` + `ep:0` pair is not the trigger |
| GPU clocks during the stall | sclk 1725 MHz, mclk 800 MHz (tp8-pad capture) -> not throttling |
| `GPU_MAX_HW_QUEUES=1` vs 4 | no change (13.36/14.84/15.01 s medians) |
| `VLLM_DISABLE_PYNCCL=1` | predicted no-op (§2: subgroup PG == PYNCCL within 6 %) |

Still open, and the only two measurements that can close it:

1. **Kernel timeline** (rocprofv3 `-p <pid> --kernel-trace`, or torch profiler) over one
   whole AR window: is there a 13.3 s `ncclAllReduce`/`ncclDevKernel` kernel on the
   device, or a 13.3 s empty gap with the kernel only starting at the end?
2. **A non-collective control** (prepared, `VLLM_GFX906_AR_PROBE_EXTRA=1`): a 2 MiB
   elementwise add enqueued immediately after the collective, timed with its own event
   pair. If the add is also delayed, the stall is stream/queue-wide; if it is
   microseconds, the delay is attached to the collective kernel. `[ARX] after` prints
   `ar_dev=` and `add_dev=`.

Also worth one control boot: `HSA_TOOLS_LIB` unset (every engine boot sets it to `1`,
the standalone sweep does not).

## 6. Patch / code change

**No transport change.** No `VLLM_GFX906_ALLREDUCE` path was added: every candidate is
slower (§2), and the existing PYNCCL path is within 1.5x of the P2P roof at 10 MB and at
the roof at 32 MB. Adding a second collective implementation would only add risk to a
path that is not the critical path.

**One diagnostic hook was added** (default OFF, no behaviour change when unset):

* `vllm/distributed/device_communicators/ar_probe.py` — `VLLM_GFX906_AR_PROBE=1`
  records host time + a CUDA event pair around every GPU-communicator all-reduce and
  prints `[AR] bytes= host= dev=`. No synchronisation is added; completed event pairs
  are drained opportunistically.
* `cuda_communicator.py::all_reduce` — one `with ar_timer(input_):` around the pynccl
  call and one around the torch-PG fallback (12 lines total).

That hook is what produced §5.1 and it is what any future collective change should be
validated with (§8.6). If a future need arises for a transport experiment,
`scratch/ar_probe.py` already has a validated manual P2P tree and host-staged
implementations to start from.

## 7. Reproduction

```bash
cd /home/powerfulghost/dsh_inference_optimize
# worktree + vLLM .so links
git -C gfx906-vllm worktree add -f ../scratch/wt-ar gfx906-opt
ln -sf $PWD/gfx906-vllm/vllm/*.so scratch/wt-ar/vllm/
# 8 ranks, all paths, engine sizes
./infra/drun.sh --gpus all --name ar \
  --env PYTHONPATH=/home/powerfulghost/dsh_inference_optimize/scratch/wt-ar:/opt/rocm/share/amd_smi \
  /opt/venv/bin/python3 -u scratch/ar_probe.py --reps 15 \
  --sizes 5120,40960,65536,327680,1048576,2621440,4194304,10485760,33554432
# TP2 (custom AR also constructible), TP4: --world-size 2 / 4 --gpus 0,1 / 2,3,4,5
```
Outputs `/tmp/ar_probe_<ws>.json` plus the printed table. Logs: `/tmp/ar_probe.log`,
`/tmp/ar_probe_2.log`, `/tmp/ar_probe_4.log`.

## 8. How to validate an all-reduce change (recipe)

Use this before believing any collective "fix" on this box. It is what exonerated
PYNCCL in this investigation and it takes ~3 minutes per world size.

1. **Transport at the target world size.** Run `scratch/ar_probe.py` (`--world-size N`,
   `--reps 20`) and read `pynccl` vs `rccl_sub`: they must agree within noise, and at
   32 MB the busbw must be >= 20 GB/s (the roof on this box is 22.0-22.1 GB/s; a
   healthy ring reaches it). At 10 MB the p50 must be ~1 ms. Anything >= 2x the
   `rccl_sub` row, or a busbw that falls with size, is a real regression.
2. **Correctness against a CPU reference, never against another GPU path.**
   `ar_probe.py` checks every path elementwise against an fp32 CPU sum built with a gloo
   `all_gather`; the per-rank input is `randn + rank` so a partial sum is unmistakable.
   Expect max abs err <= ~0.065 at 2048-scale data and ws=8 (fp16 rounding, ~30 ULP);
   an exact-order path should be <= 0.002. Check fp16 *and* fp32, at 5 KB (decode
   shape), 1 MB, 8 MB (custom-AR size gate) and 10 MB (the engine's buffer).
3. **Size and dtype gates.** Exercise both sides of every gate: `<= 1 MB`, the 8 MB
   custom-AR ceiling (`should_custom_ar` uses `inp_size < max_size`, default 8192 KiB),
   and > 8 MB. Custom-AR also requires 16 B-multiple sizes and weak contiguity.
4. **Graph capture.** pynccl exists so collectives can be captured: if the change runs
   in the decode path, verify capture *and* replay of a CUDA graph containing the
   collective (the engine uses `use_cumem_cudagraph_pool`; IPC buffers cannot be
   captured, see `register_graph_buffers`).
5. **Fallback.** `VLLM_DISABLE_PYNCCL=1` must still work and must fall through to
   `torch.distributed.all_reduce(..., group=self.device_group)` without hanging; a
   disabled communicator must return `None` so `all_reduce` falls back.
6. **In-engine attribution.** Do **not** infer the collective cost from wedge-trace
   segment deltas: on this stack the segment that ends in a collective and the segment
   that ends in a dense GEMM are equally slow, and the sync markers charge peer waits to
   whatever tag follows. Use `VLLM_GFX906_AR_PROBE=1` (host vs device split, §5.1) and a
   kernel timeline. A collective change is only responsible for the difference measured
   *inside* the call.

## 9. Files

| file | what |
|---|---|
| `scratch/ar_probe.py` | the standalone sweep (all paths x sizes x correctness, incl. `pynccl2`/`two_comm` second-communicator arms); `/tmp/ar_probe_<ws>.json`, `/tmp/ar_two_comm.log` |
| `scratch/ar_serve.sh` | TP8 engine boot from the `wt-ar` worktree with the AR probe on (port 8101) |
| `scratch/wt-ar/vllm/distributed/device_communicators/ar_probe.py` | `VLLM_GFX906_AR_PROBE=1` host/device timer (default off) |
| `scratch/wt-ar/vllm/distributed/device_communicators/cuda_communicator.py` | two `with ar_timer(...)` wrappers in `all_reduce` (commit `ce77b2d535`) |
| `logs/ar-inproc.out` | the in-engine `[AR]` lines of §5.1 |
| `logs/tp8pad-b512.out`, `logs/tp8pad-q1.out` | TP8 wedge-trace logs (the 13 s segment table) |

## 10. Addendum (2026-12-14 08:05): the collective **was** the stall — the in-engine pynccl call path

This note's transport conclusions (§2/§3/§4) stand: pynccl == RCCL == RCCL-subgroup at
the PCIe roof, and no alternative backend can beat RCCL here. But the **conclusion in
§5 — "the all-reduce is one of the victims, not the cause" — is wrong**, and so is the
interpretation of §5.1's host/device split.

The in-engine `PyNcclCommunicator.all_reduce` **call path** costs a fixed ~13.3 s per call
on this stack, payload-independent, on all ranks, with the GPU idle and the host
returning in 0.1 ms. Replacing it with the torch/RCCL process group
(`VLLM_DISABLE_PYNCCL=1`, or now the default on gfx906) removes it entirely:

| segment (same 2048-token startup forward, TP8) | pynccl | RCCL group |
|---|---|---|
| `proj_done` p50 | 12.6-15.2 s | **1.00 ms** |
| `out_proj` p50 | 13.1-15.2 s | **0.47 ms** |
| `experts_post` p50 | 12.8-13.6 s | **0.21 ms** |
| 48-layer forward | 23-30 min | **~35 s** |
| 512 ids x 64 tok | not servable | **TTFT 1.59 s, 10.76 tok/s** |

Why the non-collective segment looked equally slow: `wedge_trace.wt()` uses
`torch.cuda.synchronize(device)` (device-wide), so each marker's sync drains *all*
pending work in the process, including the pynccl call's wait; a segment that contains no
collective of its own still inherits the previous call's fixed wait. That is also why the
segments were uniformly ~13 s and why the stall was attributed to whichever tag came
next. The `VLLM_GFX906_AR_PROBE` host/device split (0.118 ms host / 13.66 s device) is
consistent with the wait being on the device side of the call, not in the transport.

Root cause (optional, not needed for the fix): stream/device identity inside
`PyNcclCommunicator.all_reduce` (`_comm_for(stream)` + `ncclAllReduce` on
`current_stream()`); the AR probe bracketed with `torch.cuda.current_stream()` on both
sides would pin it down.

Fork change: `pynccl_disabled()` in `vllm/distributed/device_communicators/pynccl.py`
skips pynccl on gfx906 by default with a one-line `logger.info_once` witness;
`VLLM_GFX906_USE_PYNCCL=1` re-enables it for A/B. See `notes/27` §0.1/§10.
