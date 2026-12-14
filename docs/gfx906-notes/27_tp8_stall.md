# 27 — TP8 per-segment stall (~4-11 s, GPU idle): kernel table, eliminated set, and the ~19 GB/worker audit

Status: **in flight** — the kernel table (§3.2) is being captured on the main tree right
now (profiler arm details in §3.1); everything else in this note is measured and final.
Owner: agent `tp8-trace` (delegated by `lead`). Tree: `gfx906-vllm` @ `gfx906-opt`
(`ba5a1f9bce`, `ea4ed48935` = the CPU-only fixes of §7). Board: 8x MI50, gfx906,
PCIe-only. Date: 2026-12-14 04:42-… (Asia/Shanghai).

## 0.1 The answer (2026-12-14 07:58-08:05)

**One environment switch fixes TP8: `VLLM_DISABLE_PYNCCL=1`.** It makes vLLM skip its
in-engine `PyNcclCommunicator` and call `torch.distributed.all_reduce(..., group=device_group)`
instead; the worker log changes from
`Using ['PYNCCL'] all-reduce backends` to
`Using [] all-reduce backends (in dispatch order) for group 'tp:0'`.

| measurement (TP8, zero offload, PLE host, `UNMAP=1 HSA_TOOLS_LIB=0`, eager) | PYNCCL | `VLLM_DISABLE_PYNCCL=1` |
|---|---|---|
| `proj_done` p50 | 12 600-15 200 ms | **0.030 ms** (p90 0.040, max 17.3) |
| `out_proj` p50 | 13 100-15 200 ms | **0.090 ms** (p90 0.33, max 78.9) |
| `experts_post` p50 | 12 800-13 600 ms | **0.050 ms** (p90 0.24, max 7.7) |
| `core_enter` / `attn_done` / `moe_done` | 0.02-4 ms | 0.010 / 0.010 / 0.020 ms |
| marker rate, per layer | 4/s, ~45 s/layer | **3687/s, 0.03 s/layer** |
| 48-layer startup forward | 23-30 min | **~35 s** |
| 128 ids x 64 tok (greedy) | ~30 min/forward, not servable | **TTFT 2.05 s, 8.98 tok/s**, median gap 90.2 ms |
| 512 ids x 64 tok (greedy) | " | **TTFT 1.42 s, 10.65 tok/s**, median gap 91.3 ms |

Coherent text in both requests. Evidence: `logs/tp8trace-rccl.out` (16 1648 markers,
`Python scratch/tp8trace_markers.py logs/tp8trace-rccl.out`), `/tmp/tp8rccl_client*.log`.

**It is now a property of the fork, not an env var.** `vllm/distributed/device_communicators/pynccl.py`
skips pynccl on gfx906 by default (`pynccl_disabled()`), logs the witness
`gfx906: PyNccl all-reduce has a fixed ~13 s per-call cost in this engine process;
using the RCCL process group (VLLM_GFX906_USE_PYNCCL=1 re-enables)`, and keeps
`VLLM_GFX906_USE_PYNCCL=1` as the A/B escape hatch (`VLLM_DISABLE_PYNCCL=1` still works).
Verified on a boot that sets **no** pynccl env var: `Using [] all-reduce backends ... for
group 'tp:0'`, the same 2048-token startup forward gives `proj_done` p50 **1.00 ms**
(p90 1.76), `out_proj` p50 **0.47 ms**, `experts_post` p50 **0.21 ms** — against
12.6-15.2 s / 13.1-15.2 s / 12.8-13.6 s for the identical shapes with pynccl — and
512 ids x 64 tok gives **TTFT 1.59 s, 10.76 tok/s** (`logs/tp8trace-auto.out`,
`/tmp/tp8auto_client512.log`).

**Why this is the cause and not the transport:** a standalone `PyNcclCommunicator` is
0.963 ms at the engine's 10 MB buffer (19 GB/s busbw, `notes/26` §2), and the torch
process-group all-reduce on the same 8 GPUs is the same 0.975 ms — both at the PCIe roof.
The fixed ~13.3 s-per-call exists **only inside the engine process**, which no standalone
test can reproduce. The remaining primitive is the call path inside
`vllm/distributed/device_communicators/pynccl.py::PyNcclCommunicator.all_reduce`
(out-of-place `torch.empty_like` + `ncclAllReduce` on `current_stream()`): a stream or
device-identity mismatch there would make every call wait on a fixed event that the
compute stream never satisfies, which matches every observed property (fixed per call,
payload-independent, GPU idle, all ranks, host not blocked). That is the hypothesis to
confirm if the root cause is ever wanted; the **fix is the switch**.



1. **The kernel table was NOT obtained, and TP8 cannot be profiled on this stack as it
   stands.** Two profiler arms failed on the *harness*, not on the engine:
   (i) the 48-layer prefill exceeds the default **300 s** `execute_model` RPC timeout, so
   the executor SIGKILLed all 8 workers mid-step and no trace was written (`EngineDeadError`
   + `TimeoutError: RPC call to execute_model timed out`, 05:56); (ii) with
   `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400` the prefill entered the profiler, but the
   roctracer interposition layer wedged the queues — **1478** `queue_interposition.cpp:374
   Async signal handler still waiting on signal` lines (0 in un-profiled boots) — and the
   profiled prefill did not finish in 45 min; killed, no trace. `rocprofv3` is not
   available on this box (ptrace refused in container). So **(a)/(b)/(c) is UNMEASURED**;
   §4 keeps the decision tree for a harness that can profile here, and the practical
   question moved to the cudagraph A/B (§9).
2. **The practical replacement experiment is the cudagraph/compile A/B (§9), and its first
   half already says something:** with `--enforce-eager` dropped (vLLM compiles the
   backbone: `Compiling a graph for compile range (1, 128) takes 111 s`, then
   `cudagraph_mode=FULL_AND_PIECEWISE`, prefill token graphs only for sizes 1-2), the
   **compiled profile run stalls exactly like the eager one** — `gpu_busy_percent`
   alternates 0-5 % and 100 %, sclk 1485 MHz, same 60 s broadcast heartbeat. So
   compilation/fusion alone is not the lever; the remaining question is whether a
   graph-replayed decode step (FULL decode graph, capture size 1) is fast — that is
   measured by the 128-id x 16-token request once the arm finishes (§9).
3. **The confound that bit the last 24 h of numbers:** every "mitigated" TP8 boot that
   used `--engram-config '{"cpu_offload": false}'` ran with **~14.94 GiB/rank of experts
   offloaded**, not the zero-offload config of `notes/23`. The estimator charges the PLE
   table to device memory when it is *not* host-staged, which pushes the estimate over
   the budget. Witness lines:
   - offloaded arm (`logs/tp8pad-prof3.out`, `logs/tp8pad-vm.out`):
     `Estimated 14.94 GiB per GPU for GGUF expert offload` and
     `Model loading took 11.61 GiB memory`;
   - zero-offload arm (`notes/23` §8.1): no estimator line, `Model loading took
     20.29 GiB memory`.
   The profile in §3 therefore runs **PLE on host** (`--engram-config` default), the
   config where the 12.6-15.2 s per segment was measured.
4. **The ~19 GB/worker is real host memory, and it is not a hidden copy of the weight
   shard.** Live `/proc` of all 8 workers during a TP8 startup forward (§5.1):
   `RssShmem` + `RssAnon` + `RssFile` = 18.3-19.0 GB in the **offloaded** arm
   (`RssShmem 16.11 GB`) and 8.8 GB in the **zero-offload** arm
   (`RssShmem 6.89 GB`). Control: a TP2 worker holding **15.7 GB of VRAM** shows
   `RssShmem 0.44 GB`, and global `/proc/meminfo Shmem` equals 8 x the per-worker
   `RssShmem` (57 GB), so the 16.11/6.89 GB are **host shared memory** in the
   pinned-host (`hipHostMalloc`/shmem) class, not VRAM accounting. Decomposition:
   6.33 GiB is the PLE host table exactly (`deferring 6.33 GiB pinned host buffer lock`
   + `Loaded GGUF PLE table … storage=6.33 GiB on cpu`), and the **extra ~9.2 GB in the
   16.11 GB snapshot is the 14.94 GiB/rank expert offload of that arm** — i.e. the
   confound of §0.2, not a weight copy in the zero-offload config.
5. **The mlock mitigation was inoperative; the host setup is now fixed — and the stall
   did not move. This is a decisive negative result.** `host_memory_lock.py` (on by
   default) exists to stop reclaim/compaction of pinned host shmem, which it documents
   as stopping **every KFD queue of the process**. Untl 05:25 the container
   `ulimit -l` was **8192 KiB** (and that was a *hard* limit, so `--ulimit` alone could
   not raise it), and every boot logged `mlocked 0.00 GiB … (2.99 GiB failed)`. After
   raising dockerd's limit (`prlimit --memlock=unlimited:unlimited`),
   `--ulimit memlock=-1:-1` in `infra/drun.sh`, and
   `vm.compact_unevictable_allowed=0`, the very next TP8 boot locked
   **`mlocked 6.72 GiB of shared host mappings (0.00 GiB failed, 0.00 GiB left
   unlocked)`** per worker (`Mlocked`/`Unevictable` 68.1 GB system-wide) — and the
   segment times were **unchanged**: `proj_done` p50 **14.12 s** (p90 16.31),
   `out_proj` p50 **15.05 s**, `core_enter` 0.03 ms (baseline 13.4/14.8/15.5 s).
   Evidence: `logs/tp8trace-mlock.mlock-ab.out`, `notes/28`. So: the two host settings
   are required hygiene (`notes/28`), but pinned-host-shmem reclaim is **not**
   the cause of the stall.
6. **1952 `fill_` calls in one request is not the model's code** (§6): `qwen4_exp/amd`
   has 16 fill/zero sites, all per-layer or per-request. The row is either framework
   code (§6.2 ranks it) or stall-contaminated timings (avg 1.03 ms, max 144.9 ms for a
   fill — a 145 ms fill at 800 GB/s would be 116 GB, so the duration is the stall, not
   bytes). It cannot by itself explain a token-independent 13 s/segment unless it is a
   per-batch path, which §3 will show.
7. **CPU-only gate fixed** (§7): `drun.sh --gpus none -- pytest tests/gfx906 -q` is
   **76 passed, 14 skipped** again (was: `RuntimeError: No CUDA GPUs are available`, then
   a SIGSEGV in `libLLVM`); three small guards, two commits.

## 1. The segment table as known (from `notes/23` §8.2, `notes/26` §5)

Per decoder layer, TP8, main tree, zero expert offload, 512-token startup forward with
`VLLM_GFX906_WEDGE_TRACE=1` (each row is the `[WS] sync=` after the segment; 8 ranks,
range over ranks/layers):

| segment | kernels inside | collective inside | time |
|---|---|---|---|
| `linear_attn.proj_done` (HC + GDN in-proj) | many | **no** | **12.6-15.2 s** |
| `linear_attn.out_proj` (o_proj GEMM) | few | yes (1 AR) | **13.1-15.2 s** |
| `moe.experts_post` (MoE + reduce) | many | yes (1 AR) | **12.8-13.6 s** |
| `linear_attn.core_enter` (GDN/FLA kernels) | many | no | **0.02-0.09 ms** |
| `moe.experts_pre`, `moe.unique_pre/post`, `layer.moe_done`, `layer.attn_done` | none | no | 0.03-4 ms |

Aggregate over the 512-token startup probe (168 markers, 24 layers): `out_proj`
346.6 s + `experts_post` 317.1 s + `proj_done` 236.7 s = **900 s of sync**, while the
other 102 markers sum to < 0.2 s. Consequence: **~30 min per forward**, prefill or
decode alike; 48 layers x ~3 slow segments x ~13.5 s.

Mitigation ladder (each a one-variable A/B on the same TP8 config):

| knob | median `proj_done` | effect |
|---|---|---|
| baseline (PLE on host, `HSA_TOOLS_LIB=1`, no unmap) | 13.4 s | — |
| PLE in VRAM (`cpu_offload:false`) | 8.2 s | -39 %, **but triggers 14.94 GiB/rank expert offload** |
| + `HSA_TOOLS_LIB=0` | 7.1 s | -47 % |
| + `VLLM_GFX906_UNMAP_CHECKPOINT=1` | startup forward 45 -> 17-20 s/layer | unmap + fadvise of the checkpoint |
| + `echo 3 > drop_caches` | ~11 s/layer, marker rate 4/s -> 7/s | page cache is a large part of it |
| `HSA_ENABLE_INTERRUPT=1` | marker rate 3/s | no help |
| `OMP_NUM_THREADS=1` | load 4x slower | not free |

## 2. Eliminated hypotheses (do not re-run)

| hypothesis | verdict | one-line evidence |
|---|---|---|
| the TP all-reduce **transport** | **excluded** | standalone pynccl 0.060 ms @5 KB / 0.963 ms @10 MB / 2.66 ms @32 MB (19-22 GB/s busbw = PCIe-P2P roof); host time inside `ncclAllReduce` in-engine = 0.118 ms median |
| the in-engine **PYNCCL call path** | **THE CAUSE** (see §0.1) | `VLLM_DISABLE_PYNCCL=1` alone takes `proj_done` 12.6-15.2 s -> 0.030 ms, the forward 23-30 min -> ~35 s, and makes TP8 serve at TTFT 1.42 s / 10.65 tok/s |
| the collective *backend* / env switches | **excluded** | RCCL default PG, RCCL subgroup (`VLLM_DISABLE_PYNCCL=1`) and PYNCCL agree within 6 % at every size; second communicator over the same 8 GPUs has no stall (`pynccl2` 0.954 ms) |
| per-byte cost / buffer placement | **excluded** | in-engine 5 KiB AR costs the **same** 12.76-13.48 s as 10 MB; a fresh 10 MB buffer also 13.0-13.7 s |
| the collective at all | **excluded** | `proj_done` (HC + in-proj GEMMs) contains **no collective** and stalls 12.7-15.2 s; a `[ARX]`-style non-collective control was prepared but is redundant |
| HSA tools library | **contributor only** | `HSA_TOOLS_LIB=0` = -13 % of the stall; imports/serves fine; not the cause |
| clocks / power | **excluded** | sclk 1485-1725 MHz, mclk 800 MHz during the stall; idle 925 MHz; no low-clock state |
| HW queue count | **excluded** | `GPU_MAX_HW_QUEUES=1` vs `4` identical (13.36/14.84/15.01 s medians) |
| host CPU contention / thread count | **excluded** | `HSA_ENABLE_INTERRUPT=1` (no busy-wait) unchanged; `OMP_NUM_THREADS` only slows the load |
| FLA autotune compile storm | **fixed earlier** | pin `ef7d0f4928` + witness `192b6cf1e3`; `~/.triton/cache` static through boot+request (`notes/99` §12) — do not re-open |
| GDN/conv kernel wedge | **gone at TP8** | `core_enter` syncs 0.02-0.09 ms; startup forward completes (no wedge) |
| expert offload / UVA staging | **config-dependent** | zero-offload arms report `Total CPU offloaded parameters: 0.0`; the *offloaded* arms (14.94 GiB/rank) are a different regime — see §0.2 |
| the pad, the MoE kernel, QSA | **excluded** | compute-only and collective segments stall identically; shape-only changes move nothing |

Still open going into §3: **where the device time goes inside one segment** — one/few
huge kernels (a), thousands of small kernels (b), or gaps between kernels (c).

## 3. The profiler arm

### 3.1 The arm being captured

Main tree, TP8, zero expert offload, **PLE on host** (`--engram-config` default
`{"cpu_offload": true}`), i.e. the exact configuration that produced the 12.6-15.2 s
segments. Constants across the run: `VLLM_GFX906_UNMAP_CHECKPOINT=1`,
`HSA_TOOLS_LIB=0`, and the host setup of `notes/28` now active (memlock unlimited,
`vm.compact_unevictable_allowed=0`) — the latter is recorded, not expected to matter
(§5.3). `drop_caches` is deliberately **not** used in this arm (it would confound the
first stall measurement that has no host-side fix in it); the page cache state is
recorded by `scratch/tp8trace_mem.sh`.

```bash
cd /home/powerfulghost/dsh_inference_optimize
MODE=real NAME=tp8trace-prof WT=0 UNMAP=1 HSATOOLS=0 \
  PROFCFG='{"profiler":"torch","torch_profiler_dir":"/tmp/p8",
            "torch_profiler_activities":["CUDA"],"torch_profiler_with_stack":false}' \
  ./scratch/tp8trace_serve.sh          # scratch/tp8trace_serve.sh, main tree
NAME=tp8trace-prof ./scratch/tp8trace_profile.sh
# NOTE: any TP8 request at ~14 s/segment takes ~35 min for the 48-layer prefill,
# which is longer than vLLM's default 300 s execute_model RPC timeout. Without
# VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400 (now in scratch/tp8trace_serve.sh) the
# engine core dies mid-prefill with EngineDeadError + 'RPC call to execute_model
# timed out' and no trace is written (observed 2026-12-14 05:56, logs/tp8trace-prof.out).
```

Profiler artifacts to keep in mind when reading this arm: the profiled process logs
thousands of `W queue_interposition.cpp:374 Async signal handler still waiting on signal
...` lines (1478 in this boot, **0** in the un-profiled boots `tp8trace-mlock`,
`tp8pad-q1`, `tp8pad-wt`), i.e. roctracer interposition perturbs the queue; and the
profiler itself adds a CUDA-activity hook per kernel, so wall times in this arm are
upper bounds on the un-profiled arm.

`scratch/tp8trace_profile.sh`: waits for `/health`; records the arm's
`Estimated … offload` / `Model loading took` / `released … mappings` lines into
`/tmp/p8/arm_meta.txt`; `POST /start_profile`; sends one **512 exact-id** request with
`max_tokens=1` (so the first engine step *is* the whole prefill); sleeps 60 s; then
`POST /stop_profile`, which the engine core services after the running step, i.e. the
trace covers exactly one prefill forward and not the decode steps; then dumps.

Guard lines for this arm (must be recorded, §0.2): see `/tmp/p8/arm_meta.txt`;
**expected** `Model loading took 20.29 GiB` and **no** `Estimated … offload` line. If
the estimator line appears with a non-zero value this boot is the offloaded regime and
must be re-done with PLE on host — the one way the last 24 h went wrong.

Trace → answer: `python3 scratch/tp8_trace_analyze.py /tmp/p8 --top 15`.
It prints, per worker trace, the window, the kernel total and busy %, the gap total and
its bucket counts, the **top-15 kernels by total device time** (calls / total / avg /
max / streams), the top-5 inter-kernel gaps, and the long host-side runtime calls
(`hipStreamSynchronize`, `hipModuleLaunchKernel`, … > 1 ms). It then prints a
provisional (a)/(b)/(c) verdict. The trace **does carry `grid`/`block`** (verified on
`tp8-pad`'s trace: the 205 ms TP2 custom all-reduce is `grid=(1,1,1) block=(512,1,1)`,
i.e. a single workgroup for a 10 MB all-reduce), so a degenerate grid is directly
checkable in the top-15 rows; the `correlation` id additionally attributes each kernel
to its host launch call.

### 3.2 The table (rank 0) — NOT OBTAINED

Both attempts failed before a trace could be written (§3.3), so there is no
`/tmp/p8/*.profiler_out.txt` and **no kernel table**. The raw vLLM table (top 100 by
`self_device_time_total`) would have been written next to the gzipped trace in `/tmp/p8/`
by `vllm/profiler/wrapper.py::_write_profiler_table`; the analysis command is
`python3 scratch/tp8_trace_analyze.py /tmp/p8 --top 15`.

### 3.3 Why there is no trace (both failure modes, reproducible)

1. **`execute_model` RPC timeout (300 s default).** The 48-layer prefill is ~35 min, so
   the multiproc executor kills the workers mid-step:
   ```
   vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.
   TimeoutError: RPC call to execute_model timed out.
   [shutdown] Executor: workers still running after SIGTERM; sending SIGKILL count=8
   ```
   `/stop_profile` then returns an empty reply (curl rc=52) and nothing is written.
   Fixed by `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400` (`notes/28` §5b).
2. **roctracer queue interposition wedges the profiled prefill.** With the timeout
   raised, `/start_profile` succeeds, the request enters the engine, and the process
   emits **1478** lines of
   `W queue_interposition.cpp:374 Async signal handler still waiting on signal
   {.handle=...} after N iterations` (0 occurrences in the un-profiled boots
   `tp8trace-mlock`, `tp8pad-q1`, `tp8pad-wt`). The prefill did not finish in 45 min
   (un-profiled it is ~35 min); killed. The interposition layer is measuring itself.
   `rocprofv3` is unavailable on this box (ptrace refused in the container), so there is
   currently **no working in-engine kernel timeline at TP8** — a future attempt needs a
   different mechanism (e.g. a device-side timestamp sink or a lower-overhead tracer that
   does not interpose the HSA signal path).

Wall-vs-kernel-total ratio to report with it: `wall` = prefill duration measured by the
client (`TTFT`), `kernel total` = the analyser's `kernel_total_ms`. If the ratio is
~1 x 10^4 the device is idle for almost the whole prefill (shape (c)); if it is ~1 the
kernels themselves are the stall (shape (a)/(b)).

## 4. (a)/(b)/(c) decision tree

Read the analyser output in this order:

1. **`kernel_total_ms` vs `window_ms`.**
   - `kernel_total < 0.5 x window` → **(c) gaps dominate.** Then read `top_gaps` and
     `long_host_runtime_calls`: a multi-second `hipStreamSynchronize` /
     `hipEventSynchronize` with an empty device timeline means the host is waiting for a
     device that never starts (the `notes/20`/`notes/25` "work behind a blocked queue"
     family, or a KFD queue stop — §5.4). A gap with **no** long host call means the
     stream was simply never submitted to (launch starvation).
   - `kernel_total >= 0.5 x window` → go to 2.
2. **`top_kernels[0].total_ms` vs `window_ms`.**
   - `>= 0.5 x window` with a small call count → **(a) one/few kernels with a huge
     total.** Name + stream identify it; a degenerate grid/block is the first thing to
     check (the trace does not carry grid/block on ROCm — check the kernel's launch site
     and its shape arguments, then reproduce standalone).
   - otherwise → **(b) many small kernels whose sum is the stall.** Then
     `kernels` count and `avg_ms` tell whether it is launch overhead (thousands of
     <= 10 us kernels) or genuinely slow small kernels; per-layer counts are the number
     to divide by 48 (or 24 for MoE-only work).
3. **Consistency checks** (whichever shape): (i) does the same kernel/tag appear in the
   segment that has *no* collective (`proj_done`)? (ii) is the gap/kernel pattern
   identical on rank 0 and rank 7 (same shape, different data)? (iii) does the total
   scale with the number of layers (48) and not with tokens (512 vs 2048)?

Interpretation per branch:

| shape | what it means | next action |
|---|---|---|
| (a) | one kernel owns the stall, in every segment | take the kernel name + launch site, find the degenerate grid/shape, reproduce it standalone on one GPU; if the same kernel appears in both the collective and non-collective segments it is a generic kernel (norm/fill/MoE) whose grid collapses |
| (b) | the engine is doing thousands of tiny kernels per segment | count per layer; this is the launch-overhead / eager-mode tax (+2-4 s kernels/segment); the fix is fusing/removing the per-layer loop, or the `fill_` path of §6 |
| (c) | the device is idle; the host is waiting or the queue is stopped | with a long host sync: chase what stops the KFD queues (§5.4 mlock/RLIMIT is the prime suspect, and `notes/20`/`notes/25` the prior art); without: launch starvation / a blocking host call between launches |

## 5. Host-memory audit: what the ~19 GB/worker really is

### 5.1 Measured (all 8 workers, live `/proc/<pid>/status` + `smaps`)

Two arms, same live method:

| per worker | **offloaded arm** (`tp8pad-prof3`, `Estimated 14.94 GiB/rank`) | **zero-offload arm** (`tp8trace-mlock`, §0.2 config) |
|---|---|---|
| `VmSize` | 70.6-71.4 GB | (see sampler log) |
| `VmRSS` | 18.3-19.0 GB | 8.8 GB |
| **`RssShmem`** | **16.11 GB** (all 8 within 4 KB) | **6.89 GB** (all 8 identical) |
| `RssAnon` | 1.59-2.34 GB | 1.34-1.39 GB |
| `RssFile` | 0.589-0.591 GB | 0.555 GB |
| global `/proc/meminfo Shmem` | (not sampled while alive) | **57.2 GB** = 8 x 6.89 GB + frontend |
| global `Mlocked`/`Unevictable` | — | **68.1 GB** (all shared maps locked, `0.00 GiB failed`) |

`RssShmem` is host shared memory (`MAP_SHARED`/shmem, the `hipHostMalloc`/pinned-host
class), and the global `Shmem` number proves it: it is exactly 8 x the per-worker
value. It is not VRAM (a TP2 worker holding 15.74 GB of VRAM shows `RssShmem 0.44 GB`;
`mem_info_gtt_used` is 15 MB/card, so it is not GTT).

Where it comes from, by code path (bytes/rank):

| allocation | offloaded arm | zero-offload arm | reachable? | freeable? |
|---|---|---|---|---|
| PLE n-gram table (`--engram-config` default `cpu_offload:true`) | 6.33 GiB | **6.33 GiB** (measured: `deferring 6.33 GiB pinned host buffer lock`, `storage=6.33 GiB on cpu`) | yes, live | only by moving PLE to VRAM — which triggers expert offload (§0.2) |
| offloaded expert host tensors (UVA, `Estimated 14.94 GiB/rank`) | **~9.2 GB** (16.11 - 6.33 PLE - misc) | **0** | live in that arm | not without changing the offload decision |
| pinned staging / cached pin blocks from the GGUF weight stream | ~0 extra | ~0.5 GB (6.89 - 6.33) | cached | `torch._C._host_emptyCache()` (untested; small here) |
| checkpoint mmaps | 0 | 0 | released by `ba12e4cb79`; `RssFile` 0.56-0.59 GB | n/a |
| host copy of the weight shard (20.29 GiB/rank) | **does not exist** | **does not exist** | — | — |
| torch/ROCm host heap | 1.59-2.34 GB `RssAnon` | 1.34-1.39 GB | yes | partly (`gc.collect()`, `malloc_trim(0)`) |

Answer to the lead's question: **the 19 GB is real and freeable, and it is not a 20 GiB
weight copy**. In the zero-offload config the host shmem is just the 6.33 GiB PLE table
(+0.5 GB), and it is now mlock-protected; the extra 9.2 GB that made the earlier
snapshot 16.11 GB was the offloaded arm's expert staging. The page cache of the
checkpoint (up to ~188 GB) is a separate, already-known consumer (`unmap` + `fadvise`,
`drop_caches`).

Cross-check with the box (zero-offload, mlock active): 8 x 6.89 GB shmem = 57 GB
(Mlocked) + 8 x ~1.4 GB anon = 11 GB + page cache. During the load the sampler saw
`Cached` up to ~115 GB and `MemFree` 242 GB.

### 5.2 Why this can stall the GPU with the device idle (the mechanism the tree already documents)

`vllm/utils/host_memory_lock.py` (fork, on by default):

> On ROCm, pinned host allocations (`pin_memory=True` / `cudaHostAlloc`) are backed by
> unlinked `MAP_SHARED` shmem mappings. The kernel is free to reclaim or compact those
> pages, and **every MMU-notifier invalidation stops all KFD queues of the process**
> until the entire buffer has been re-faulted, which shows up as multi-second stalls
> (TTFT outliers, simultaneous pauses on both TP ranks).

That is exactly the observed shape: per kernel batch, all 8 ranks, seconds, GPU idle,
size-independent, and every memory lever (PLE moved, unmap, drop_caches) moves it.

### 5.3 The mitigation was not running; now it is, and the A/B is negative

| quantity | before | after (2026-12-14 05:19-05:25) |
|---|---|---|
| container `ulimit -l` | **8192 KiB** (hard limit) | **unlimited** (dockerd `prlimit --memlock=unlimited:unlimited` + `--ulimit memlock=-1:-1` in `infra/drun.sh`) |
| `vm.compact_unevictable_allowed` | 1 | **0** |
| log, per worker | `mlocked 0.00 GiB of private frontend mappings (2.99 GiB failed)` + many `mlock2 … Cannot allocate memory` | `mlocked 6.33 GiB deferred pinned host buffer` + `mlocked 6.72 GiB of shared host mappings (0.00 GiB failed, 0.00 GiB left unlocked by the 8.00 GiB budget)` + `mlocked 2.75 GiB of private frontend mappings (0.00 GiB failed)` |
| system-wide | — | `Mlocked: 68.1 GB`, `Unevictable: 68.1 GB` |
| **`proj_done` p50** | 13.4 s | **14.12 s (p90 16.31)** |
| **`out_proj` p50** | 14.8 s | **15.05 s** |
| `core_enter` | 0.03 ms | 0.03 ms |

So the two host settings are **required for correctness of the memory-protection layer**
and are now verified in `notes/28`, but they are **not** the stall: the segment times are
the same to within run-to-run noise. The per-batch, multi-second, device-idle stall is
therefore *not* pinned-host-shmem reclaim/compaction.

### 5.3b VRAM headroom and GTT during the stall (measured 06:11, same arm as §3)

| quantity | during the startup forward (stall samples) |
|---|---|
| per-card `mem_info_vram_used` | **21.70 GB of 34.34 GB** (63 % used, **12.6 GB free**) |
| per-card `mem_info_gtt_used` | 14-62 MB |
| system-wide GTT max over the whole boot | **0.2 GB** |
| `gpu_busy_percent` at 1 Hz | alternates **100 %** (kernel burst) and **0-7 %** (stall) |
| `pp_dpm_sclk` during the stall / burst | **925 MHz** / 1725 MHz |

So the device does not idle because of VRAM pressure: it sits at its idle clock with
12.6 GB of VRAM free and no GTT fallback. A `--gpu-memory-utilization 0.70` control
cannot move this (nothing is oversubscribed); the "driver backs pages with GTT" variant
of the memory story is excluded by the 14-62 MB GTT reading.

### 5.4 What that leaves

Kernel-level attribution is the remaining measurement (§3): one kernel with a huge total
(a), thousands of small kernels (b), or gaps (c). The pre-existing evidence points at
(c)-with-idle-device (GPU 0-20 %, host not blocked inside the collective, syncs that
return seconds later), and the tiny-TP2 trace of §6 is also (c) (23 gaps > 50 ms =
14.08 s, with host-side `hipModuleLoadDataEx`/Triton JIT inside them). If the TP8 trace
is (c), the next question is *what holds the queue* — with reclaim, compaction, clocks,
queue count, transport and host CPU pressure all now excluded by direct A/B.

## 6. The 1952 `fill_` row (`at::native::vectorized_elementwise_kernel<4, FillFunc…>`, 2004.4 ms / 1952 calls / 1.03 ms avg / 144.9 ms max)

### 6.0 Measured geometry (from the trace in `/tmp/p8d`, not inferred)

`at::native::vectorized_elementwise_kernel<4, FillFunctor<int>>` **is** the row, and it
is an **int32** fill: `grid=(65536,1,1) block=(256,1,1)` for 1858 of the 1876 calls, i.e.
N = grid x block x 4 = 67.1 M elements = **268 MiB per fill**, written at
p50 **0.326 ms = 822 GB/s** (the HBM write roof). The 135-144 ms `max` values are the
slowest five of the same 268 MiB fill and are 400x the bandwidth time: they are
**stall-contaminated timings**, not a big buffer.

Arrival pattern: 8 bursts of ~220 fills (one burst per 64-token prefill chunk of a
512-token request), 38 us apart; the bursts sit *between* the big gaps, never inside
them. 1876 x 0.33 ms = 0.62 s of the 19 s window (plus ~1.1 s of stall-contaminated
outliers = the 1.7 s table row). Note also `recompute_w_u_fwd_kernel` = 2318 calls =
48 layers x 8 chunks x ~6, which says the traced arm is the **real 48-layer arch** at
TP2, not the 2-layer dummy config — its `cross_device_reduce_1stage_push` is the TP2
custom all-reduce (`grid=(1,1,1)`, 205 ms/call), which is disabled at TP8 by the
`>2 PCIe-only` guard of `notes/26` §4.

Conclusion: 1952 fills is **not pathological per call** (each is a bandwidth-bound
268 MiB memset) and is not the stall. If those same fills run per layer in the TP8 arm
they would cost 10-40 ms/layer, not seconds. Still worth one `with_stack:true` run if a
future arm shows them on the hot path.

### 6.1 What it cannot be

In the real architecture (`vllm/models/qwen4_exp/amd/**`) there are **16** fill/zero
sites in total, and every one is per layer or per request:

| site | multiplicity per forward |
|---|---|
| `amd/qsa.py:501 output.zero_()` (sparse-attn output) | 1 per QSA layer (12) |
| `amd/qsa.py:951 gate[num_tokens:].zero_()` | 1 per QSA layer |
| `common/qsa_indexer.py:168,199 out.fill_(PAD_SLOT_ID)` | 1-2 per indexer layer |
| `common/qsa_indexer.py:543 logical_positions[…].fill_(-1)` | 1 per indexer |
| `amd/model_state.py:121,153,157,186,189` fills | per request (sequence bookkeeping) |
| `amd/ple_layer.py:72`, `hyperconnection.py:81`, `ple_layer.py:794` (`zeros_like`) | construction / 1 per PLE layer |
| `amd/model.py:1050,1081` `zeros` | multimodal path only |
| `fused_moe/fused_moe.py:2111 intermediate_cache3.zero_()` | 1 per MoE layer |
| `fused_moe/routed_experts.py:447 destination.fill_(…)` | per destination tensor load |

Even at 48 layers that is ~50-150 calls per forward, not 1952. So the row is
**framework-side or the profiler window also covered the startup forward**, not the
model's per-layer code.

### 6.2 Ranked candidates (calls/request x bytes)

| candidate | why | how to confirm |
|---|---|---|
| `torch.zeros`/`fill_` in the **MoE prepare/finalize** path (`fused_moe/prepare_finalize/batched.py`, `alltoall_*.py`, `moonep.py`, `deep_gemm_*`) | the TP2 tiny model still runs the routed-expert path; these allocate per-expert/per-destination buffers with `torch.zeros`, sometimes per local expert and per layer | annotate one forward with `record_function` or run the tiny model with `torch_profiler_with_stack:true` and grep the stack for these files |
| `gguf.py:3146 qweight_type.data.fill_(q8_type)` in `create_weights` | one fill **per quantized parameter** — the real model has ~2-3k quantized params (48 layers x QKV/O/MoE/shared/PLE); the tiny model has few, but the *loader* path is where thousands of fills naturally appear | count params: `sum(1 for m in model.modules() if hasattr(m,'qweight_type'))`; if the profiler window included `initialize_model`, this is the number |
| `routed_experts.py:447 destination.fill_` | per destination load, could be per expert per layer | grep a stack/trace |
| vLLM's **attention/metadata** builders (`slot_mapping`, `seq_lens`, block tables) | per layer per request, small tensors, but numerous | `with_stack:true` on one request |
| `torch.zeros` in the **sampler / logits** path | per decode step | count decode steps in the window |

The 144.9 ms max is **not** a big buffer: at the measured 769-803 GB/s HBM roof a fill
of 145 ms would be 111-116 GB. A fill that slow is the stall showing up *inside* the
kernel's recorded duration (queue/occupancy), i.e. it is another observer — the same
pattern as the all-reduce (`notes/26`). It should not be treated as the cause until §3
shows the fills are on the hot path.

## 7. CPU-only gate: fixed and validated

While the board was busy, `vllm/platforms/rocm.py::_get_gcn_arch` was making
`import vllm` require a GPU (`RuntimeError: No CUDA GPUs are available`), which broke
the CPU-only test gate. Fixing it uncovered a second, independent CPU-only crash.

My two commits were later squashed away by the coordinator's landing; the same content is
on `gfx906-opt` as **`e7f54a8a66`** (`_get_gcn_arch`) and **`6b3a272037`** (the
`env_override` + fixture hunks), verified with the same command.

| landed commit (my orphaned equivalent) | change | evidence |
|---|---|---|
| **`e7f54a8a66`** (mine: `ba5a1f9bce`) | `_get_gcn_arch`: amdsmi first (unchanged), then `torch.cuda` **only** when `is_available()`/`device_count() > 0`, else return `""`; all `_ON_*` predicates are substring tests and read False | CPU-only: `_GCN_ARCH=''`, `on_gfx906() False`, `import vllm.platforms.rocm` clean |
| **`6b3a272037`** (mine: `ea4ed48935`) | (1) `env_override._maybe_promote_torch_symbols_for_rocm`: skip the `libtorch_cpu.so` RTLD_GLOBAL preload when `/dev/kfd` is absent — with no device the later Triton import SIGSEGVs in `libLLVM.so.23.0git` (fixed offset `0x842890`, `segfault at 0`; control: `HSA_TOOLS_LIB=1`, which the function already treats as "skip", makes the import pass); (2) `tests/gfx906/test_moe_pad_inter.py` local `default_vllm_config` fixture falls back to `DeviceConfig(device="cpu")` when there is no device | `drun.sh --gpus none -- pytest tests/gfx906 -q` -> **76 passed, 14 skipped** (was: RuntimeError at collection, then SIGSEGV) |

Also fixed the environment: the venv was missing `tblib` (declared in
`requirements/test/rocm.in:29`), which made `tests/conftest.py` fail before any test;
installed `tblib==3.2.2` into `venv`.

Tree hygiene (not mine to commit): `gfx906-vllm/core.7` is a **tracked 859 MB core
dump** (committed in `ba12e4cb79`) and crash dumps keep overwriting it in the worktree
(`VmSize`-era artifacts). It should be `git rm --cached` + `.gitignore`d; the crash
cores I produced while bisecting the `libLLVM` SIGSEGV were removed (9 files, ~13 GB).

## 9. The cudagraph A/B (the practical question, after profiling was ruled out)

Rationale: a segment has ~40 launches; 14 s / 40 = ~350 ms **per launch**, a number no
kernel measurement supports. CUDA/HIP graphs replay the whole forward with one launch.
If capture succeeds and the stall collapses, the diagnosis is "per-launch cost inside
this process" and the fix is to ship graphs (vLLM's default mode anyway).

Arms (identical flags except eager): main tree, TP8, zero offload, PLE on host,
`UNMAP=1 HSA_TOOLS_LIB=0`, `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400`,
`--max-model-len 2048 --max-num-batched-tokens 128`, no `--profiler-config`.

| arm | `--enforce-eager` | startup-forward metrics | 128-id request TTFT / decode gaps |
|---|---|---|---|
| A | dropped (cudagraphs on) | PENDING | PENDING |
| B (control) | on | PENDING | PENDING |

First attempt at arm A failed to **initialize** for a non-graph reason: with
`VLLM_GFX906_WEDGE_TRACE=1` the markers call `time.monotonic()`, which Dynamo cannot
trace once `--enforce-eager` is gone:

```
RuntimeError: Worker failed with error 'Attempted to call function marked as skipped
  ... builtin `time.monotonic`'  (from vllm/model_executor/layers/wedge_trace.py:42)
Engine core initialization failed.
```

So arm A runs with `WT=0` and is measured by **wall time** of the startup forward and of
one 128-id prefill (not by markers). The control arm B can keep `WT=1`; for a like-for-like
number, note that B's eager forward has ~14 s/segment (measured with `WT=1` in
`logs/tp8trace-mlock.mlock-ab.out`).

**Arm A: the compiled profile run is not faster than the eager one.** Eager reference
(`logs/tp8trace-prof.out`): `Model loading took` 22:03:51 -> `GPU KV cache size` 22:27:14
= **~23.3 min**. Compiled arm (`logs/tp8trace-cg.out`):
`[backbone] Initial profiling/warmup run took **1369.43 s** = 22.8 min` (after 111 s of
Inductor). ~2 % difference: compiling and fusing the backbone does not move the stall.

Arm A interim (07:26, `logs/tp8trace-cg.out`): with compile+cudagraphs on, each rank
spends 19 s in Dynamo and **111 s compiling the backbone graph for the (1,128) range**,
then the compiled profile run stalls exactly like the eager one — `gpu_busy_percent`
swings 0-5 % <-> 100 %, `sclk` 1485 MHz, same 60 s `shm_broadcast` heartbeat. The captured
config is `cudagraph_mode=FULL_AND_PIECEWISE` with `cudagraph_capture_sizes=[1,2]`,
`max_prefill_cudagraph_capture_tokens=2`, `decode_cudagraph_capture_request_sizes=[1]`,
so a 128-token **prefill is not graph-captured** (compiled piecewise, still many
launches) while the **decode step is a FULL graph replay**. That makes the 16-token
decode in the request the decisive part of arm A: if graph replay is fast, the per-batch
cost is launch/queue-side and graphs are the fix; if the decode gaps stay at ~13 s, the
stall survives graph replay and is device/driver-side, not launch-side.

## 8. Files

| file | what |
|---|---|
| `scratch/tp8trace_serve.sh` | TP8 launcher for this note (`MODE=real\|dummy`, `EAGER`, `PROFCFG`, `UNMAP`, `HSATOOLS`, `WT`, `EXEC_TIMEOUT`) |
| `scratch/tp8trace_profile.sh` | wait-for-health -> `start_profile` -> 512-token request -> `stop_profile` -> dump, with the arm's guard lines |
| `scratch/tp8trace_markers.py` | `[WT]`/`[WS]` parser: per-tag sync p50/p90/max, marker rate, per-layer time |
| `scratch/tp8trace_mem.sh` | read-only sampler: global meminfo, per-card VRAM/GTT, per-worker RSS classes |
| `scratch/tp8_trace_analyze.py` | trace -> top-15 kernels (with grid/block) / gaps + host calls inside them / (a)/(b)/(c) verdict |
| `logs/tp8trace-mlock.mlock-ab.out` | the mlock/compact_unevictable A/B (negative) |
| `logs/tp8trace-prof.out` | the two failed profiler arms (execute timeout; interposition) |
| `logs/tp8trace-cg.out` | the cudagraph/compile arm |
| `/tmp/p8/arm_meta.txt`, `/tmp/p8/client.log` | arm guard lines and the client result (no trace was ever written) |
