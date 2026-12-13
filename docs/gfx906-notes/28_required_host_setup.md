# 28 — Required host setup for ROCm boots on this box (two settings, and what failing them looks like)

Status: **verified 2026-12-14 05:19-05:25** on `g92-z20-0` (8x MI50, gfx906). These two
host-level settings are required for every boot on this machine. They are not optional
tuning: without them the engine's own pinned-host-memory protection is silently
inoperative, and a class of multi-second stalls looks exactly like a broken kernel.

**They are nevertheless not the TP8 stall.** With both settings verified active and all
6.899 GB/worker of pinned host shmem mlocked (`Mlocked: 68.1 GB` system-wide,
`0.00 GiB failed`), the TP8 per-segment stall is unchanged (`proj_done` p50 **14.12 s**,
`out_proj` p50 **15.05 s**, baseline 13.4/14.8/15.5 s — see `notes/27` §5/§5.4 and
`logs/tp8trace-mlock.mlock-ab.out`). So: required hygiene, but do not expect it to fix a
slow segment.

## 1. memlock unlimited

| | |
|---|---|
| what | the container's `RLIMIT_MEMLOCK` must be `unlimited` (default is **8192 KiB**, and it is a *hard* limit, so `docker run --ulimit` alone cannot raise it) |
| how | raise dockerd's own limit once per boot: `sudo prlimit --pid $(pidof dockerd) --memlock=unlimited:unlimited`; then `infra/drun.sh` passes `--ulimit memlock=${DRUN_MEMLOCK:--1}:${DRUN_MEMLOCK:--1}` (line ~75) |
| verify on the host | `prlimit --pid $(pidof dockerd) --memlock` -> `MEMLOCK unlimited unlimited` |
| verify in a container | `./infra/drun.sh --gpus none -- bash -c 'ulimit -l'` -> `unlimited` |

## 2. `vm.compact_unevictable_allowed = 0`

| | |
|---|---|
| what | stop the kernel from **compacting** mlocked pages. Compaction migrates pages and invalidates their PTEs exactly like reclaim does, which stops KFD queues even though the pages are "locked". |
| how | `sudo sysctl -w vm.compact_unevictable_allowed=0` (per boot; add to the host setup if it should persist) |
| verify | `cat /proc/sys/vm/compact_unevictable_allowed` -> `0` |

## 3. Why each is needed (the code's own words)

`vllm/utils/host_memory_lock.py` (fork; enabled by default via
`VLLM_ROCM_MLOCK_HOST_SHMEM=1`):

> On ROCm, pinned host allocations (`pin_memory=True` / `cudaHostAlloc`) are backed by
> unlinked `MAP_SHARED` shmem mappings. The kernel is free to reclaim or compact those
> pages, and every MMU-notifier invalidation stops all KFD queues of the process until
> the entire buffer has been re-faulted, which shows up as multi-second stalls (TTFT
> outliers, simultaneous pauses on both TP ranks).
>
> `mlock` makes the resident pages unevictable so reclaim skips them, and
> `mlock2(MLOCK_ONFAULT)` extends that to pages faulting in later without pre-faulting
> sparse tails. Compaction must also be stopped from migrating the locked pages via
> `vm.compact_unevictable_allowed=0` (a machine-wide sysctl), because migration
> invalidates PTEs the same way reclaim does.

## 4. How to verify a boot actually got the protection

Per worker, in the engine log:

```
INFO host_memory_lock.py:246 deferring 6.33 GiB pinned host buffer lock to the post-load budgeted sweep
INFO host_memory_lock.py:178 mlocked 6.33 GiB deferred pinned host buffer at 0x...
INFO host_memory_lock.py:214 mlocked 6.72 GiB of shared host mappings (0.00 GiB failed, 0.00 GiB left unlocked by the 8.00 GiB budget)
INFO host_memory_lock.py:320 mlocked 2.75 GiB of private frontend mappings (0.00 GiB failed)
```

The two numbers that matter are **`0.00 GiB failed`** and **`0.00 GiB left unlocked by
the 8.00 GiB budget`**. System-wide cross-check while a TP8 boot is in its forward:

```
grep -E 'Mlocked|Unevictable|^Shmem:' /proc/meminfo
# with 8 workers, ~6.9 GB shmem each:  Mlocked: ~68 GB, Unevictable: ~68 GB, Shmem: ~57 GB
```

Per-worker: `grep -E 'VmRSS|RssShmem' /proc/<worker>/status` (zero-offload TP8:
`RssShmem ~6.89 GB`; with 14.94 GiB/rank expert offload: `~16.1 GB`).

## 5. The failure signature when a setting is missing

```
WARNING host_memory_lock.py:314 mlock2(MLOCK_ONFAULT) failed on 1056305152-byte private mapping: Cannot allocate memory
...
INFO    host_memory_lock.py:320 mlocked 0.00 GiB of private frontend mappings (2.99 GiB failed)
```

i.e. every `mlock`/`mlock2` returns `ENOMEM` (RLIMIT), `mlocked 0.00 GiB`, and the pinned
host shmem stays reclaimable/migratable. With `compact_unevictable_allowed=1` the locks
can succeed and compaction can still invalidate the PTEs, so check both.

## 5b. `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` (any run at the current speed)

A 48-layer TP8 prefill at ~14 s/kernel-bearing-segment takes **~35 min**, but the
multiproc executor's `execute_model` RPC timeout defaults to **300 s**. A request longer
than that kills all 8 workers mid-step:

```
vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.
TimeoutError: RPC call to execute_model timed out.
[shutdown] Executor: workers still running after SIGTERM; sending SIGKILL count=8
```

Measured 2026-12-14 05:56 (`logs/tp8trace-prof.out`): the request died 5 min in and no
profiler trace was written. Any request-bearing boot on this box needs
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400` (or more) in the worker environment; the
startup profiling forward is not affected (it runs inside worker init, not through the
RPC).

## 6. Also worth keeping

* `VLLM_GFX906_UNMAP_CHECKPOINT=1` (checkpoint mmaps released after load:
  `released 6 checkpoint mappings, VmSize 418.9 -> 242.9 GB`) and NOT re-populating the
  page cache (`echo 3 > /proc/sys/vm/drop_caches` if you choose to use it — but keep it a
  constant across arms, never a variable).
* `--engram-config '{"cpu_offload": false}'` moves the 6.33 GiB PLE table off the host
  but **triggers ~14.94 GiB/rank of expert offload** through the estimator (which then
  counts the PLE table as device memory). Any arm that uses it is the *offloaded* regime,
  not the zero-offload regime of `notes/23` §8.1. Record the `Estimated … offload` line
  and `Model loading took` for every arm.
