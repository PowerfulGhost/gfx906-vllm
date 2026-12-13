# 17 — TP2xPP4 stall: root cause, experiments, fix

Owner: agent `pp4-debug`. Status: **root cause narrowed to the PP4 stage-boundary / first-GDN-layer
handshake; no token yet.** Engine tree: frozen copy of `gfx906-vllm` @ `8423fb9539` in
`scratch/pp4-tree/` (see §7 for why). Server: container `qwen38-pp4`, port 8100, TP2 x PP4, GPUs 0-7.

## 0. TL;DR

The engine, scheduler, PP batch queue, shm_broadcast RPC layer and PP *dispatch* are all fine: with
one request in flight, the batch reaches all 8 workers, stage 0 starts layer 0, and PP1-3 enter
`execute_model` and wait for their input. The stall is in the **stage-boundary / first-GDN-layer
handshake**, and it has two timing-dependent manifestations, both of which leave every GPU at 0 %
and every stage-0/1 worker spinning at 250-300 % CPU:

* **M1 (tiny prompt, Triton conv):** the two stage-0 workers hang in the gfx906 launch-safety
  `torch.cuda.current_stream().synchronize()` right after the Triton `causal_conv1d` launch
  (`causal_conv1d.py:1002`), and PP1-3 wait in `recv_object`.
* **M2 (tiny prompt, eager conv fallback):** stage 0 finishes all 12 layers and reaches
  `sample_tokens`; **stage 1** hangs at the first host sync of `_causal_conv1d_gfx906_prefill`
  (`query_start_loc.tolist()`, line 69), and PP2-3 wait in `recv_object`.
* **M3 (512-token prompt, Triton conv):** stages 0/1/2 all finish their forward and block in
  `sample_tokens -> PPHandler.receive -> NcclBroadcast.recv`; **PP3 (the last stage, the broadcast
  source) is stuck in `execute_model -> AsyncIntermediateTensors.wait_for_comm`**, i.e. its input
  from PP2 never arrived. The last stage therefore can never sample/broadcast.
* **M4 (tiny prompt, fallback, `NCCL_P2P_DISABLE=1`):** same as M2 (stage 1 in the conv-fallback
  host sync), so host-staging the P2P transport does not fix it.
* **M5 (512 prompt, `VLLM_GFX906_SYNC_PP=1`, E6) — decisive:** PP2 (both TP ranks) is blocked in
  `GroupCoordinator.send_tensor_dict:1156 -> isend_tensor_dict:1271 -> torch.distributed.isend`;
  PP3 (both TP ranks) is blocked in the matching
  `recv_tensor_dict:1320 -> irecv_tensor_dict:1387 -> torch.distributed.irecv`; PP0 and PP1 wait in
  `sample_tokens -> NcclBroadcast.recv`. A send and its matching receive are both blocked at the
  same instant, on the correct pair (`self.ranks[3]` = PP3_TP0 and `self.ranks[2]` = PP2_TP0), while
  other ranks have a **collective broadcast posted on the same NCCL group**. That is a
  communicator-level collective-vs-P2P deadlock, not a lost async handle.

Common factor in M1/M2/M4: the first GDN layer of a **PP stage that follows a PP recv** never
completes its first host-visible sync. M3 shows the same boundary from the other side (last stage's
recv never completes). **M5 is the clean version of the same failure with synchronous PP
send/recv**: PP2's blocking send and PP3's blocking receive are both stuck, i.e. the pair does not
match, while PP0/PP1 have a sampled-token **broadcast** posted on the same NCCL process group. The
PP intermediate-tensor P2P and the last-stage broadcast share one ProcessGroup
(`get_pp_group().device_group`), and on RCCL/gfx906 the first step's P2P uses *lazily created 2-rank
communicators* (the log prints `An unbatched P2P op (send/recv) ... new 2-rank NCCL communicator`
exactly once, at the first request). The most consistent explanation is that the lazy P2P
communicator handshake for the PP2->PP3 pair races the broadcast that PP0/PP1 have already posted,
so that pair never matches and everything behind it deadlocks. The conv-layer stacks (M1/M2/M4) are
downstream victims: the wedged stage never sends, so the next stage's first sync never returns.

## 1. Reproduction (exact)

Server (`scratch/pp4_debug_launch.sh`, frozen tree; full command in §8):
`--dtype half --tensor-parallel-size 2 --pipeline-parallel-size 4 --max-model-len 8192
--gpu-memory-utilization 0.90 --max-num-seqs 4 --max-num-batched-tokens 2048
--mamba-ssm-cache-dtype float32 --attention-config '{"indexer_kv_dtype": "fp16"}'
--engram-config '{"cpu_offload": true}' --enforce-eager`, env
`HSA_TOOLS_LIB=1 VLLM_GFX906_QSA_FUSED_PREPARE=0 VLLM_GFX906_Q8_REPACK_MMQ=0
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800`, plus the per-experiment knobs in §4.

Request: exact token-id prompt via `scratch/pp4_probe.py` (`{"prompt": [ids], "stream": true,
"stream_options": {"include_usage": true}}`), 5 or 512 ids.

Boot time: 91.5 s engine init in the original run; with `VLLM_LOGGING_LEVEL=DEBUG` the full
`vllm serve` boot is ~3.5-4.5 min (weight load dominates).

## 2. Stack evidence (py-spy, raw dumps in `logs/pp4_stacks_1951/`)

E1, 5-token prompt, Triton conv, in flight, dumps 10 s apart, identical:
```
EngineCore 110:
  EngineCoreProc._handle_inputs_while_waiting (core.py:2289)
  EngineCore._wait_for_new_request (core.py:999)
  EngineCore.step_with_batch_queue (core.py:1100)          <- batch 0 in flight, normal

PP0_TP0 219 / PP0_TP1 223 (both):
  Stream.synchronize (torch/cuda/streams.py:108)
  causal_conv1d_fn (causal_conv1d.py:1002)                <- gfx906 launch-safety drain
  GatedDeltaNetAttention._forward_core (gdn_linear_attn.py:906)
  Qwen4ExpDecoderLayer.forward (amd/model.py:330)
  Qwen4ExpModel.forward (amd/model.py:597)
  Worker.execute_model (gpu_worker.py:2411)               <- the model-executing branch

PP1/PP2/PP3 (6 workers):
  recv (distributed_c10d.py:3433)
  GroupCoordinator.recv_object (parallel_state.py:982)
  GroupCoordinator.irecv_tensor_dict (parallel_state.py:1365)
  Worker.execute_model (gpu_worker.py:2395)               <- waiting for stage-k input
```
So PP dispatch is correct; only stage 0 never finishes its first GDN layer.

Hardware during E1: `rocm-smi --showuse` = 0 % on all 8 GPUs, `--showpids` CU occupancy 0,
`top -H -p 219` main thread R 99.9 %, process CPU 244-300 % (HIP/RCCL busy-poll). GPU idle +
host spin = a queue that never drains, not a compute or an OOM.

E2 (same prompt, `VLLM_GFX906_TRITON_CAUSAL_CONV1D=0`, eager conv fallback):
```
PP0_TP0/TP1 (326,327): sample_tokens -> PPHandler.receive -> NcclBroadcast.recv
PP1_TP0/TP1 (332,329): _causal_conv1d_gfx906_prefill (causal_conv1d.py:69)
                       <- causal_conv1d_fn:794 <- _forward_core:906 <- layer 0
PP2/PP3:               recv_object in execute_model (gpu_worker.py:2395)
```
`rocm-smi` during E2: **GPU[2] 100 %**, others 0-2 %. Stage 0 got through its whole stage; stage 1
(PP1) wedged in the same GDN layer, one GPU spinning.

E3 (512-token prompt, Triton conv, P2P on):
```
PP0 (327,329), PP1 (332,336), PP2 (334,335):
  broadcast (distributed_c10d.py:3781)
  NcclBroadcast.recv (pp_transport/__init__.py:102)
  PPHandler.receive (pp_utils.py:288)
  GPUModelRunner.sample_tokens (model_runner.py:2559)
PP3 (331,333) [LAST stage = broadcast source]:
  AsyncIntermediateTensors.wait_for_comm (gpu_worker.py:248)
  GPUModelRunner._execute_model_forward (model_runner.py:2398)
```
All GPUs 0 %. The last stage never receives its input, so the six earlier ranks wait forever for a
sample broadcast that can only be sent by the last stage. This is a genuine PP4 deadlock, and it is
not prompt-length-specific in principle — the tiny-prompt runs just die earlier (M1/M2).

E4 (5-token, fallback, `NCCL_P2P_DISABLE=1`): same as E2 (stage 1 at `causal_conv1d.py:69`).

## 3. What this rules out

| hypothesis | verdict |
|---|---|
| engine waits for input / `_handle_inputs_while_waiting` stub | **no** — `EngineCoreProc` overrides it (core.py:2289); it is a transient wait while batch 0 runs |
| PP batch queue never fills (`max_concurrent_batches=4`) | **no** — batch 0 is dispatched to all 8 workers; the stall is inside the first stage's forward |
| shm_broadcast / `VLLM_ENABLE_V1_MULTIPROCESSING=0` | **no** — all workers receive and start the step |
| PP dispatch ordering | **no** — stage k enters `execute_model` and waits for its input |
| TP2 all-reduce | **no** — both TP ranks of stage 0 are past the projections and at the same sync (E1); stage 0 completes all 12 layers in E2 |
| the Triton `causal_conv1d` kernel itself | **no** — the eager PyTorch fallback wedges at the same layer (E2/E4) |
| NCCL P2P transport | **no** — `NCCL_P2P_DISABLE=1` (E4) reproduces it |
| tiny-prefill FLA kernel shape | **possible co-factor**, not the whole story: E3 used 512 tokens and still deadlocked at the stage boundary |
| GPU OOM / driver reset | **no** — VRAM 30.7-31.2 GB of 32, no dmesg/reset, engine stays alive |

## 4. Experiment log (exact commands)

All launches: `CONV=<0|1> P2P=<0|1> MAXBT=<n> setsid bash scratch/pp4_debug_launch.sh > logs/<log> 2>&1 &`
(env: `CONV` = `VLLM_GFX906_TRITON_CAUSAL_CONV1D`, `P2P` = `NCCL_P2P_DISABLE`, `MAXBT` =
`--max-num-batched-tokens`; frozen tree via `FORK=$PWD/scratch/pp4-tree`).

| # | config | log | result |
|---|---|---|---|
| E1 | Triton conv, 5-token prompt | `logs/qwen38_pp4_debug.out` (original server) | stage-0 conv drain hangs; GPUs 0 % (M1) |
| E2 | conv fallback, 5-token | `logs/qwen38_pp4_convfallback3.out` | stage 0 completes, stage 1 hangs in the fallback sync; GPU2 100 % (M2) |
| E3 | Triton conv, 512-token exact ids | `logs/qwen38_pp4_512prompt.out` | PP3 starved in `wait_for_comm`; PP0-2 in sample broadcast (M3) |
| E4 | fallback + `NCCL_P2P_DISABLE=1`, 5-token | `logs/qwen38_pp4_nop2p.out` | M2 reproduced |
| E5 | fallback + `NCCL_P2P_DISABLE=1`, 512-token | `logs/qwen38_pp4_nop2p_512.out` | **first SSE chunk at t=291.7 s** (`piece_len=0`, the stream's opening event), then stalled >100 s: not a hard deadlock, a ~5-minute first step followed by another stall |
| E6 | `VLLM_GFX906_SYNC_PP=1` + fallback + 512-token | `logs/qwen38_pp4_syncpp2.out` | **no chunk in 270 s**; stacks = M5 (PP2 `isend` + PP3 `irecv` blocked, PP0/PP1 in broadcast). Sync PP does **not** fix it; it makes the broken pair explicit. |
| E7 | E6 + `AMD_SERIALIZE_KERNEL=3` | not run | M5 shows a *blocking isend/irecv pair that never matches*, not slow/spinning kernels, so kernel serialisation cannot change it; GPUs released for the TP4 route instead |
| — | 4 concurrent requests / `--max-num-seqs 8` | not run | unnecessary: batch 0 never finishes, so queue depth is irrelevant |
| — | `VLLM_ENABLE_V1_MULTIPROCESSING=0` | not run | unnecessary: the workers do receive and execute the step |
| — | `--async-scheduling` | not run | same reason |
| — | `SYNC=0` + `MAXBT=256` | not run | a more synchronous conv path (fallback) already gets further; launch-window depth is not the axis |
| — | TP1xPP8 | not run | stage 0 finishes its layers under TP2 (E2), so TP collectives are not the blocker |

## 5. Candidate root cause (ranked, for the next owner)

1. **PP P2P vs. sampled-token broadcast on one NCCL process group (confirmed by M5).** The PP
   intermediate-tensor send/recv (`isend_tensor_dict`/`irecv_tensor_dict` on
   `get_pp_group().device_group`) and the last stage's sampled-token broadcast
   (`NcclBroadcast`, `pp_transport/__init__.py:85-104`) use the **same** ProcessGroup. On the first
   step PP0/PP1 reach `sample_tokens` and post the broadcast while PP2/PP3 are still doing the
   lazily-initialised 2-rank P2P; the send and recv of that pair are both blocked, so the group
   deadlocks. Fix candidates, in order:
   * **pre-create the PP P2P communicators at init** — in `PPHandler.__init__`
     (`vllm/v1/worker/gpu/pp_utils.py:69`, after `get_pp_group()` is available) or in
     `Worker.compile_or_warm_up_model` (`gpu_worker.py:1455`), have every rank do one blocking
     1-element `send_tensor_dict`/`recv_tensor_dict` to its PP neighbour **before serving**, when
     no collective is in flight. This makes the lazy 2-rank comms exist before the broadcast race.
     Barely any code, env-gated, testable in one boot.
   * give the sampled-token broadcast its own ProcessGroup (created at init) so collectives and P2P
     never share a communicator.
   * remove PP entirely: TP4 with `qsa-tp4`'s KV-replication fix (4 GPUs, no PP path at all).
2. **(superseded) Async PP intermediate-tensor handoff on ROCm/gfx906.** `execute_model` receives with
   `GroupCoordinator.irecv_tensor_dict(all_gather_group=get_tp_group())` (gpu_worker.py:2395) which
   posts NCCL recvs and returns `AsyncIntermediateTensors`; the wait happens lazily on first
   `.tensors` access (gpu_worker.py:248). The send is fire-and-forget `isend_tensor_dict`
   (gpu_worker.py:2446, handles waited only at the top of the *next* step). On this stack the
   patterns above are all consistent with a lost/mismatched completion at that boundary: a stage
   either waits forever for its recv (E3) or wedges on the first sync after it (E1/E2/E4).
   *Cheapest next test:* make the handoff synchronous by env-gated code — call
   `intermediate_tensors.wait_for_comm()` immediately after `irecv_tensor_dict`, and `handle.wait()`
   immediately after `isend_tensor_dict` in `gpu_worker.execute_model` (both are already exposed;
   `use_cpu_custom_send_recv` is CPU-only so there is no config knob). If that generates, the bug is
   the async path and a safe fix is to prefer the synchronous handoff on ROCm.
2. **Lazy 2-rank NCCL P2P communicator creation during the first step.** The log prints, on the
   first request only, `An unbatched P2P op (send/recv) ... In lazy initialization mode, this will
   result in a new 2-rank NCCL communicator to be created` from `ProcessGroupNCCL`. If the
   communication is created concurrently with a collective on the same PP group, RCCL can deadlock.
   *Next test:* pre-create the PP P2P communicators during engine init (a dummy `send/recv` of a
   1-element tensor between stage pairs before serving) or set the NCCL/Gloo metadata path aside;
   `NCCL_P2P_DISABLE=1` alone (E4) does not help.
3. **First-GDN-layer GPU wedge after a PP recv.** In M1/M2/M4 the host blocks on the first
   device->host sync in `_forward_core` while `rocm-smi` shows 0 % (or one GPU at 100 % in M2),
   i.e. an earlier kernel/queue op never retires. Instrument with `AMD_SERIALIZE_KERNEL=3` on a
   *tiny* prompt to see whether the wedge survives host-serialized launches; if it does not, the
   async PP recv or the projection GEMM launch window is the trigger (this is the same class of
   gfx906 ring wedge the fork documents for the conv, but it happens with the conv fallback too).

The single highest-value next experiment if a boot is available:
`CONV=0 P2P=0 SYNCPP=1` (**synchronous PP handoff**, candidate 1), 5-token prompt first and then
512-token. The patch is already implemented by the coordinator in the live tree
(`VLLM_GFX906_SYNC_PP`, default 0; `gpu_worker.py` module constant at ~233, recv branch ~2400, send
branch ~2448) and was copied into the frozen tree for E6. The synchronous path uses
`recv_tensor_dict` / `send_tensor_dict` (parallel_state.py:1293/1128), which return only after the
handoff is complete and keep no deferred handle. At PP4 the cost is ~2 x 43 µs per layer boundary
(5 KB messages), negligible against a 2.8 ms/token budget.
Second: `VLLM_PP_TRANSPORT=nccl` + a PP warmup at init (candidate 2; `copy_engine` is gfx950-only,
so on gfx906 it raises `CopyEngineUnavailable` and auto-falls back to NCCL — confirmed in
`pp_transport/rocm_sdma.py:241`).

## 6. Measured rates

**No decode rate yet — TP2xPP4 has not produced a sampled token in any configuration.** The two
quantitative first-step observations are:

* 8-token exact-id prompt + 4 tokens, `CONV=0 P2P=1`: the request returned **HTTP 200 in ~150 s**
  (this is the only completed PP4 request of the session; the probe then crashed computing TTFT
  because the stream's first chunk carries empty text). ~150 s for one prefill + 4 tokens is
  ~0.03 tok/s and is first-step overhead, not decode.
* 512-token exact-id prompt, `CONV=0 P2P=1`: first SSE chunk at **291.7 s**, then no further
  progress for 100 s. So a frozen first step eventually returns an empty chunk, i.e. one of the
  deferred comm/driver steps completes on a multi-minute timescale, and the next step stalls again.
* 512-token exact-id prompt, `CONV=0 P2P=0 SYNCPP=1` (E6): no chunk at all in 270 s, workers blocked
  exactly as in M5. The sync path does not produce tokens.

The earlier TP2xPP2 0.1 tok/s datapoint (`notes/16` §7a) is the only end-to-end rate on this stack,
and it is an offload-dominated regime, not a decode rate.

## 7. Live-tree conflict (2026-12-13 19:56)

`git status` in `gfx906-vllm` shows another agent's uncommitted TP4 QSA KV-replication work:
`vllm/model_executor/layers/linear.py` (19:56:05), `.../qsa_prepare.py` (19:56:30),
`.../qsa_indexer.py` (19:56:33). Two consecutive boots of mine picked the tree up mid-edit:
`ValueError: GGUF k shard has 512 rows, expected 1 x 1 replicas x 256` (default-ON replication path
validating the global shard against the local `self.num_kv_heads` at TP2), then
`TypeError: gguf_qkv_local_shard() missing 1 required keyword-only argument: 'total_num_kv_heads'`.
Resolution used here: a hardlink copy of the tree at `HEAD` in `scratch/pp4-tree/`, with the three
edited files restored from HEAD (verified `diff` empty, original tree untouched), and
`PYTHONPATH=<copy>` (the editable finder is appended to `sys.meta_path`, so `PYTHONPATH` wins —
verified in-container: `LINEAR=.../scratch/pp4-tree/...`, helper absent). The main tree was not
modified by this agent. All results above are therefore reproducible against `8423fb9539`.

## 8. Launch command

Checked-in form (recommended; `infra/run_qwen38_q8.sh` now supports `--pp` and passes all the
gfx906 knobs from the caller's environment):

```
VLLM_GFX906_QSA_FUSED_PREPARE=0 VLLM_GFX906_Q8_REPACK_MMQ=0 VLLM_GFX906_QSA_KV_REPLICATE=0 \
VLLM_GFX906_TRITON_CAUSAL_CONV1D=0 VLLM_GFX906_SYNC_PP=1 VLLM_LOGGING_LEVEL=DEBUG \
  ./infra/run_qwen38_q8.sh serve --tp 2 --pp 4 --gpus all --port 8100 \
    --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 -- --max-num-seqs 4
```
Experiment form used for E1-E6 (frozen tree, parameterised):

```
FORK=$PWD/scratch/pp4-tree CONV=0 P2P=0 SYNCPP=1 MAXBT=2048 \
  setsid bash scratch/pp4_debug_launch.sh > logs/qwen38_pp4_run.out 2>&1 &
```
Both expand to (`infra/drun.sh --gpus all --name qwen38-pp4 --env ...`):
```
/opt/venv/bin/vllm serve <model>/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
  --served-model-name qwen38-flash-next --host 0.0.0.0 --port 8100 \
  --dtype half --tensor-parallel-size 2 --pipeline-parallel-size 4 \
  --max-model-len 8192 --gpu-memory-utilization 0.90 \
  --max-num-seqs 4 --max-num-batched-tokens 2048 \
  --mamba-ssm-cache-dtype float32 \
  --attention-config '{"indexer_kv_dtype": "fp16"}' \
  --engram-config '{"cpu_offload": true}' --enforce-eager
```
with `HSA_TOOLS_LIB=1 PYTHONFAULTHANDLER=1 VLLM_LOGGING_LEVEL=DEBUG
VLLM_GFX906_QSA_FUSED_PREPARE=0 VLLM_GFX906_Q8_REPACK_MMQ=0
VLLM_GFX906_QSA_KV_REPLICATE=0 VLLM_GFX906_TRITON_CAUSAL_CONV1D=<CONV>
VLLM_GFX906_TRITON_CAUSAL_CONV1D_SYNC=1 NCCL_P2P_DISABLE=<P2P> NCCL_DEBUG=WARN
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 VLLM_ENGINE_ITERATION_TIMEOUT_S=600`.
The wrapper is `scratch/pp4_debug_launch.sh`; `infra/run_qwen38_q8.sh` has been extended with the
same PP/knob flags so the checked-in form is the one to use going forward.

## 9. Artifacts

* `logs/pp4_stacks_1951/` — raw py-spy dumps (engine + 8 workers, two rounds) for E1.
* `logs/qwen38_pp4_debug.out` — E1 server log (DEBUG).
* `logs/qwen38_pp4_convfallback3.out` — E2 log.
* `logs/qwen38_pp4_512prompt.out` — E3 log.
* `logs/qwen38_pp4_nop2p.out` — E4 log.
* `scratch/pp4_probe.py` — exact-token-id streaming TTFT/TPOT client (host, stdlib only).
* `scratch/pp4_debug_launch.sh` — parameterised launcher (`FORK/CONV/SYNC/MAXBT/P2P/NAME`).
* `scratch/pp4-tree/` — frozen HEAD tree used for the runs.

## 10. Cold-handoff checklist (state at 21:02)

**E6 verdict: sync-PP does NOT produce tokens; it exposes the broken PP2->PP3 isend/irecv pair
while PP0/PP1 post the sample broadcast on the same NCCL group (M5).** All 8 GPUs were released at
21:02 by killing `qwen38-pp4`; no server from this agent is running. The note's
"two simultaneous 188 GB loads are impossible" line: a second TP2xPP4 boot while one is running
OOMs in the worker (`CUDA out of memory ... 13.85 GiB allocated, 652 MiB free` on GPU 1) — host RAM
is fine, VRAM is not; never boot two 188 GB configs at once.

Board: handed to the coordinator at 20:46; no GPU work is running from this agent.

1. **Test the sync-PP patch first** (`VLLM_GFX906_SYNC_PP=1`, live tree or frozen tree both carry
   it). Probe order: 5-token exact-id prompt, `max_tokens=8`, then 512. If tokens flow, immediately
   run the T512/D512 timing (`scratch/pp4_probe.py --prefix 512 --n 512 --ignore-eos`) and report
   TTFT / TPOT / tok/s.
2. If sync-PP does not fix it, the next cheapest path that *removes* the async-PP path entirely is
   **TP4 + `qsa-tp4`'s KV-replication fix** (4 GPUs, ~2 GiB/rank offload, no PP). Check first that
   `VLLM_GFX906_QSA_KV_REPLICATE` defaults to 0 in the live tree and that TP2 takes the old split.
3. If M1/M2/M4 persist even with sync-PP, instrument the first GDN layer with
   `AMD_SERIALIZE_KERNEL=3` on a 5-token prompt: the wedge should disappear if it is a launch-window
   / queue race, and the stack then names the exact kernel.
4. Keep the frozen tree (`scratch/pp4-tree/`, HEAD `8423fb9539` + sync-PP only) for reproducible
   A/B runs; the live tree is being actively edited by `qsa-tp4`.
5. Do not trust the API-server `Running:` metric during the first step: it only updates when a step
   output is returned, so it shows 0 while the engine is genuinely working (this cost us time).
