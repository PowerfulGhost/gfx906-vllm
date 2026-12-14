# 30 — Cudagraph A/B at TP8: plan, mechanism, risks (results appended when the board is free)

Status: **planned, not started** — `matrix2` owns the board (baseline matrix + 4 A/B arms,
frozen config `--max-model-len 262144 --max-num-seqs 8 --max-num-batched-tokens 4096`).
This note is the plan and the code-level risk survey; §6 is the results placeholder.
Owner: agent `tp8-trace`. Date: 2026-12-14 08:20 (Asia/Shanghai). Tree `gfx906-opt` @
`2bcc79abd6` (pynccl skipped by default on gfx906).

## 1. Where we are

With the pynccl call path gone (`notes/27` §0.1, `notes/26` §10), TP8 serves:
**TTFT 1.42-1.59 s at 512 ids, 10.65-10.76 tok/s decode, median inter-token gap 90-91 ms**
(512 ids x 64 out; the 128 ids x 64 arm is TTFT 2.05 s / 8.98 tok/s, gap 90.2 ms).
The weight floor per rank per token is ~0.5 GB (dense shard + 10/512 of the experts),
~0.6 ms at the 800 GB/s roof, so decode is ~150x above its roofline.

### 1.1 Matrix baseline on the fix (measured by `matrix2`, 2026-12-14 08:15-08:50)

| metric | value |
|---|---|
| S1 512 ids / 256 out: TTFT | **492.9 ms** |
| S1 TPOT (median inter-token) | **77.6 ms** |
| S1 decode | **12.93 tok/s** |
| S1 prefill | **1039 t/s** (1.21x llama.cpp pp512) |
| TPOT at 512 / 32k / 131k depth | **77.6 / 82.0 / 81.8 ms** — depth-flat |

The depth-flatness is the key fact: the long-context indexer is not a factor and the whole
remaining decode gap is the **context-independent per-token path** (~2000 launches +
96 all-reduces per step). This is exactly what a decode cudagraph targets.

## 2. Hypothesis: the 90 ms/token is launch overhead, and graphs are the native fix

Two terms can explain it:

| term | arithmetic | share |
|---|---|---|
| kernel launches | ~2000 launches/step x 10-40 us = **20-80 ms** | dominant |
| collectives | 96 all-reduces/step x ~68 us (measured 0.060 ms @5 KB + latency) = **~6.5 ms** | minor |

CUDA/HIP graphs replay a whole captured forward as one launch. If launches dominate,
decode should drop from ~90 ms to tens of ms, i.e. past llama.cpp's 46 tok/s on this box
(llama.cpp: tg128 46.2 tok/s, `notes/21`).

**Why the earlier attempt failed is now understood and is not a graph problem.** The
2026-12-14 07:2x arm (`logs/tp8trace-cg.out`) spent 19 s in Dynamo + **111 s** compiling
the backbone, then the *profile-run warmup* paid the 13 s/segment pynccl stall
(`Initial profiling/warmup run took 1369 s`) and the subsequent capture sat at
`Capturing CUDA graphs (PIECEWISE): 0/2` for 11 min. With pynccl fixed the warmup is
~35 s, so capture should take seconds. (The same arm also failed to *initialize* with
`VLLM_GFX906_WEDGE_TRACE=1`: `time.monotonic()` is untraceable by Dynamo. The cudagraph
arms below run `WT=0`.)

## 3. The model is already written for capture — survey with evidence

This changes the risk picture the lead sketched (§5): the AMD path has no PLE side stream.

| concern | what the code actually does |
|---|---|
| **PLE side stream** | **NVIDIA-only.** `common/ngram_embedding.py:1017 start_prefetch` allocates `_prefetch_stream` and does fork/join (`wait_stream`); it raises if the buffer is first allocated during capture (`ngram_embedding.py:1030-1033`). The **AMD** PLE (`amd/ple_layer.py:755`) has no `start_prefetch`, no secondary stream and no capture guard — it calls `ple_embedding(...)` then custom ops. |
| **PLE lookup / short conv** | `amd/ple_layer.py:787`: "The short-conv op is a piecewise-graph splitting op: state routing reads runtime request metadata." The n-gram id hashing (`qwen4_exp_amd_ple_ngram_ids`) and the PLE lookups run **outside Inductor's FX graph** via `get_forward_context().no_compile_layers` (`ple_layer.py:820,844,861`), so under PIECEWISE they are eager segments, not captured host logic. |
| **HC fast path** | `amd/hyperconnection.py:410-418`: `qwen4exp_hc_mix` is enabled when not capturing **or** when `get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL` — i.e. the model explicitly supports FULL capture. |
| **QSA** | `amd/qsa.py:122`: buffers are sized from `max_cudagraph_capture_size`; `qsa.py:900`: the fused decode path is skipped while capturing (`not is_current_stream_capturing()`), so the generic path is captured. |
| **mamba/GDN state** | `amd/model_state.py:36 fullgraph_capture_context`: for `FULL_DECODE_ONLY` with the GGUF expert cache + expert graph it enters `capture_decode()`; with zero offload it is a `nullcontext`. GDN state lives in persistent buffers (mutated in place), which is replay-safe. `resize_forward_buffers` reallocates QSA buffers before capture. |
| **expert graph** | `gguf_moe_staging.py:82 use_gfx906_gguf_expert_graph` requires `CompilationMode.NONE` + `cudagraph_mode in (FULL, FULL_DECODE_ONLY)` — the fork already has a compile-free FULL-graph path for the expert cache; zero-offload does not use it, but it proves the mode combination is supported here. |

**New #1 risk: RCCL all-reduce capture.** With pynccl skipped, every decode step has ~96
`torch.distributed.all_reduce` calls on the TP group (RCCL 2.30.4). vLLM captures NCCL
collectives on NVIDIA routinely; RCCL capture on gfx906 in a HIP graph is the thing that
must be proven. If it hangs or raises, graphs are blocked at TP8 until pynccl's root cause
is fixed (pynccl exists partly to make collectives capturable) — record that as the
outcome, do not paper over it.

## 4. Arms and exact commands (one boot at a time; wait for matrix2's release)

Baseline (already measured, same family): eager, `Using []`, TTFT 1.42-1.59 s,
median gap 90-91 ms at 512 x 64. The A/B uses **512 ids x 128 out** to average the gap.

**Arm A — the lead's exact arm: default compile + cudagraphs.**
```bash
# frozen config, only --enforce-eager dropped
MODE=real NAME=cg-a EAGER=0 WT=0 UNMAP=1 HSATOOLS=0 \
  MAXLEN=262144 MAXB=4096 MAXSEQS=8 EXEC_TIMEOUT=5400 \
  ./scratch/tp8trace_serve.sh
# then: python3 scratch/tp8pad_client.py http://127.0.0.1:8100 128 512 3600
```
Record from the log: `Using [] all-reduce backends`, `Compiling a graph … takes`, the
resolved `compilation_config` line (`cudagraph_mode`, `cudagraph_capture_sizes`,
`max_cudagraph_capture_size`, `decode_cudagraph_capture_request_sizes`), `Initial
profiling/warmup run took`, `Capturing CUDA graphs (PIECEWISE|FULL): …/…`, `GPU KV cache
size`, and `Model loading took`.

**Arm B (fallback / diagnostic) — graphs without compile.**
```bash
MODE=real NAME=cg-b EAGER=0 WT=0 UNMAP=1 HSATOOLS=0 \
  MAXLEN=262144 MAXB=4096 MAXSEQS=8 EXEC_TIMEOUT=5400 \
  EXTRA_ARGS='-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]' \
  ./scratch/tp8trace_serve.sh      # EXTRA_ARGS support is now in the launcher
```
No Inductor (no 111 s compile), capture only the decode forward. This isolates "launch
overhead" from "compile" and is the mode the fork's own expert-graph path targets.

**Arm C (only if capture fails inside the PLE/HC/QSA region)**: run the same arm with
`-cc.cudagraph_mode=PIECEWISE` (skip FULL decode capture; piecewise graphs still collapse
the per-layer launches), and/or add a worktree guard that serialises the failing op on the
current stream during capture. Any code change goes in `scratch/wt-cg` with the built
`.so`s symlinked, default-off, and is reported before use.

## 5. Risks, ranked, and what each looks like

| # | risk | signature | mitigation / decision |
|---|---|---|---|
| 1 | **RCCL collective capture** (new, replaces the PLE worry) | capture of the FULL decode graph raises/hangs at the first all-reduce; `Capturing CUDA graphs: 0/1` stuck | stop, report; graphs blocked at TP8 until pynccl root cause. Do **not** silently re-enable pynccl (13 s/call). |
| 2 | **Host-side code inside the captured region** (anything that allocates, `.item()`, `time.monotonic`, dynamic shapes, `no_compile_layers` lookups) | RuntimeError mentioning "operation not permitted when stream is capturing", "cannot capture", or a Python exception during `Capturing CUDA graphs` | run `WT=0` (already); if it is a specific op, add a capture guard (serial path) in the worktree; or use PIECEWISE so the op stays eager. |
| 3 | **Compile** (torch.compile / Dynamo / Inductor) | Dynamo cannot trace X; Inductor compile > 10 min; graph-break storm | Arm B (`-cc.mode=none`) is the compile-free fallback; the compile cache from 07:2x (`~/.cache/vllm/torch_compile_cache/7f176a6633`) may help Arm A. |
| 4 | **Capture memory** (graph pool + 20.27 GiB weights in 32 GB) | OOM during capture, `Free device memory` low | capture sizes {1,2,4,8}; reduce `-cc.cudagraph_capture_sizes` to `[1,2]` or `[1]`; KV budget is already 292,249 tokens at 2048 (142.70x), so there is headroom, but 262144-token KV changes that — record the KV line per arm. |
| 5 | **Decode-path correctness under replay** (state buffers, PLE host table) | wrong text/logprobs after the first replay | run 512 ids x 128 out greedy twice; compare text between arm and baseline for the first tokens; a correctness break is a stop-the-line. |
| 6 | **Compile + eager mix** (`enforce_eager=False` changes op priorities: `rms_norm=['native']` etc.) | different numerics vs eager | record `IrOpPriorityConfig` in the log; compare greedy text, not just tok/s. |

Not a risk (already measured): the old 13 s warmup — pynccl is skipped; `WT=1` Dynamo
failure — arms run `WT=0`.

## 6. Measurement and acceptance

Per arm, one 512-id request with `max_tokens=128`, greedy, `ignore_eos`, streaming; record
TTFT, median/min/max inter-token gap, tok/s, text, and the boot's capture lines.

| outcome | reading |
|---|---|
| median gap **< 45 ms** (>22 tok/s) | launch overhead is the dominant term; graphs are the fix — tune capture sizes and consider Arm B for production (no compile) |
| median gap **< 20 ms** (>50 tok/s) | beats llama.cpp's 46 tok/s on this box — the next milestone |
| median gap **unchanged ~90 ms** | launches are not the cost; the 90 ms is in the collectives/kernels themselves (put the 96 ARs under the microscope next: `VLLM_GFX906_AR_PROBE=1` gives host/device per call) |
| capture fails | record exactly where (which phase, which op) — that is the deliverable of this note |

## 6b. Parser check (done offline, CPU-only)

`CompilationConfig(mode='none', cudagraph_mode='FULL_DECODE_ONLY',
cudagraph_capture_sizes=[1,2,4,8])` coerces correctly (`mode=NONE`,
`cudagraph_mode=FULL_DECODE_ONLY`, `decode_mode=FULL`), so the `-cc.*` shorthand in Arm B
is valid. The resolved `max_cudagraph_capture_size` / `decode_cudagraph_capture_request_sizes`
are set during engine arg processing — **read them from the boot's `compilation_config`
line**, do not assume.

## 7. Coordination

- Do **not** boot while `matrix2` owns the board; wait for their "matrix done" message.
- One TP8 load at a time; `docker rm -f` the previous container and confirm `rocm-smi`
  drops to 0 % before the next boot.
- Boots are ~4-5 min now (load 20.27 GiB ~2 min + forward ~35 s); no `drop_caches` needed
  any more, and it must not be used as a variable.
- The launcher is `scratch/tp8trace_serve.sh`; it needs one small addition for Arm B
  (`EXTRA_ARGS` appended to the vLLM argv) before that arm can run.
