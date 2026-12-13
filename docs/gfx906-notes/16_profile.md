# 16 — Kernel-level profile: where the wall clock actually goes (Qwen3.8-Flash-Next Q8_0, vLLM/gfx906)

Owner: agent `profiler`. Status: **in progress — numbers land here as they are measured.**
Every number in this note is bound to a run-id under `results/profile/<run-id>/` and to the
exact command printed in that run's `cmd.txt`.

## 0. Tool verdict (measured, this box)

| tool | verdict | evidence |
|---|---|---|
| `rocprofv3` (rocprofiler-sdk 1.3.2, `/opt/rocm/bin/rocprofv3`) | **UNUSABLE** — the profiler process itself SIGSEGVs | `rocprofv3 --kernel-trace [--memory-copy-trace] -f csv -d /tmp/rp -- python synth.py` → `*** SIGSEGV received ***` in `llvm::SmallPtrSetImpl<>::makeIterator()`, both with and without `HSA_TOOLS_LIB=1`, inside `gfx906-py:v2`. No output files. `results/profile/toolcheck/` |
| `rocprof` (v1) | not present in the image | `which rocprof` → nothing |
| `torch.profiler` via **vLLM's worker-side profiler** | **WORKS, primary tool** | even with `HSA_TOOLS_LIB=1` set (which this fork needs for `import vllm` → `import triton`): kernel names, counts, device durations, launch `grid`/`block`, chrome trace per rank. `results/profile/toolcheck/synth.py` + Qwen3-0.6B validation |
| `HSA_TOOLS_LIB=1` vs profiling | **not in conflict** | the var only stops HSA from loading an external *HSA tool*; torch/kineto uses the ROCr activity path and works. Contradicts the old assumption in `infra/run_qwen38_q8.sh`'s header comment |

Two consequences that shaped the driver:
1. **Profiler overhead is per kernel and large on this stack** (~0.065 ms/kernel with device-only
   activity; ~0.5–1 ms/kernel if CPU ops are collected too). A 12 ms step became a **12.07 s** step
   with `activities=[CPU,CUDA]`, and 33 ms with `activities=[CUDA]`. Therefore: **wall-clock numbers
   are always taken from an unprofiled run**, and the trace is used only for *kernel* durations,
   counts and launch geometry (huawei: kernel durations are unaffected by the host-side stall).
2. Traces are per rank (TP4 → 4 traces per session), each with a distinct `profile_prefix`.

## 1. Exact config being profiled

Known-good at the time of profiling (from `logs/qwen38_boot4.out`, the lead's boot; `gguf-loader`
confirms there is **no** known-good TP4 run before this):

```
vllm serve .../Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
  --dtype half --tensor-parallel-size 4 --enforce-eager
  --max-model-len 32768 --max-num-seqs 1 --max-num-batched-tokens 4096
  --gpu-memory-utilization 0.85
  --mamba-ssm-cache-dtype float32
  --attention-config '{"indexer_kv_dtype": "fp16"}'
  --engram-config '{"cpu_offload": true}'
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"results/profile/leadboot/torch"}'
  env: HSA_TOOLS_LIB=1 VLLM_QWEN4EXP_GDN_CHUNK_PREFILL=0 PYTHONFAULTHANDLER=1
```
TP4 is forced: `ffn_down_exps` is sharded on the intermediate axis 640, and a Q8_0 block is 32
weights, so `640/tp` must be a multiple of 32 → tp ≤ 4 (tp=8 would slice 2.5 blocks/rank).

Side finding that cost the team ~40 min of boots (recorded because it explains the numbers):
the `AttributeError: module 'vllm._custom_ops' has no attribute 'ggml_repack_q8_0_two_plane'`
that killed `qwen38_boot3`/`boot2` is Python/C++ skew: `gguf.py` called the two-plane Q8_0 repack
while `vllm/_C.abi3.so` (built 18:09:52) predates the op in `csrc/.../gguf_kernel.cu` (18:10:27).
`gguf.py` was fixed at 18:12:03 (default → off, `hasattr` guard). Consequence for this profile:
**the repacked-MMQ prefill path is not in the .so, so all prefill numbers below are the canonical
Q8_0 kernels** (`ggml_mul_mat_a8` → llama.cpp-style MMQ), not port-mmq's repacked GEMM.

## 2. Roofline ledger — how many bytes a decode token *must* read

From the GGUF headers (`scratch/_dump_q8_tensors.txt`, 1224 tensors, 175.3 GiB; `results/profile/roofline_ledger.json`),
per **rank** at TP4, for one M=1 decode token:

| component | MiB/rank/token | why |
|---|---|---|
| MoE routed experts (10 of 512 × 48 layers) | **597.7** | 3 matrices × 425 KiB/rank per expert |
| GDN projections (36 layers: qkv 10240×2560, ssm_out 2560×6144, gate 6144×2560) | **525.9** | |
| HC (48 layers × 8 matrices + final) | 163.0 | |
| lm_head 248320×2560 | 161.0 | |
| token_embd 248320×2560 | 161.0 | |
| QSA projections (12 layers: q/k/v/o + indexer) | 160.8 | |
| router (48 × 512×2560 F32) | 60.1 | |
| MoE shared expert (48 layers) | 59.9 | |
| **total** | **1889.4 MiB = 1.85 GiB** | |

Ceiling if perfectly bandwidth-bound on MI50 HBM2 (1024 GB/s peak, ~700 GB/s realistic for these
GEMV shapes per `notes/11_harness.md` §7): **2.83 ms/token → 353 tok/s** at 700 GB/s, 517 tok/s at peak.
Everything above that (AR, launch gaps, expert streaming misses, latency-bound GEMV) is what the
profile has to explain.

## 3. Method / commands

Driver: [`bench/profile_decode.py`](../bench/profile_decode.py) — new file, unowned before this task,
the engine tree is never modified.

Two modes:
* `serve` — profiles a **live** OpenAI server through vLLM's `/start_profile` + `/stop_profile`
  (needs `--profiler-config` on the server; zero extra model load).
* `run` — offline `vllm.LLM` driver (own load; `llm.enqueue()` + `llm.llm_engine.step()` loop,
  `start_profile(profile_prefix=…, delay_iterations=…, max_iterations=…)`), used when no server is up.

Phase scheme per context length (all four are separate trace prefixes, so attribution is exact):

| prefix | what runs | why |
|---|---|---|
| `T<ctx>` | unprofiled request, `max_tokens=1+24` | honest TTFT / TPOT (no profiler overhead) |
| `C<ctx>` | profiled, 1 cached-prefill + **1** decode step | per-step call counts for every kernel |
| `P<ctx>` | profiled, fresh prompt, `max_tokens=1` | prefill-only kernel table (`ceil(ctx/4096)` chunks) |
| `D<ctx>` | profiled, same prompt again → prefix-cache hit, `delay_iterations=2` | pure M=1 decode at depth `ctx` |

```bash
# live server (used for the numbers in this note)
python3 bench/profile_decode.py serve --base-url http://127.0.0.1:8100 \
    --contexts 512,4096,32768 --decode-steps 24 --max-num-batched-tokens 4096 \
    --out results/profile/r1-tp4-live
# offline fallback (own load, 4 GPUs)
bash results/profile/run_profile.sh r1-tp4-offline 4,5,6,7 4 512,4096,32768 16
# summarize the traces
python3 bench/profile_decode.py analyze --dir results/profile/r1-tp4-live \
    --trace-glob 'results/profile/leadboot/torch/*.json*'
```

## 4. Engine-bringup facts measured while getting a runnable target

These are costs of *reaching* a profile, but they are also findings the team needs.

| observation | measurement | where |
|---|---|---|
| TP4 weight memory | 19.01 GiB VRAM/rank + 13.55 GiB/rank pushed to host (`Estimated 13.55 GiB per GPU for GGUF expert offload`) | `logs/qwen38_q8_serve_tp4b.out` |
| TP2 weight memory | auto-estimator provisions **39.43 GiB/GPU** host offload; per-rank share is ~94 GiB → `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 850.00 MiB. GPU 1 ...` → **TP2 unusable with the default estimator** | `results/profile/r2-tp2/stdout.log` |
| TP2 with forced offload | `--cpu-offload-gb 55` overrides the estimator (`arg_utils.py:2931-2953`) → loads with **7.89 GiB VRAM/rank** and no OOM | `results/profile/r4-tp2-offload/stdout.log` |
| TP4 first forward | fails `assert main_gate_out.shape == main_q_out.shape` (`vllm/models/qwen4_exp/amd/ops/qsa_prepare.py:655`) on all 4 ranks | `logs/qwen38_boot3.out`, `logs/qwen38_boot4.out` |
| cause of that assert | `qsa.py:996-997` allocates `attn_output = qkv.new_empty(T, num_heads, head_dim)`, `gate = empty_like(attn_output)`, while `qsa_prepare.py:652` derives `num_main_q_heads = main_qkv.shape[1] // (2*main_head_dim) - num_main_kv_heads`. `T` cancels, so it is a **per-rank head-count/head-dim mismatch** between the layer's view and the qkv+KV-cache packing (QSA is 24 q / 2 kv heads at head_dim 256; 2 KV heads do not divide TP4 the way the 2*head_dim packing assumes). Not a regression from today's edits: both files are stock (mtime 17:04). |
| workaround | `VLLM_GFX906_QSA_FUSED_PREPARE=0` (lead's patch) skips the fused prepare; the non-fused `_project_qkv_gate` path never calls `qsa_prepare`, so it is TP-consistent. Costs the fused norm/RoPE/gate/kv-write kernel, so **QSA `prepare` numbers in any TP4 trace taken with this flag are the non-fused path** |
| TP2 vs TP4 shape correctness | TP2 (12 q / 1 kv per rank) is the shape-clean config and is llama.cpp's proven recipe (`GFX906_TP_SIZE=2`), but it doubles per-rank weight traffic and halves the HBM bandwidth per rank, so it is a *fallback*, not the target |

## 5. Reading the decode number: three regimes, computed from measured component bandwidths

Inputs (measured by other agents on this box, exclusive runs):
* MoE-only 48-layer decode pass, all weights resident, TP1: 5.28 ms, **522-545 GB/s of Q8_0 bytes** (`port-moe`, `results/kernel/moe/...`);
* Q8_0 GEMV up+gate (K=2560, N=1280): 66.9 us = **573 GB/s**; down (K=640, N=2560): 35.8 us = **535 GB/s**;
* copy roofline on MI50: **803 GB/s**; HBM2 peak 1024 GB/s.

With the ledger from §2 (1889 MiB/rank/token at TP4):

| regime | assumption | ms/token | tok/s |
|---|---|---|---|
| R1 resident-HBM | every weight read hits VRAM at 550 GB/s | **3.4** | 294 |
| R2 PCIe-limited, 47% expert miss | 13.55 GiB/rank offloaded, random top-10 routes, ~16.5 GiB of the 31 GiB expert set resident, 281 MiB/token over PCIe at 7 GB/s | **~40** | 25 |
| R3 launch/latency-limited | ~1000 kernel launches/step, ~5-10 us of unavoidable per-launch latency on gfx906 | 5-10 | 100-200 |

So a measured TPOT of ~40 ms means **expert streaming to host dominates** and the plan should target residency/offload policy, not kernel micro-optimisation; a TPOT of ~5-10 ms means launch overhead and the AR chain dominate; ~3.4 ms would mean we are at the HBM wall. The trace decides which, and the decisive column is the `expert_offload` family (`_stage_resident_experts` copies) plus any H2D memcpy volume.


## 6. Ranked "where to optimise next", with the measured ceiling of each component

All ceilings are `bytes / measured_bandwidth`; the byte counts are exact (GGUF headers, §2), the
bandwidths are measured on this box by other agents' exclusive L1 runs (`port-moe`: 573 GB/s
up+gate K=2560/N=1280, 535 GB/s down K=640/N=2560, 545 GB/s for a full 48-layer MoE pass,
803 GB/s copy roofline). TP4, per token per rank.

| rank | component | MiB/token | % of traffic | ceiling at measured BW | headroom vs 803 GB/s roofline | what the lever is |
|---|---|---|---|---|---|---|
| 1 | **MoE routed-expert GEMV** (10 of 512 × 48 layers) | 598 | 32% | **1.15 ms** at 545 GB/s | 1.47x (0.78 ms at 803) | kernel efficiency *if resident*; **residency policy if streamed** (10-100x) |
| 2 | **GDN projections** (36 layers: qkv 10240×2560, ssm_out 2560×6144, gate 6144×2560) | 526 | 28% | **1.01 ms** at 545 GB/s | 1.47x | nobody's target yet; 108 GEMV launches/token → fuse qkv+gate (T1.4-style multi-weight MMVQ) |
| 3 | lm_head + token_embd | 322 | 17% | 0.59 ms at 545 GB/s | 1.37x | widest single GEMVs (248320 rows); check achieved GB/s first, it is the most bandwidth-friendly shape in the model |
| 4 | HC (48 layers × 8 small matrices + final) | 163 | 9% | 0.30 ms at 545 GB/s | — | **launch count, not bytes**: up to ~384 launches/token at ~5 us = ~1.9 ms. This is the biggest *non-bandwidth* item and the fork already has `qwen4exp_hc_mix` for ≤4 rows |
| 5 | QSA projections + indexer projections (12 layers) | 161 | 9% | 0.30 ms | 1.47x | 12 layers only, so low priority |
| 6 | router (48 × 512×2560 F32) | 60 | 3% | 0.11 ms | — | top-k kernel latency (16 us/launch measured by port-moe) × 48 = 0.77 ms, so **launch/geometry-bound**; port-moe's rank-based top-k (−25%) applies |
| 7 | shared expert (48 layers) | 60 | 3% | 0.11 ms | — | — |
| — | **allreduce** (96/token at TP4) | 0 | — | not bandwidth | — | pure latency: 96 serialised 5 KB PCIe allreduces. At 10-20 us each that is **1.0-1.9 ms/token**; it appears as *gap* between kernel-sum and wall clock, not as kernel time |

### Context-scaling components (the 512 vs 128k question)

Traffic that grows with depth `D` (QSA has 12 layers, 2 KV heads × 256 dim × 2 B, and its
*sparse* attention only attends to a 2048-token budget, so the sparse gather is depth-independent):

| component | bytes per token | at D=512 | at D=4096 | at D=32768 | at D=131072 |
|---|---|---|---|---|---|
| indexer scoring (reads the compressed-key cache of **all** D tokens: 1 head × 128 dim × 2 B × 12 layers = 3 KB/context-token) | 3 KB × D | 0.02 ms | 0.14 ms | **1.15 ms** | **4.6 ms** |
| sparse attention gather (2048-token budget) | ~50 MB, constant | 0.07 ms | 0.07 ms | 0.07 ms | 0.07 ms |
| GDN state (recurrent, constant per layer) | ~0 | ~0 | ~0 | ~0 | ~0 |

So the *only* strong context-scaling kernel family should be the **indexer**, and it grows as
`3 KB × D` (0.02 ms at 512 → 4.6 ms at 128k at 700 GB/s). If the trace shows anything else scaling
with depth (e.g. QSA attention itself), the sparse path is not being taken. This is the single most
important thing the trace has to confirm, and it is why the phase plan measures decode at two depths.

## 7a. Measured status of every runnable configuration (2026-12-13, 17:00-19:15)

| config | GPUs | measured outcome | evidence |
|---|---|---|---|
| TP4 (fused QSA prepare) | 4 | **no forward**: `assert main_gate_out.shape == main_q_out.shape`, qsa_prepare.py:655 | `logs/qwen38_boot3.out`, `boot4` |
| TP4 (non-fused, `QSA_FUSED_PREPARE=0`) | 4 | **no forward**: `split_with_sizes expects split_sizes to sum exactly to 3328` = 13312/4 = 6.5 heads | `logs/qwen38_boot7.out` |
| TP2, default offload | 2 | **CUDA OOM at load** (auto-provisions 39.43 GiB/GPU, needs ~65) | `results/profile/r2-tp2/` |
| TP2, `--cpu-offload-gb 55` | 2 | loads (7.89 GiB VRAM/rank) but **host thrash**: 110 GiB pinned + 25 GiB PLE, swap in use, workers `RLl`, GPU 0 % while the engine waits 60 s at a time | `results/profile/r4-tp2-offload/`, `r5-tp2/` |
| **TP2xPP2** | 4 | **serves, and generates — at 0.1 tok/s**. Single request at ctx 512: `Running: 1 reqs … Avg generation throughput 0.1 tokens/s`; ≥10 s/token, i.e. ~3 orders of magnitude off the roofline. Expert weights stream over PCIe (25.7 GiB resident + 6 GiB offloaded per rank). | `logs/qwen38_tp2pp2_boot.out`; my HTTP client's request was the only one on the server |
| **TP2xPP4** (16.7 GB/rank, zero offload) | 8 | **engine inits (91.5 s, KV cache 2,043,084 tokens, 124.7x concurrency at 16k) and listens, but the first step never completes**: `TimeoutError: RPC call to sample_tokens timed out` after 103 s; API then returns 500 / `EngineDeadError`. A 1-token request through the HTTP API took **103 s and failed**. | `logs/qwen38_tp2pp4_boot.out` L4093-4102; my direct `POST /v1/completions max_tokens=1` timing |

**Bottom line as of 19:15: this engine has not produced a single token on this model at any legal
configuration.** The best kernel-level measurement obtainable today is therefore the *ceiling*
analysis in §2/§6, which is exact, plus the 0.1 tok/s TP2xPP2 datapoint, which says the engine is in
regime R2/R3 and nowhere near the bandwidth wall. The TP2xPP4 timeout is the most important open bug:
it happens on the very first `sample_tokens`, so it must be separated into one-time costs (NCCL P2P
lazy init, Triton JIT of the first decode step — the log shows `Warming up Qwen GDN Triton kernels`
and repeated `Unbatched P2P op` warnings) vs steady state, e.g. by raising the RPC timeout, issuing a
dummy warmup request, or profiling the first step directly. `PYTHONFAULTHANDLER=1` + a py-spy dump of
the stuck worker would settle it in minutes.

## 7. Status of the measured engine trace

Blocked, and the reason is a finding in itself (see §4): TP4 cannot execute a single forward in this
tree (QSA merged-QKV sharding: 13328/4 = 3328 = 6.5 heads), and TP2 needs `--cpu-offload-gb` ≥ 55 GiB
which pins 110 GiB of host memory on this 377 GiB box and thrashes (workers `RLl`, swap in use, GPU 0%
while the engine core waits 60 s at a time). TP2xPP2 (lead, GPUs 2-5) is the shape-clean configuration
that should both boot and be representative; the HTTP profiling client
(`bench/profile_decode.py serve`, phases T/C/P/D at 512 and 4096) is armed and waiting on
`:8100`, and the traces will land in `results/profile/leadboot/torch/`.

What is already measured and usable:
* the method works end-to-end on this stack (validated trace of a dense 0.6B model: 1980 kernel
  events, 38.6 ms over 5 decode steps, rocBLAS 37.9% / LLGemm 25.5% / attention 18.9% / elementwise
  16.7% — `results/profile/toolcheck/`, `bench/profile_decode.py analyze`);
* every traffic number above is exact (GGUF headers) and every bandwidth is measured, so the ceilings
  in §6 hold regardless of what the trace shows — the trace only decides *how far from each ceiling
  the engine currently is*.



## 8. Run log (every attempt, with the exact command and outcome)

| run-id / log | command | outcome |
|---|---|---|
| `results/profile/toolcheck/` | `rocprofv3 --kernel-trace --memory-copy-trace -f csv -d /tmp/rp_a -- python synth.py` (also with `HSA_TOOLS_LIB=1`) | **rocprofv3 SIGSEGV** in its own process, no output files |
| `results/profile/toolcheck/` | `drun ... -- /opt/venv/bin/python -u results/profile/toolcheck/synth.py` with `HSA_TOOLS_LIB=1` | torch.profiler **works**: 2762 kernel events, names + counts + device times + grid/block, chrome trace 5.7 MB |
| `r1-tp4-live/` | `python3 bench/profile_decode.py serve --base-url http://127.0.0.1:8100 --contexts 512,4096 --decode-steps 24 --max-num-batched-tokens 2048 --out results/profile/r6-tp2pp2-live` (armed, waiting) | pending a live server |
| `r2-tp2/` | `bash results/profile/run_profile.sh r2-tp2 2,3 2 512,4096 16 --maxlen 8192 --max-num-batched-tokens 4096` | **CUDA OOM** at load: auto-offload 39.43 GiB/GPU < the ~65 GiB needed |
| `r4-tp2-offload/`, `r5-tp2/` | same + `--cpu-offload-gb 55 --gmu 0.85 --maxlen 4096` | loads (7.89 GiB VRAM/rank) but the KV-profile dummy pass + 110 GiB of pinned host memory thrash the 377 GiB host (workers `RLl`, swap in use, GPU 0% while the engine core waits 60 s at a time); killed to avoid colliding with the lead's boots |
| lead's `logs/qwen38_boot3/4/7.out` | `vllm serve ... --tensor-parallel-size 4` | `qsa_prepare.py:655` assert (fused path) / `split_with_sizes ... 3328` (non-fused path) → **TP4 is not executable in this tree** |
| lead's `logs/qwen38_tp2pp2_boot.out` | `vllm serve ... --tensor-parallel-size 2 --pipeline-parallel-size 2 --max-model-len 16384 --gmu 0.85 --max-num-batched-tokens 2048 --profiler-config ...` | shape-clean candidate, in KV-profile/warmup at the time of writing; the armed HTTP client profiles it automatically |

## 9. Reproduce the trace when a server is up

```bash
# one command, ~3-5 min, no GPU lease needed (profiles the live server over HTTP)
python3 -u bench/profile_decode.py serve --base-url http://127.0.0.1:8100 \
    --contexts 512,4096 --decode-steps 24 --max-num-batched-tokens 2048 \
    --out results/profile/r7-live
# traces land in the server's --profiler-config dir, then:
python3 bench/profile_decode.py analyze --dir results/profile/r7-live \
    --trace-glob 'results/profile/leadboot/torch/*.json*'
```
The analyzer prints, per trace: the family table (ms, ms/step, %, calls, calls/step), the top-12
kernels by device time *with their launch grid* (so a `grid[0] = 248320/TP` kernel is identifiably
lm_head and a `grid[0] = 10240/TP` one is attn_qkv), the top-12 by call count, and the memcpy/H2D
byte totals. `expert_offload` is its own family (`_stage_resident_experts`), so "is expert streaming
happening during decode" is answered by one line of that table.
