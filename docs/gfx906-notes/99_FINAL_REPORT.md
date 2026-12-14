# 99 — Final report: Qwen3.8-Flash-Next Q8_0 on vLLM with 8x MI50 (gfx906)

Date: 2026-12-13. Author: coordinator (`lead`) + 12 subagents.
Everything below is traceable to a file in this repo; every number carries the command that produced it
in the referenced note. Where we failed, it says so and says why.

---

## 1. Executive summary

**Delivered**

1. A **working gfx906 inference stack in containers** (ROCm 7.14 + prebuilt `torch 2.14.1+gfx906` +
   `triton 3.9.0`), with the whole metal characterised (HBM, P2P, RCCL, rocBLAS, Triton, `torch.compile`):
   `notes/01_runtime.md`, `infra/`.
2. A **fork of the maintained gfx906 vLLM** (`ttdxq/gfx906-vllm` @ `2d34adc8`, vLLM 0.26-dev) that
   **builds from source on our stack with zero HIP/C++ compile errors** — 3 build fixes + 3 runtime
   fixes, all documented: `notes/10_build_gfx906.md`, `infra/build_vllm_gfx906.sh`.
3. The **188 GB Q8_0 GGUF loads and serves** on 8x MI50. Three legal parallel shapes were measured:
   TP4 (20.8 GiB/rank), TP2xPP2 (25.7 GiB/rank + 6 GiB expert offload), and **TP2xPP4
   (16.1 GiB/rank, no offload, 2,043,084 KV tokens)**. Config and tokenizer are synthesised from GGUF
   metadata; 1224/1224 tensors map: `notes/09_gguf_integration.md`.
4. **Three llama.cpp optimizations ported into vLLM and measured** (kernel L1 + module L2):
   - **Q8_0 repacked two-plane prefill GEMM: +34 % … +55 %** on the model's real dense GEMM list,
     **bitwise identical** to the existing MMQ, 24.6 TFLOPS = 47 % of the `v_dot4_i32_i8` roofline.
   - **MoE Q8_0 GEMV geometry ladder: +3.4 … +4.0 %** on a 48-layer decode pass with real weights.
   - **Router top-k by rank: −25 %** kernel time, bitwise-identical ids/weights.
   Full detail: `notes/13_port_mmq.md`, `notes/14_port_moe.md`.
5. A **layered benchmark harness** (L0 correctness / L1 kernel / L2 module / L3 end-to-end) with an
   interleaved A/B runner, exact-token prompts, and per-run provenance (1925 rows in
   `results/summary.csv`): `bench/`, `notes/06_bench_protocol.md`, `notes/11_harness.md`.
6. The **llama.cpp reference yardstick on this exact rig** with the same Q8_0 weights:
   pp512 857 t/s, pp4096 2190 t/s, pp131072 1728 t/s, **tg128 46.2 / 41.5 / 35.3 t/s at 0 / 32k / 128k**.
7. A **complete decode roofline ledger** from the checkpoint's own headers: 1889 MiB/rank/token at TP4
   → **2.83 ms/token = 353 tok/s** HBM ceiling, with the per-component split (`results/profile/roofline_ledger.json`).

**Not delivered (and why)**

**No steady-state end-to-end tok/s for the real model.** The engine loads and serves, but every legal
configuration fails at the first forward step or runs at ~0.1 tok/s. Three distinct root causes were
isolated; none is our code:

| config | memory | outcome | root cause |
|---|---|---|---|
| TP4 | 20.8 GiB/rank | no forward | **QSA merged-QKV cannot shard 2 KV heads over 4 ranks**: `13312/4 = 3328 = 6.5 x 512`. Fused path: `assert main_gate_out.shape == main_q_out.shape`; non-fused path: `split_with_sizes … 3328`. Needs KV-head **replication**, not sharding. |
| TP2xPP2 | 25.7 GiB/rank + 6 GiB offload | generates at **0.1 tok/s** | routed experts stream over PCIe every token (random top-10 of 512) — the "bad regime" of the offload model |
| TP2xPP4 | 16.1 GiB/rank, **0 offload**, 2.04 M KV tokens | first step **RPC timeout**, then ~0.1 tok/s | not yet isolated; the workers sit idle in `worker_busy_loop` while the engine reports 0.1 tok/s, so it is not a kernel or an OOM |

The honest comparison: llama.cpp does **35.3 tok/s** at 128k with the same weights on the same GPUs.
vLLM currently does ~0.1 tok/s and therefore cannot yet be benchmarked against it. See §5 for the
ranked fix list — this is a fork bug, not a hardware or toolchain limit.

---

## 2. What the hardware actually does (measured roofline)

From `notes/01_runtime.md` / `infra/sysinfo.md`, all on MI50 32 GB, ROCm 7.14, torch 2.14.1+gfx906:

| item | measured |
|---|---|
| HBM copy / add / read-only | **803** / 1317 / **769 GB/s** (spec 1024) |
| rocBLAS fp16 4096x4096 (N=K) | M=1 0.17 · M=16 2.44 · M=512 13.2 · M=4096 10.9 TFLOPS (12.7 direct `hipblasGemmEx`) |
| bf16 | works but **1.96-2.45x slower** than fp16 → fp16 only |
| P2P GPU0→others | **works**, 27.2-28.5 GB/s (host-staged 9.3-10.5) → never disable P2P |
| RCCL 8-rank all-reduce | 22.2 GB/s busbw @256 MB, 8.5 @1 MB, 0.97 @64 KB; **5 KB message = 42.9 µs** (latency-bound) |
| Triton 3.9 `tl.dot` fp16 | 6.70 vs rocBLAS 8.68 TFLOPS (1.29x, untuned) — viable on gfx906 |
| not available | hipBLASLt (0 gfx906 kernels), aotriton FlashAttention, fast bf16 |
| ISA ceilings (from the ecosystem docs) | `v_dot4_i32_i8` **51.8 TOPS**, packed fp16 26.4 TFLOPS, int8→fp16 expand + `fdot2` 1.0 TOPS |

Decode traffic at TP4, per rank per token (`results/profile/roofline_ledger.json`):
MoE routed experts 598 MiB (32 %), **GDN projections 526 MiB (28 %)**, lm_head+embd 322 (17 %),
HC 163 (9 %), QSA+indexer 161 (9 %), router+shared 120 (6 %). Total **1889 MiB** → 2.83 ms at 700 GB/s.
Context scaling: only the indexer grows (0.02 ms @512 → 4.6 ms @128k); QSA's attention itself is
depth-independent because of the 2048-token sparse budget.

---

## 3. The llama.cpp side, and what transferred

The reference fork (`/home/powerfulghost/qwen38-flash-next/llama.cpp` @ `gfx906-opt`,
110 fork commits, +11.9 kloc) was catalogued into 16 techniques with their measured effects and their
retractions: `notes/02_llamacpp_catalogue.md`, `notes/02_measured_baseline.md`.

Of the 16, **11 are already present (often in better form) in the new vLLM base**, 1 is structurally
unportable, and 4 were real gaps (`notes/12_gap_analysis.md`). We ported the three that measured as
wins and recorded the rest as negative results:

| port | mechanism | measured | status |
|---|---|---|---|
| **Q8_0 two-plane repack + 64x128 dp4a prefill GEMM** | `qs_stride = ne0 + (16 if ne0%128==0)`, scale plane at `ne1*qs_stride`; row tiles on `blockIdx.x` | **+55.0 / +34.2 / +36.9 / +40.6 %** at M=512/2048/4096/16384 (bitwise identical to MMQ; 24.56 TFLOPS best class) | landed, `VLLM_GFX906_Q8_REPACK_MMQ=1`, default off |
| **MoE Q8_0 GEMV geometry ladder** | LANES/ROWS by (K,N); 640-wide rows take 16x8 | down +10.2/+12.0/+16.2/+7.1 % at M=1/2/4/16; **48-layer decode pass +3.37/+3.98 %** (real weights) | landed |
| **Router top-k by rank** | one block/row, 512 ordered-bit compares, softmax over k winners | **16.07 → 12.03 µs (−25.1 %)**, bitwise-identical ids/weights | landed, M<=16 gated |
| thin-GEMV ladder | BLOCK_K = min(1024, next_pow2(K)) | +20-39 % on HC down M<=4, **0 decode effect** | landed, M-gated; reported as a negative result |
| `VLLM_GGUF_Q8_0_FAST_MMVQ=1` | their "fast" kernel | **−18…−45 %** (scalar MACs, linear in M) | documented as a trap; keep off |
| M=1 GEMV | — | already **627-660 GB/s = 80 % of the read ceiling** | nothing to win |
| M=5..8 dense cliff | `grid.y = vecs` re-reads the weight per token | M=4→5 is **1938 → 5407 µs (3.8x)**; fix = **2.30x** at M=8 | fix implemented, waiting for a build slot |

Rejected after measurement: T3 HC chain (the fork files are SM100-only; the real gfx906 path is
already 3 launches), T6/T7 GDN (already beyond the fork), T11/T14 (sparse gather is already the
architecture), T2 (push-based AR already default at TP2), few-block launch fusions (4-5 µs launch floor).

---

## 4. Status of every configuration tried

| # | config | GPUs | memory | result |
|---|---|---|---|---|
| 1 | TP4, fused QSA prepare | 4 | 20.8 GiB/rank | assert `main_gate_out.shape == main_q_out.shape` |
| 2 | TP4, `VLLM_GFX906_QSA_FUSED_PREPARE=0` | 4 | 20.8 GiB/rank | `split_with_sizes … 3328` (same root cause, one step earlier) |
| 3 | TP2, auto offload | 2 | — | CUDA OOM: estimator provisions 39.4 GiB/GPU, ~65 needed |
| 4 | TP2, `--cpu-offload-gb 55` | 2 | 7.9 GiB/rank | loads, thrashes (host swap), no tokens |
| 5 | **TP2xPP2** | 4 | 25.7 GiB/rank + 6 GiB | **serves and generates, 0.1 tok/s** |
| 6 | **TP2xPP4** | 8 | **16.1 GiB/rank, no offload, 2.04 M KV tokens** | inits (91.5 s), listens, first `sample_tokens` times out; then 0.1 tok/s |
| 7 | TP1 (small model, same engine) | 1 | — | **works**: coherent 64-token text at 43.7 tok/s; L3 S1 TTFT 30.6 ms, TPOT 21.7 ms |
| 8 | Qwen4Exp dummy weights | 1 | — | model path executes end-to-end (garbage text, as expected) |

The small-model result (7) proves the engine, sampler, OpenAI server, KV cache and the harness are all
sound on gfx906; the failure is specific to the Qwen4Exp execution path at TP>2 / PP>2.

---

## 5. What to do next (ranked, with the evidence)

1. **QSA KV-head replication for TP>2** (blocks TP4; ~100 lines in the GGUF merged-QKV adapter +
   `qsa_prepare`'s per-rank head derivation). Evidence: `13312/4 = 3328 = 6.5 x 512`.
   This is the highest-value fix: TP4 is the memory-optimal 4-GPU shape and the one all the tuning
   arms in `notes/15_sweep_plan.csv` assume.
2. **PP4 first-step stall.** Workers idle in `worker_busy_loop`, engine at 0.1 tok/s, zero offload,
   2 M KV tokens free. Next probes: `py-spy` all 8 workers during the stall; `NCCL_DEBUG=INFO` on one
   rank; `--disable-custom-all-reduce`; PP2 vs PP4 step timing. This config is otherwise perfect.
3. **Expert residency policy** (if TP2xPP2 is ever the fallback): the measured 0.1 tok/s is the
   PCIe-streaming regime profiler predicted (281 MiB/token over ~7 GB/s → ~40 ms/token). Keep the hot
   512-expert set resident and never stream on the decode path.
4. **GDN projections** are 28 % of decode traffic and nobody optimises them: 108 GEMV launches/token.
   Fusing qkv+gate there is the largest untouched kernel lever.
5. **Land the M=5..8 multivec fix** (2.30x measured, bitwise-safe) — it is the band hit at 5-8
   concurrent requests.
6. Re-run the matrix in `notes/15_sweep_plan.csv` (INT8/INT4 QSA KV → 2-3x concurrency; MTP depth 2 →
   +25-35 % decode per the fork's own Qwen4 measurement) once (1) or (2) is fixed.

---

## 6. Repo map

```
notes/00_context.md          live decision log + environment facts
notes/01_runtime.md          metal numbers, toolchain verdicts
notes/02_*                   llama.cpp fork catalogue, measured baseline, extracted kernels
notes/04_vllm_audit.md       upstream vLLM AMD Qwen4Exp path audit
notes/07_*                   gfx906 ecosystem intel (what exists, what is dead)
notes/08_q8ops.md            Q8_0 kernel design map + shape->kernel table + all timing tables
notes/09_gguf_integration.md GGUF->vLLM map, sharding rules, memory plan, boot forensics
notes/10_build_gfx906.md     build recipe + every patch with rationale
notes/12_gap_analysis.md     what to port and what not to (evidence-based)
notes/13_port_mmq.md         repacked prefill GEMM: +34..55 %, bitwise identical
notes/14_port_moe.md         MoE GEMV ladder (+3.4..4.0 %), top-k rank (-25 %)
notes/15_knobs.md + csv      216 env knobs census + 63-arm sweep plan + memory verdict
notes/16_profile.md          roofline ledger, config status table, profiler tool verdict
infra/                       Dockerfiles, drun.sh, gpu_alloc.sh, build/run scripts, bench scripts
bench/                       layered harness (runner, L1/L2/L3, A/B, parity, prompts)
kernels/                     standalone HIP harnesses for Q8_0 GEMM/GEMV/MoE
gfx906-vllm/                 the fork, branch gfx906-opt, 6 local commits (ports + fixes)
results/                     1925 measured samples + traces + roofline ledger
```

**Fork state**: `PowerfulGhost/gfx906-vllm`, branch `gfx906-opt`
(base `ttdxq/gfx906-vllm@gfx906/main` = `2d34adc8`), commits:
`8ef60bce4f` HIP VMM startup fix · `b4656180a7` repacked prefill GEMM · `046a0d8d35` repack wiring ·
`bea2ab7df2` dispatch by registration · `444b235e10` MoE GEMV ladder + top-k rank ·
`8423fb9539` QSA fused-prepare gate.

---

## 10. Addendum (evening session): the blockers are now named, reproducible bugs

After the first report, three more hours of work turned "the engine stalls" into **two named,
reproducible bugs with code-level evidence**, and validated the QSA fix at load time.

### 10.1 TP4 QSA KV-head sharding — **FIXED at load time**

Root cause (agent `qsa-tp4`): the GGUF fast path in `QKVParallelLinear.weight_loader` sliced every
checkpoint shard as `rows // tp_size`, so at TP4 K/V kept 128 of a 256-row head and the fused qkv had
**3328 rows = 6.5 heads** instead of the head-aligned **3584 = 14 slots** (12 q/gate pairs + 1 k + 1 v,
with the KV head *replicated* across each group of `tp/total_kv = 2` adjacent ranks — vLLM's own
`num_kv_head_replicas` convention, which the GGUF early-return bypassed).

Fix: `gguf_qkv_local_shard()` in the GGUF branch only, env-gated `VLLM_GFX906_QSA_KV_REPLICATE`
(**default off**), plus `derive_main_q_heads()` in `qsa_prepare` (asserts the width-derived head count
against the layer's). TP1/TP2 take the historical branch byte-for-byte. L0: 15/15, including the
assertion that the old path reproduces the broken 3328 and the new one gives 3584.

**Validated end-to-end at weight-load time**: TP4 boots, loads 23.47 GiB/rank, sizes the KV cache
(8,738 tokens at `--max-model-len 8192`), serves `/v1/models`. Both original failures are gone.
TP4 needs `--cpu-offload-gb 9 --gpu-memory-utilization 0.92` (at 3 GiB offload the KV budget is
`-0.73 GiB`; at 9 GiB it is `+5.03 GiB`).

### 10.2 TP2xPP4 stall — **communicator-level deadlock, root-caused**

Evidence (agent `pp4-debug`, in-flight `py-spy`, twice 10 s apart, `logs/pp4_stacks_1951/`):

```
PP2_TP0/TP1: isend (c10d:3286) <- isend_tensor_dict <- send_tensor_dict <- execute_model:2449   [BLOCKED SENDING TO PP3]
PP3_TP0/TP1: irecv (c10d:3343) <- irecv_tensor_dict <- recv_tensor_dict <- execute_model:2401   [BLOCKED RECEIVING FROM PP2]
PP0_TP0/TP1, PP1_TP0/TP1: sample_tokens -> NcclBroadcast.recv                                   [broadcast posted]
```

A blocking send and its **correctly matched** receive are wedged at the same instant while earlier
stages have a **collective broadcast posted on the same NCCL ProcessGroup**
(`get_pp_group().device_group`). The log emits `An unbatched P2P op ... new 2-rank NCCL communicator`
exactly once at the first request: the lazy P2P communicator handshake races the broadcast that the
earlier stages already posted. Ruled out with evidence: engine/scheduler/batch-queue, shm_broadcast,
PP dispatch, TP2 all-reduce, the conv kernel itself, NCCL P2P transport (`NCCL_P2P_DISABLE=1` same),
OOM; `copy_engine` PP transport is gfx950-only.

Ranked fixes (in `notes/17_pp4_fix.md` §5/§10): (1) **pre-create the PP P2P communicators at init**
(one blocking 1-element send/recv per rank to its neighbour in `PPHandler.__init__`), before any
collective is in flight; (2) give the sampled-token broadcast its own ProcessGroup so collectives and
P2P never share a communicator; (3) avoid PP (TP4, now that 10.1 is fixed).

A synchronous PP transport was also implemented as an experiment (`VLLM_GFX906_SYNC_PP`, default off,
`gpu_worker.py`): it did not fix it — the deadlock is at the communicator level, not in the deferred
handle, which is exactly why fix (1) is the right one.

### 10.3 The next wedge: GDN prefill

With the PP deadlock out of the way (TP4, no PP at all) the first forward wedges all 4 workers in
`Stream.synchronize` immediately after the **Triton `causal_conv1d` prefill launch**
(`vllm/model_executor/layers/mamba/ops/causal_conv1d.py:1002`, the fork's own gfx906 "launch-safety
drain"). With `VLLM_GFX906_TRITON_CAUSAL_CONV1D=0` (eager fallback) the wedge **moves** to
`torch.unique(return_inverse=True)` with idle GPUs — i.e. an upstream kernel never completes and the
first host sync blocks forever. This is the same class the fork's own comment describes
("deterministically wedges the GPU compute ring mid-prefill ... only killing the process recovers"),
but their drain does not cover it at these shapes.

Next probes for whoever continues: identify the `torch.unique` call site (full `py-spy` stack below the
frames we captured; `grep` finds no `unique` in the AMD model path, so it comes from a helper), and
try `AMD_SERIALIZE_KERNEL=3` for one boot to distinguish a launch-window race from a true kernel hang.

### 10.4 What this changes about the deliverable

The three optimization ports (§4) are unaffected — they were validated at kernel/module level with
bitwise or tight numerical evidence. The end-to-end matrix still needs one of: PP fix (1), or TP4
past the GDN wedge. Everything else is ready: the harness is armed (`bench/`, 16/16 self-test), the
golden-outputs path and parity are wired, and `bench/ab_*.sh` can run the four A/B arms as soon as a
server produces a token.

---

## 11. Addendum 2 (late evening): the GDN prefill wedge, fully characterised

### 11.1 What it is

| item | value |
|---|---|
| kernel | Triton prefill **`_causal_conv1d_fwd_kernel`**, `vllm/model_executor/layers/mamba/ops/causal_conv1d.py:228` |
| launch site | `causal_conv1d.py:954` (`BLOCK_M=8`, `BLOCK_N=256`), inside `causal_conv1d_fn` |
| first observed at | the host sync the fork itself added, `causal_conv1d.py:1002` |
| GPU state during the wedge | **idle (0 % use, no waves)**: the launch is enqueued but never retires, so the first host sync blocks forever |
| with `VLLM_GFX906_TRITON_CAUSAL_CONV1D=0` | the wedge moves to the next host sync anywhere downstream (observed: `torch.unique(return_inverse=True)` in the GGUF MoE staging, `gguf_moe_staging.py:163`) — i.e. **the sync is not the culprit, the in-flight window it drains is** |

This is the same class the fork's own comment warns about ("deterministically wedges the GPU compute
ring mid-prefill ... only killing the process recovers the card"), but their post-launch drain only
*observes* it at these shapes.

### 11.2 What does NOT fix it (all measured, one boot each)

| attempt | result |
|---|---|
| `AMD_SERIALIZE_KERNEL=3` | **unusable at TP>1**: never reaches a request; deadlocks the profiling dummy run's TP all-reduce (`ncclAllReduce`, all 4 ranks, GPU 0 %) |
| drain **before** the conv launch (inside `causal_conv1d_fn`) | wedges at the new sync (`causal_conv1d.py:968`) |
| drain **before** `causal_conv1d_fn` at the call site | boot's 2048-token dummy prefill wedges at the new sync (`gdn_linear_attn.py:925`) |
| `--max-num-batched-tokens 512` | no change |
| `GPU_MAX_HW_QUEUES=1` | no change |
| the 8-marker set minus the MoE-staging drains | wedge returns; ranks diverge |

### 11.3 What DOES work, and why it is not benchmarkable

An 8-marker drain set (`VLLM_GFX906_WEDGE_TRACE=1`, diagnostic, default off) makes the first forward
complete: **TTFT 274 s for a 512-token prompt, decode < 0.01 tok/s**. The drains are load-bearing
because they serialise the ~9 GiB/rank CPU-offload expert staging, so this is a correctness recipe,
not a throughput one — it must not be handed to the benchmark harness.

### 11.4 Conclusion and the honest remaining gap

On this stack **every legal parallel shape is now fully explained**, and none of them produces
steady-state tokens:

| shape | status | blocker |
|---|---|---|
| TP4 | loads and serves (after the QSA fix) | GDN prefill wedge (§11.1) |
| TP2xPP4 | loads, 0 offload, 2.04 M KV | PP communicator deadlock (§10.2) |
| TP2xPP2 | generates | PP deadlock + expert offload → 0.1 tok/s |
| TP1 | small model works | the 188 GB model cannot fit one card |

The three optimization ports (§4) remain valid and measured: they were evaluated at kernel and module
level with bitwise or tight numerical evidence, and `bench/ab_*.sh` is wired to confirm them
end-to-end the moment a server produces a token. The wedge is a fork/hardware-toolchain interaction,
not a vLLM algorithm or a port problem, and it is now documented precisely enough that the next step
is mechanical: either bound the prefill launch window without serialising the offload staging
(cadence sweep K, or a per-chunk drain that does not touch the staging path), or remove expert
offload from the equation (fix §10.2 and use TP2xPP4).

---

## 12. Addendum 3: the "gfx906 wedge" was a Triton autotune compile storm — found and fixed

The stall that blocked every end-to-end run in §10-§11 was not a hardware hazard at all.

### 12.1 Root cause

The FLA chunked-prefill kernels behind GDN (`chunk_o`, `chunk_scaled_dot_kkt`, `chunk_delta_h`,
`solve_tril` x3, `cumsum` x2) are `@triton.autotune`d with **~150 variants in total**
(36 + 27 + 12 + 16 + 16 + 12 + 4 + 6). The first call compiles **all of them on the host**, and the
specialization key changes **per layer** (gathered/fresh tensors differ), so the compile set is
re-entered layer after layer. Measured standalone on gfx906 with the real shapes:

| | first call | cache delta |
|---|---|---|
| as shipped | **>120 s** (killed by watchdog) | +158 entries |
| as shipped, warm cache | >90 s | +141 entries |
| **configs pinned to one each** | **0.658 s** | 0 |
| pinned, steady state | **3.8-4.2 ms** | 0 |

The fingerprint matches everything we misread for hours: GPU at **0-4 %** while the step takes
seconds, host at **200-450 % CPU**, `~/.triton/cache` **growing during requests**, the stall
"migrating" stage by stage (it was the next layer's compile), and the fact that adding drains only
moved which `synchronize` observed it.

### 12.2 The fix

`vllm/model_executor/layers/fla/ops/gfx906_pin.py` (commit `ef7d0f4928`, witness log `192b6cf1e3`):
pin each of the 8 autotuners to its first config on gfx906, wired in at the end of
`fla/ops/__init__.py`. No-op off gfx906; `VLLM_GFX906_FLA_SINGLE_CONFIG=0` restores full tuning.
Verified in-engine: the witness line prints and `~/.triton/cache` stays **static at 2617 entries**
through a whole boot and request.

### 12.3 What it exposed

With the compiles gone, a **second, genuine hazard** is unmasked: the `_causal_conv1d_fwd_kernel`
launch can still fail to retire (~100 s per stage, GPU idle), and the MoE/TP-all-reduce point shows a
similar stall. So the compile pauses had been *draining the queue* and hiding them. Both are being
chased with the now-clean instrumentation:

- drains (`VLLM_GFX906_WEDGE_TRACE=1`) do prevent the conv stall — measured A/B: with drains PP0 gets
  past the conv and later blocks at the MoE/AR; without drains it blocks at the conv;
- `--disable-custom-all-reduce` (plain PYNCCL) does not change the conv stall, and with drains on the
  pipeline advances but at 2-3 min/stage, i.e. the drains themselves cost more than they save;
- there is **no amdgpu reset in dmesg** during any stall, so this is not a driver-timeout recovery.

### 12.4 Also fixed and landed in this addendum

| commit | what |
|---|---|
| `964408313d` | PP stage P2P + broadcast communicators materialised at init (`VLLM_GFX906_PP_WARMUP`) — TP2xPP4 went from hard deadlock to producing tokens |
| `2742d0358f` | TP8 zero-offload: block-aligned expert shards (`VLLM_GFX906_MOE_PAD_INTER`) + shared-expert replication; L0 76 passed, L1 5.3e-4 vs tp1, rank-7 contribution exactly 0, unpatched control NaN |
| `192b6cf1e3` | the FLA autotune pin + its witness |
| `afa41633f6` | restore the timed wedge-trace markers dropped by an index merge |

### 12.5 Best-measured table

| config (all zero-offload unless noted) | TTFT (512 tok) | decode |
|---|---|---|
| TP2xPP4, pre-pin | 290 s | 235 s/token |
| TP1xPP8, pre-pin (warm) | 69.3 s | 8.8 s/token |
| TP2xPP4, pin, no drains | >300 s (conv stall) | — |
| TP2xPP4, pin + drains | advances, 2-3 min/stage | — |
| TP2xPP4, pin + plain RCCL | >300 s (conv stall) | — |
| TP1xPP8 + pin | measuring | measuring |

llama.cpp on this same box with the same weights: **pp512 857 t/s, tg128 46.2 t/s**. So there is still
a very large gap, but for the first time every remaining second is attributable to named code rather
than to an unexplained "wedge".

---

## 13. Addendum 4: the overnight optimization loop (state at 06:30)

### 13.1 What was fixed and landed

| commit | change | effect |
|---|---|---|
| `964408313d` | PP stage P2P + broadcast communicators materialised at init (`VLLM_GFX906_PP_WARMUP`) | TP2xPP4 went from hard deadlock to producing tokens |
| `ef7d0f4928` + `192b6cf1e3` | **FLA chunk-prefill autotune pinned to one config per kernel** (`VLLM_GFX906_FLA_SINGLE_CONFIG`), witness logged | removed a ~150-variant host-side compile storm that cost >120 s per GDN call and re-triggered per layer; cache now static in-engine |
| `2742d0358f` | MoE expert shards padded to whole Q8_0 blocks + shared-expert replication (`VLLM_GFX906_MOE_PAD_INTER`) | **TP8 becomes legal**: zero expert offload at 20.29 GiB/rank; L0 76-90 passed, L1 5.3e-4 vs tp1, unpatched control NaN |
| `ba12e4cb79`/`29c31b1781` | checkpoint mmaps released after loading (`VLLM_GFX906_UNMAP_CHECKPOINT`) | VmSize 227 GB -> 71.4 GB per worker; ~25 % off the first-prefill segments |
| `6b3a272037`/`e7f54a8a66` | CPU-only import + test gate repaired | `drun.sh --gpus none -- pytest tests/gfx906 -q` = 76 passed, 14 skipped |
| `ce77b2d535` + 2 | env-gated in-engine all-reduce host/device probe | the tool that proved the collective is not the bottleneck |

Host setup that is now **required** and documented in `notes/28`: `vm.compact_unevictable_allowed=0`
and a real memlock limit (`--ulimit memlock=-1:-1`; the distro hard limit was 8 MiB, so
`mlock2(MLOCK_ONFAULT)` had been failing on every boot). `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` must be
raised (default 300 s kills workers mid-prefill at the current speed).

### 13.2 The open bottleneck, stated precisely

After the pin removed the compile storm, the engine still spends **~14 s in every kernel-bearing
segment** of a forward (`linear_attn.proj_done`, `linear_attn.out_proj`, `moe.experts_post`), while:

* the GPU sits at its **idle clock (925 MHz)** and 0-7 % busy during the stall, bursting to 1725 MHz;
* VRAM has **12.6 GB free** and GTT is 14-62 MB (no capacity/migration effect);
* the host is **not** blocked inside collectives (0.118 ms measured);
* a 5 KiB and a 10 MB in-engine all-reduce cost the **same** ~13.3 s of stream time;
* the same work standalone is fast: `pynccl` 0.060 ms @5 KiB / 0.963 ms @10 MB (19 GB/s, at the PCIe
  roof), fp16 GEMM at the exact TP8 shapes 0.085-0.47 ms, a 36-layer cycle of the real
  conv/MMQ/MoE ops **9 ms/layer**, the causal-conv kernel clean at every depth (4096 launches in
  flight) and every shape;
* the engine/environment is innocent: **Qwen3-0.6B TP1 runs at 46.1 tok/s with a 21.4 ms median gap**
  on this same box, and a tiny Qwen4Exp at TP1 has 0.02-0.04 ms segments;
* every memory lever moves it (PLE out of the fault path -39 %, unmap -25 %, drop_caches -45 %) but
  none removes it, and none of the compute-side levers (queues, clocks, interrupts, thread counts,
  backends, HSA tools, mlock of pinned shmem) moves it at all.

The measurement that will close it is a CUDA-activity profiler trace of one real TP8 prefill, giving
the top-15 kernels by device time together with the gap structure and the host runtime calls that
overlap the gaps. That run is in flight; the candidate classes it distinguishes are (a) one kernel
with a degenerate grid, (b) many kernels whose sum is the stall (then: per-launch cost in this
process, and cudagraphs is the native fix — the cudagraph A/B is queued), or (c) mostly gaps (then:
the host runtime is doing the work, and `hipModuleLoadDataEx`/rocBLAS JIT were both seen in the small
arm and must be checked at these shapes).

### 13.3 Best measured configurations

| config | TTFT (512 tok) | decode |
|---|---|---|
| TP1xPP8 + pin, zero offload | 71.2 s | 8.7 s/token |
| TP2xPP4 + PP warmup, zero offload | 297 s | ~235 s/token |
| TP8 + pad + pin, zero offload | ~35 min/forward (not servable) | — |
| Qwen3-0.6B TP1 (control) | 0.142 s | **46.1 tok/s** |
| llama.cpp same weights/box (yardstick) | pp512 857 t/s | tg128 46.2 t/s |

The gap between the 0.6B control and the 188 GB model on the same hardware, with every individual
kernel measured fast in isolation, is the strongest single clue that the remaining cost is a
*process-level* device interaction rather than arithmetic.

---

## 14. RESOLVED: the per-segment stall was the PyNccl all-reduce call path

**One flag, found by elimination, then made a property of the fork.**

`VLLM_DISABLE_PYNCCL=1` removes the stall completely. The engine's `PyNcclCommunicator.all_reduce`
has a **fixed ~13.3 s cost per call inside this engine process**, independent of payload (5 KiB and
10 MB cost the same). Standalone, in a clean process, the same library is at the PCIe roof
(0.060 ms @5 KiB, 0.963 ms @10 MB = 19 GB/s), so this is an engine-side call-path defect, not a
transport limitation.

### Before / after (TP8, zero offload, 512 ids)

| segment | pynccl | RCCL process group |
|---|---|---|
| `linear_attn.proj_done` | 12.6-15.2 s | **1.00 ms** (p50) |
| `linear_attn.out_proj` | 13.1-15.2 s | **0.47 ms** |
| `moe.experts_post` | 12.8-13.6 s | **0.21 ms** |
| startup forward (48 layers) | 23-30 min | **~35 s** |

| request | before | after |
|---|---|---|
| 512 ids, 64 out | >300 s TTFT, no token | **TTFT 1.59 s, 10.76 tok/s** (median gap 90.0 ms), coherent text |
| 128 ids, 64 tok | — | TTFT 2.05 s, 8.98 tok/s |

### Why it disguised itself so well

* `wt()` markers call `torch.cuda.synchronize(device)` — **device-wide**, so each marker drains
  whatever pynccl wait was pending, no matter which segment it came from. That is why a segment with
  **no collective of its own** (`proj_done` = HC + column-parallel in-projections) appeared to stall
  identically, and it is why the entire investigation kept chasing kernels.
* The GPU was genuinely idle (925 MHz, 0-7 % busy) and the host returns from the call in 0.118 ms, so
  every host-side and device-side probe pointed elsewhere.
* Every memory lever moved the number by tens of percent, which looked like a memory cause.

### Landed

Commit `2bcc79abd6`: `pynccl_disabled()` in `vllm/distributed/device_communicators/pynccl.py` skips
PyNccl by default on gfx906 with a witness log line, keeping `VLLM_GFX906_USE_PYNCCL=1` as the escape
hatch. Verified with a boot that sets **no** pynccl env at all: witness printed, `Using [] all-reduce
backends`, sub-millisecond segments, TTFT 1.59 s, 10.76 tok/s.

`notes/26` §10 records the correction (its earlier "the collective is exonerated" was wrong; its
*transport* conclusion was right), and `notes/27` §0.1/§10 records the resolution.

### Where this leaves the project

First servable configuration of the whole exercise: **TP8, zero expert offload, 10.8 tok/s decode,
1.6 s TTFT at 512 tokens**. For reference, llama.cpp on the same box with the same weights reaches
46.2 tok/s at depth 0, and the HBM decode roof measured earlier is ~353 tok/s at TP4. So the remaining
gap is now ordinary engineering — launch overhead (~2000 launches/step), 96 all-reduces/step, and the
per-component kernels — instead of an unexplained 10^4 stall. The benchmark matrix and the four A/B
arms are running on this configuration.

---

## 15. Final matrix on the shipped configuration (arm B)

> **SUPERSEDED for the batch-5–8 decode and concurrency numbers by §16** (the two
> decode-cliff fixes landed after this matrix: c8 went 128 ms → 59.7/60.0 ms and the
> 8-stream aggregate 58–61 → 133.4 t/s). Single-stream cells are re-measured within
> 0.7 % in §16.3. Keep this section for the single-stream record and for §15.3/§15.5.

Config: **TP8, one PP stage, zero expert offload (20.31 GiB/rank), PLE table on host**,
`-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]`,
`--max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096
--no-enable-prefix-caching`, PyNccl disabled by default, `--max-num-seqs 8`, KV 584,612 tokens.
Yardstick: llama.cpp on the same box with the same weights (`pp512 857`, `pp4096 2190`, `pp131072 1728`,
`tg128 46.2`, `tg128@32k 41.5`, `tg128@128k 35.3`).

### 15.1 Single stream

| cell | TTFT | TPOT | decode | prefill | decode vs llama.cpp | prefill vs llama.cpp |
|---|---|---|---|---|---|---|
| S1 512/256 | **494 ms** | 21.99 ms | **45.63 t/s** | **1037 t/s** | 0.99x | **1.21x** |
| S2 4096/256 | 2455 ms | 22.44 ms | 44.73 t/s | 1668 t/s | 1.08x (@4k) | 0.76x |
| S3 32768/256 | 20.46 s | 22.78 ms | 44.07 t/s | 1602 t/s | 1.06x (@32k) | 0.93x |
| S4 131072/256 | 85.98 s | 23.93 ms | 41.94 t/s | 1524 t/s | **1.19x** (@128k) | 0.88x |
| P1 131072/1 | 86.28 s | — | — | 1519 t/s | — | 0.88x |

**Decode is depth-flat: 21.99 → 23.93 ms over a 256x context change (+8.8 %).** The QSA sparse
indexer is not the long-context bottleneck at these depths.

### 15.2 Concurrency (pure decode step, isolated with a 512-token prompt and 256 output tokens)

| streams | TTFT | step | per-stream | **aggregate** | vs llama.cpp 46.2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 494 ms | 22.0 ms | 45.6 t/s | 45.6 t/s | 0.99x |
| 2 | 742 ms | 28.7 ms | 35.0 t/s | **63.5 t/s** | 1.37x |
| 4 | 1473 ms | 34.4 ms | 29.2 t/s | **100.0 t/s** | **2.16x** |
| 8 | 2413 ms | 128.1 ms | 7.8 t/s | 58.3 t/s | 1.26x |

**A cliff between batch 4 and 8** (34 → 128 ms per step). Host load average is flat at 24.5-25.0 on
32 cores across both phases, so it is not host contention; the evidence points at a batch-8-specific
GPU path (the [8] FULL graph replay and/or a kernel that widens above 4 rows). If the step held at
30 ms at batch 8 the aggregate would be ~267 t/s; we get 61. That is the largest remaining
opportunity and it is now precisely bounded.

### 15.3 Scheduler finding: prefills are admitted serially

Cells with concurrency > 1 admit **one prefill at a time** (server log `Running: 1 Waiting: n`), and
already-decoding streams get **one token per 4096-token chunk** (~2.5 s) while another stream
prefills. That is why the cell-mean TPOT at M8 is 651 ms against a 131 ms median ITL, and why the
wall-clock aggregate (5.73 t/s) must **not** be read as serving throughput. Reported separately
because it is a policy property, not a hardware limit.

### 15.4 Scorecard against the yardstick

| metric | vLLM (this work) | llama.cpp (same weights, same box) | ratio |
|---|---|---|---|
| pp512 | 1037 t/s | 857 | **1.21x** |
| pp4096 | 1668 t/s | 2190 | 0.76x |
| pp131072 | 1524 t/s | 1728 | 0.88x |
| decode, single stream, depth 0 | 45.6 t/s | 46.2 | 0.99x |
| decode, depth 32k | 44.1 t/s | 41.5 | **1.06x** |
| decode, depth 128k | 41.9 t/s | 35.3 | **1.19x** |
| decode, 4 concurrent (aggregate) | **100.0 t/s** | not measured here | — |

So on this hardware and these weights, vLLM now **matches or beats the llama.cpp fork on decode and on
short-prompt prefill**, and trails it only on 4k prefill (0.76x). The remaining headroom against the
HBM roofline is still large (decode floor ~0.6-1.1 ms/token per rank vs 22 ms measured), and after the
batch-8 cliff the next targets are the 96 all-reduces per step (~6.5 ms of the 22 ms) and the
graph replay/eager side (~15 ms).

### 15.5 The optimisations that made this possible (all landed, all default-on where safe)

| commit | change | measured effect |
|---|---|---|
| `964408313d` | PP stage P2P + broadcast communicators materialised at init | TP2xPP4: deadlock → tokens |
| `ef7d0f4928` | FLA chunk-prefill autotune pinned to one config per kernel | removed a 150-variant compile storm (>120 s per call, re-triggered per layer) |
| `2742d0358f` | TP8 expert shards block-aligned + shared-expert replication | TP8 legal, zero offload |
| `2bcc79abd6` | **PyNccl all-reduce disabled by default on gfx906** | 13.3 s → sub-ms per collective; engine became servable |
| `85873c9833` | 3-row HC GEMV routed to the wide kernel (+ coupled BLOCK_K fix) | removed a crash that capped the server at 2 concurrent sequences |
| `ba12e4cb79` | checkpoint mmaps released after load | VmSize 227 GB → 71 GB per worker |
| cudagraph config | `mode=none` + `FULL_DECODE_ONLY`, sizes [1,2,4,8] | decode 77.6 → 22.0 ms (**3.53x**) |
| `6b3a272037`,`e7f54a8a66` | CPU-only import/test gate repaired | 76 passed without a GPU |

Plus the three original kernel/module ports (Q8_0 repacked prefill GEMM +34-55 %, MoE GEMV ladder
+3-4 % decode, router top-k -25 %), whose end-to-end A/B arms are running.

---

## 16. Shipped numbers after the two decode-cliff fixes (REVAL2, 2026-12-14 ~22:00)

> **§15 is superseded by this section for every batch-5–8 decode and concurrency number**
> (its c8 = 128 ms / 58–61 t/s / M8 131 ms are pre-fix). §15's single-stream cells stand
> (re-measured within 0.7 %). §15.3 (serialized prefills) and §15.5 (commit table) remain
> valid; §16.7 lists exactly what changed.

The configuration is §15's arm-B cudagraph config with **the two decode-cliff fixes now
default-on** in `gfx906-opt`: `7931337d1d` + `2e7b28514f` (fused HC decode op serves >4 token
rows by 4-row token-parallel chunking) and `15199cfa9c` (`_mmvq_safe_batch` small-row MMVQ
band widened 6 → 8, the `[8]` decode-graph padding width). No kill-switch env is set;
PyNccl keeps its code default (off). Full protocol, per-rep telemetry and run ids: `notes/29`
§P; mechanism: `notes/31` §9.5–9.6.

### 16.1 Provenance (boot contract)

| field | value |
|---|---|
| engine tree | `gfx906-vllm` @ `gfx906-opt`, boot HEAD **`a7bd9ce491`** (docs-only delta); code-bearing commits `2bcc79abd6`, `7931337d1d`, `2e7b28514f`, `15199cfa9c` |
| flags | `--max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --no-enable-prefix-caching -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]` |
| env | `VLLM_GFX906_MOE_PAD_INTER=1; VLLM_GFX906_QSA_KV_REPLICATE=1; VLLM_GFX906_QSA_FUSED_PREPARE=0; VLLM_GFX906_UNMAP_CHECKPOINT=1; HSA_TOOLS_LIB=0; VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400` (no `VLLM_DISABLE_PYNCCL`: off is a code default). **Recommended production addition: `;VLLM_GFX906_Q8_MULTIVEC=1`** — env-only, validated as arm 3 (§16.4/§16.6), no-op at ≤4 streams. §16.2–§16.5 numbers were measured without it |
| image | `gfx906-py:v2` `sha256:a5c7b649…` |
| weights / offload | `Model loading took 20.31 GiB` (79.0–82.7 s/rank), **no `Estimated … offload` line** (zero expert offload), PLE on host |
| KV | `GPU KV cache size: 586,829 tokens` (2.24× concurrency at 262,144) |
| graphs | `Capturing CUDA graphs (FULL): 2/2` then `4/4`; resolved `cudagraph_mode=FULL_DECODE_ONLY`, `cudagraph_capture_sizes=[1,2,4,8]`, `max_cudagraph_capture_size=8`, no PIECEWISE pass |
| all-reduce | `Using [] all-reduce backends … group 'tp:0'` and `'ep:0'` |
| boot-to-healthy | ~3.2 min (21:59:35 → 22:02:48) |
| runs | ladder `results/2026-12-14/l3/20261214T1403*Z-r2ladder-c*`; matrix `20261214T141202Z-reval2-single`, `20261214T142052Z-reval2-conc`; numerics `logs/reval2/numerics-shipped.json` |

### 16.2 Fine-grained ladder, post-fix (S1 512 in / 256 out, 2 reps + 1 warmup)

Pure step = median per-request ITL after the last >200 ms interleaved-prefill stall
(`notes/29` §A.4), median over streams and reps.

| streams | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pure step (ms) | 22.0 | 27.8 | 33.9 | 34.4 | **57.8** | **58.4** | **60.0** |
| harness TPOT (ms) | 22.0 | 28.8 | 34.0 | 34.5 | 57.5 | 58.4 | 59.7 |
| aggregate (t/s) | 45.6 | 71.9 | 88.5 | 116.2 | 86.5 | 102.7 | **133.4** |
| pre-fix pure step (ms) | 21.9 | 27.8 | 33.9 | 34.4 | 128.8 | 128.6 | 128.2 |
| **+ MULTIVEC=1 (arm 3, recommended)** | 22.0 | — | — | — | **55.5** | **56.2** | **57.1** |

The **pre-fix row is not re-measured in this run**: those are `batch8`'s same-tree
kill-switch probe values (`notes/31` §9.2: c5 128.6 / c6 125.0 / c8 128.4 ms with the caps
restored; the ladder probe in §1 gives 128.8/128.6/128.2 ms and 62.3 t/s aggregate at c8).
They are the causal control for the 4→5 comparison; the shipped and multivec rows are the
new measurements.

The plateau is **57.8–60.0 ms at 5–8 streams** (spread 4 %); 4→5 is **+23.4 ms (1.68×)**
instead of **+94.4 ms (3.74×)**; 8-stream aggregate **62.3 → 133.4 t/s (2.14×)**, and
**140.1 t/s** with the recommended `VLLM_GFX906_Q8_MULTIVEC=1`. ≤4 streams are unchanged to
the last digit.

### 16.3 Single stream (3 reps + 1 warmup discarded; medians)

| cell | n_in | TTFT | TPOT | decode | prefill | decode vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 512 | 493 ms | 22.06 ms | 45.50 t/s | 1038.7 t/s | 0.98× |
| S2 | 4096 | 2457 ms | 22.50 ms | 44.63 t/s | 1667.4 t/s | 1.08× (@4k) |
| S3 | 32768 | 20.46 s | 22.88 ms | 43.88 t/s | 1601.4 t/s | 1.06× (@32k) |
| S4 | 131072 | 85.64 s | 24.11 ms | 41.64 t/s | 1530.5 t/s | 1.18× (@128k) |
| P1 | 131072 / 1 | 85 759 ms | — | — | 1528.4 | — |

Decode is still depth-flat: 22.06 → 24.11 ms over a 256× context change (+9.3 %), S4 1.18×
the llama.cpp yardstick.

### 16.4 Concurrency cells (3 reps + warmup discarded)

| cell | TTFT | TPOT (cell mean) | wall aggregate | **pure step** | **pure aggregate** |
|---|---:|---:|---:|---:|---:|
| M2 | 129507 ms | 199.3 ms | 2.833 t/s | **29.9 ms** | **66.9 t/s** |
| M4 | 218915 ms | 534.7 ms | 2.872 t/s | **36.9 ms** | **108.3 t/s** |
| M8 | 95063 ms | 605.4 ms | 5.859 t/s | **63.0 ms** | **127.0 t/s** |

Wall aggregate vs pure decode: the M-cell wall numbers are prefill-bound (§15.3), not
serving throughput — see notes/29 §P.6. The decode engine capability is the pure-step
column.

With the recommended `VLLM_GFX906_Q8_MULTIVEC=1` (arm 3) the only affected cell is **M8**:
pure step **59.7 ms / 133.9 t/s** aggregate (TTFT 95.13 s and wall 5.95 t/s unchanged —
prefill-bound); S1–S4/P1/M2/M4 are no-ops (the switch only selects for vecs 5–8).

### 16.5 Numerics gate (the fixes must not change outputs)

* **Single-stream canary:** greedy batch-1 output is bit-identical across nested probes and
  across the two boots measured (shipped and multivec; 128/128 ids). A dedicated pre-fix
  kill-switch boot was **not** re-run — that boot was skipped to release the board; the
  pre-fix path numbers are `batch8`'s same-tree kill-switch probes (notes/31 §9.2), and
  both fixes are code-path no-ops at ≤4 rows (direct fused HC call; MMVQ cap 8 ≥ any
  ≤4-row step), so an output change would have been a red flag.
* **Coherence at batch 8:** 8 concurrent streams on one prompt and 8 streams over 4 distinct
  prompts all coherent/on-topic; no garbage.
* **PPL (8 KB corpus, `bench/ppl.py`):** batch 1 **1.3421**; batch 8 (8 concurrent scoring
  requests) 1.3062–1.3421 — no regression. The tool's printed `gate=FAIL` compares against
  the llama.cpp fork's own-corpus band 4.22–4.25 (`notes/02`), not a vLLM value; ignore that
  band for this corpus. Decode-token NLL: batch 1 **1.1679** vs batch 8 **1.1239**.
* **Batch-1 vs batch-8 first divergence:** tokens 4 / 27 / 49 / 51 with 3–44 % id match,
  continuations coherent. **This is not a numerics regression:** the two paths accumulate in
  a different order (padded `[8]` graph, shape-keyed GEMV/MoE kernels) and admission is
  staggered (`max_num_partial_prefills=1`), so every stream has a different graph-shape
  history; the same intra-batch spread exists in the stored pre-fix dumps
  (`logs/b8/tokens-baseline-c8.json`, first divergence 4/22). Coherence is unaffected.

### 16.6 Scorecard vs the llama.cpp yardstick

| dimension | vLLM post-fix | llama.cpp (Q4_K_XL, same box) | ratio |
|---|---:|---:|---:|
| prefill pp512 | 1038.7 t/s | 857 | **1.21×** |
| prefill pp4096 | 1667.4 t/s | 2190 | 0.76× |
| prefill pp131072 | 1530.5 t/s | 1728 | 0.89× |
| decode depth 0 | 45.50 t/s | 46.2 | 0.98× |
| decode depth 32k | 43.88 t/s | 41.5 | **1.06×** |
| decode depth 128k | 41.64 t/s | 35.3 | **1.18×** |
| aggregate 2 streams (pure) | 66.9 t/s | — | — |
| aggregate 4 streams (pure) | 108.3 t/s | — | — |
| aggregate 8 streams (pure) | 127.0 t/s | — | — |
| aggregate 8 streams (pure), + `Q8_MULTIVEC=1` (recommended) | **140.1 t/s** | — | — |

**Recommended production config — shipped + `VLLM_GFX906_Q8_MULTIVEC=1` (env-only, no code
change).** The switch only selects the multivec Q8_0 decode GEMV for vecs 5–8, i.e. it is a
no-op for every cell with ≤4 concurrent streams (S1–S4, P1, M2, M4). Measured on arm 3
(`notes/29` §P.7, `notes/31` §9.7): c1 22.0 ms (ids bit-identical to shipped), c5 55.5,
c6 56.2, c8 57.1 ms; M8 cell pure step 59.7 ms / 133.9 t/s. **Verdict: adopt** — faster at
the same coherence/canary gate; batch-8 ids differ from the non-multivec build by
accumulation order (coherent, PPL unchanged), which is why the gate is coherence+PPL, not
bitwise ids.

### 16.7 What changed in §15, and what did not

| metric | §A/§15 (pre-fix) | §P/§16 (post-fix) | Δ |
|---|---:|---:|---:|
| S1 decode | 45.63 t/s | 45.50 t/s | -0.3 % |
| S2 decode | 44.73 t/s | 44.63 t/s | -0.2 % |
| S3 decode | 44.07 t/s | 43.88 t/s | -0.4 % |
| S4 decode | 41.94 t/s | 41.64 t/s | -0.7 % |
| S1 TTFT | 494.1 ms | 492.9 ms | -0.2 % |
| S4 prefill | 1524.0 t/s | 1530.5 t/s | +0.4 % |
| M2 pure step | 30.0 ms | 29.9 ms | -0.3 % |
| M4 pure step | 37.0 ms | 36.9 ms | -0.2 % |
| M8 pure step | 131.0 ms | 63.0 ms | -51.9 % |
| M8 pure aggregate | 61.1 t/s | 127.0 t/s | +107.8 % |

Everything else in §15 (serialized prefill admission; the commit history; the three kernel
ports) remains valid. The decode gap to the roofline is unchanged in kind — the two fixes
removed a dispatch cliff, not the per-step kernel-count cost (§16's c4 = 34.4 ms is still
~30× above the weight-traffic floor).

---

## 17. The second optimization round — results in one table

> **Scope.** §17–§22 cover the second optimization round: **2026-12-14 22:00 → 2026-12-15 09:00**
> (the first servable matrix was §15/§16; this round started from it). Everything here is
> measured on the same 8× MI50 box, the same Q8_0 checkpoint, one engine at a time, with the
> provenance gate of `notes/38`/`notes/34`. `<<FINAL_FILL_NOTE>>` — every `<<FINAL_MATRIX_*>>`
> cell is filled from the final run's `metrics.json`/`tables.txt`; L1/expected values are
> labelled as such and are not silently promoted.

### 17.1 Start → final in four numbers

The round's canonical config changed **four times** (each adoption is a measured, pre-registered
cut; details in §17.2). The probe numbers below are `bench/quick_probe.py`'s canonical 3 cells
(`notes/38` §3): c1 step = pure decode step at 1 stream (ms), c8 step = pure decode step at 8
streams (ms), agg = `8 × 1000 / c8_step` (tok/s, *not* the wall-clock cell aggregate), prefill =
4096-token prefill (tok/s), TTFT = median TTFT of the 512-token cell (ms). A full-matrix run
(§17.5) re-measures S1–S4/P1/M2/M4/M8; the probe is the iteration gate, the matrix is the proof.

| stage (date · time) | config delta | c1 step ms | c8 step ms | agg t/s | prefill 4096 t/s | TTFT@512 ms | source |
|---|---|---:|---:|---:|---:|---:|---|
| round start (12-14, end of §16) | shipped post-cliff config, **no** MULTIVEC, legacy graph grid `[1,2,4,8]` | 22.0 | 60.0 | 133.4 | 1667.4 | 492.9 | `notes/29` §P.1–§P.3, §16.2 |
| + `VLLM_GFX906_Q8_MULTIVEC=1` (23:00) | env-only; selects the multivec Q8_0 decode GEMV for vecs 5–8 | 22.0 (bit-identical c1) | 57.1 | 140.1 | ~1667 | ~493 | `notes/29` §P.7, `notes/31` §9.7 |
| + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` (00:53) | new build `b4fe2226cb37` (`a154805d8d`): GDN in-proj 4→1 grouped + `row>=128` guard | 21.433 | 55.58 | 143.94 | 1666.5 | 492.6 | `kfusion-gdn` row, `notes/46` §7 |
| + split decode grid `[1,2,3,4,5,6,8]` (01:43) | replaces the legacy grid (never both — mixing raises `ValueError`) | 21.4 (unchanged) | 55.6 (unchanged) | 143.9 | 1666.5 | 492.6 | `notes/36` §6.5.1, arm E |
| + `7` in the grid, `[1,2,3,4,5,6,7,8]`, and the round's later landings (§17.3) — **final canonical** | `<<FINAL_CONFIG_DELTA>>` | `<<FINAL_C1_MS>>` | `<<FINAL_C8_MS>>` | `<<FINAL_AGG_TS>>` | `<<FINAL_PREFILL_TS>>` | `<<FINAL_TTFT512_MS>>` | final matrix, `<<FINAL_RUN_IDS>>` |

**Do not read the start row as one measured row.** The brief's opening row (c1 21.95 / c8 57.1 /
agg 133.4) is a composite of three different measurements, and the owning notes say so:

* **c1 21.95 ms** is reval2's unprofiled *pure step* at concurrency 1 on tree `a7bd9ce491`
  (`notes/37` §5 evidence base: 21.95 / 28.86 / 33.99 / 34.53 / 57.59 / 58.23 / 59.72 ms for
  1…8 streams; `notes/21` 22:20/22:35). The §16 matrix's single-stream TPOT is 22.06 ms and the
  probe's pure step is 22.0 ms — 21.95 is the same cell inside run-to-run noise (0.2 %).
* **c8 57.1 ms / agg 140.1 t/s** is the `MULTIVEC=1` arm 3 (`notes/29` §P.7), adopted at 23:00.
* **agg 133.4 t/s** belongs to the *pre*-MULTIVEC c8 of **60.0 ms** (`notes/29` §P.2/§16.2:
  `8 × 1000 / 60.0 = 133.3`); it is not the aggregate of the 57.1 ms row
  (`8 × 1000 / 57.1 = 140.1`). The task brief's composite would understate the round-start c8
  by 2.9 ms; the table above keeps every number with the note that measured it.

### 17.2 Adopted levers, each with its measured delta

All four adoptions were pre-registered cuts, measured on a same-binary A/B (or code-free config
delta), with provenance in `results/scoreboard.csv`. Nothing below is a model or an expectation.

| # | lever (env / flag) | measured before → after | measured delta | how it was validated | note |
|---|---|---|---:|---|---|
| 1 | `VLLM_GFX906_Q8_MULTIVEC=1` | ladder c5 57.8 → **55.5**; c6 58.4 → **56.2**; c8 60.0 → **57.1**; c8 agg 133.4 → **140.1**; M8 cell pure step 63.0 → **59.7** ms (127.0 → **133.9** t/s) | c8 **−4.8 %**, agg **+5.0 %**; c1 bit-identical (no-op at vecs ≤4) | one boot, `[1,2,4,8]`, same tree; single-stream greedy canary 128/128 ids identical; PPL unchanged | `notes/29` §P.7, `notes/31` §9.7 |
| 2 | `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` | old-binary shipped rows c1 21.972/22.020/21.981 → **21.433**; c8 56.866/56.783/56.736 → **55.580**; agg 140.1 → **143.94**; prefill 1663–1671 → **1666.5** | c1 **−0.53…−0.59 ms**, c8 **−1.06…−1.29 ms**, agg +2.8…+3.1 t/s | L1 predicted −0.51 c1 / −1.93 c8; c1 isolates the grouped path (guard is vecs-5–8-only); L1 numerics bit-identical to the 4 separate launches (9/9 PASS) | `notes/46` §0/§7 |
| 3 | split decode grid `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]` | churn b3 33.9 → **30.6**; b5 54.5 → **43.1**; b6 54.8 → **45.1**; b7 55.2 → 53.7 (still padded on `[8]`); b8 55.6 → 55.7; mixed-2 short ITL p50 54.9 → **45.7** ms; pure-decode aggregate 145.8 → **174.9** t/s | b3 **−9.7 %**, b5 **−20 %**, b6 **−17 %**, mixed p50 **−17 %**, pure agg **+20 %**; chunk/prefill/c1/c8 unchanged | code-free config delta, A→E two boots, same binary `b4fe2226cb37`; arms interleaved; pre-registered WIN rule (`bench/m36_report.py`) | `notes/36` §6.5.1 |
| 4 | add `7` to the grid → `[1,2,3,4,5,6,7,8]` | b7 was 53.6–53.9 ms on the 8-graph; **expected ~46–48 ms (−11…−14 %)** | not yet a measured row at write time; the final matrix's churn run is the check | `decode_cudagraph_capture_grid(8)` skips 7 by heuristic, not by memory or capture budget; cost ≈ +3.4 MB/graph (~0.1 % KV, ~600–1000 of 585 k tokens) | `notes/36` §6.5.3 / §6.5.4 |

### 17.3 Landed/validated during the round, end-to-end status at write time

These are the round's later levers. Each has **L1 measured** and a pre-registered e2e gate; the
`e2e` column is the measured end-to-end result where the boot had landed by the time of the final
fill, and "pending" where it had not. `expected` numbers are never merged into the measured row.

| lever | L1 / offline measurement | expected e2e | e2e status (fill from scoreboard) | note |
|---|---|---|---|---|
| GDN `out_proj` fp16→`_hc_gemv` (`VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1`) | rocBLAS 36-call chain 3.571 ms → `_hc_gemv` 1-warp **0.325** ms @M=1; 3.573 → **0.565** ms @M=8; `_hc_gemv` ≡ rocBLAS (relL2 7e-6…1.6e-5, cos 1.00000000) | c1 **~17.98 ms**, c8 **~52.18 ms** (gate c1 ≤18.5, c8 ≤52.5; −3.45/−3.40 ms) | `<<GDN_OUTPROJ_E2E>>` | `notes/47` §5/§6 |
| QSA indexer 8-row skinny path (`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`) | n=8 `_small_m_gemv` **17.9 µs** vs `triton_matmul` **106.5 µs** (trace 112.3); numerics max_rel 6.6e-5, ≤7 ULP on 0.3 % of elements | c8 **−1.06…−1.13 ms** → **54.45–54.52 ms**; c1/c4/prefill unchanged by construction | `<<QSA_INDEXER_E2E>>` | `notes/48` |
| HC prefill down+inject layout (`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`) | down+inject 3.768 → **2.477 ms/mix** (engine picks a slow Tensile tile for the non-contiguous B operand; 7.5 → 11.4 TFLOPS; A/B −124 ms = 0.84× of the P4/L1 −147 ms ceiling); up untouched | **−120…−124 ms** prefill (accept `prefill_4096 ≥ 1700`); `notes/37` rev 5.5 folds the **−124 ms** A/B | `<<HC_LAYOUT_E2E>>` | `docs/gfx906-notes/42_hc_opt.md` §11, `notes/33` §11, `notes/37` rev 5.5 |
| QSA prefill narrow tile (`VLLM_GFX906_QSA_PREFILL_NARROW=1`) | 23.94 → **11.92 ms/layer** on the exact TP8 shape (**1.99×**); spill reloads 474 → 0, issue efficiency 20 → 37 %; second run 23.43 → 11.93 = 1.96× | **−141…−149 ms** prefill → **~1765–1775 t/s** alone; c1/c8/TTFT@512 unchanged | `<<QSA_NARROW_E2E>>` | `notes/49` §4/§5, `notes/37` rev 5.5 |
| FLA `chunk_h` pin override (`VLLM_GFX906_FLA_CHUNK_H_TILE=16x4`) | pinned BV=32/w=2 **4.078 ms/layer** → BV=16/w=4 **0.582–0.668** ms/layer, **bitwise identical**; chain 5.462 → ~2.0–2.1 ms/layer | **~−125 ms** prefill; expected `prefill_4096` **~1757 t/s** alone, **~1840–1850** on a combined boot | `<<FLA_TILE_E2E>>` | `notes/33` §10.4/§11 |
| MoE `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` | trace: c8 MoE is 7.95 ms because 8 rows ride the grouped MMQ path; c1 and 4096-token prefill unchanged by construction | c8 **−2…3.5 ms** (`notes/35` §0/§8); `<~2 ms` and "not a top lever" in `notes/37` §7② — **the two ranges disagree; the e2e decides** | `<<MMQ_MINTOK_E2E>>` | `notes/35` §0/§5, `notes/37` §7② |

**Combined prefill boot (HC + QSA narrow + MMQ, env-ON).** `notes/37` rev 5.5 records the
prediction before the boot: L1-attributed **−124 (HC) + −141…−149 (QSA) ms → prefill ≈ 2185 ms →
~1870 t/s (range 1830–1880)**; c1 unchanged, c8 = MMQ arm only (HC/QSA rules are prefill-gated
by construction); e2e result `<<COMBINED_PREFILL_E2E>>`.

### 17.4 Final configuration and provenance (the reproducible row)

Fill from the final run's boot provenance (`logs/ab/server-*-8100.log.meta.txt` / `.provenance.txt`,
`results/scoreboard.csv` row for the final label); the structure below is the contract every
round-2 row had to satisfy (`notes/34` boot contract; `notes/38` §4 provenance).

| field | value |
|---|---|
| engine tree | `gfx906-vllm` @ `gfx906-opt`, serving HEAD **`<<FINAL_HEAD>>`**; engine sources (last commit touching `csrc/ vllm/ tests/`) **`<<FINAL_ENGINE_COMMIT>>`** |
| compiled extension | `_C.abi3.so` sha256 **`<<FINAL_SO_SHA>>`**; `_rocm_C.abi3.so` sha256 `<<FINAL_ROCM_SO_SHA>>`; full 7-file manifest audited against `scratch/build_manifest_*.txt` |
| container image | `gfx906-py:v2` `sha256:a5c7b6498b2f8abfaf3979780f9a54c96ea74b0c5e1b9e31858bf307863df81f` (`notes/29` §B.1) |
| weights | `/home/powerfulghost/qwen38-flash-next/models/Q8_0/Qwen3.8-Flash-Next-Q8_0-0000{1..6}-of-00006.gguf`, 188.2 GB, 1224/1224 tensors mapped (`notes/09`); MTP rows use the fused 178 GiB `Q8_0_with_mtp_layer/…_with_mtp.gguf` |
| env (verbatim) | `<<FINAL_ENV_BLOCK>>` |
| flags (verbatim) | `<<FINAL_FLAGS>>` |
| boot witnesses | `Model loading took <<FINAL_MODEL_LOADING>>`, **no** `Estimated … offload` line (zero expert offload), `GPU KV cache size: <<FINAL_KV_TOKENS>>` tokens, capture **`<<FINAL_CAPTURE>>`**, `Using [] all-reduce backends … 'tp:0'` and `'ep:0'` (PyNccl off is a code default since `2bcc79abd6`), TP8/PP1, eager 0 (FULL_DECODE_ONLY) |
| boot time / probe time | `<<FINAL_BOOT_S>>` s / `<<FINAL_PROBE_S>>` s |
| runs | probe row `<<FINAL_RUN_IDS>>`; full matrix `<<FINAL_MATRIX_RUN_IDS>>`; numerics `<<FINAL_NUMERICS>>` |

`<<FINAL_PROVENANCE_NOTES>>`

### 17.5 Final L3 matrix (full matrix; S1–S4, P1, M2/M4/M8)

Cell definitions are frozen in `bench/l3_e2e.py` (`notes/29` §B.3): S1 512/256, S2 4096/256,
S3 32768/256, S4 131072/256, P1 131072/1, M2/M4 131072/256 at 2/4 streams, M8 32768/128 at 8
streams; 3 reps + 1 discarded warmup. "pure step" = median ITL after the last >200 ms
interleaved-prefill stall over streams and reps (`notes/29` §A.4) — this is the decode engine
capability; the wall aggregates of M2/M4/M8 are prefill-admission-bound and are not serving
throughput (`notes/29` §P.6). "Before" is the §16 matrix (12-14 ~22:00, shipped config);
"final" is `<<FINAL_MATRIX_RUN_IDS>>`.

| cell | before (12-14 22:00, §16) | final (round-2 canonical) | delta |
|---|---|---|---|
| S1 512/256 | TTFT 492.9 ms · TPOT 22.06 ms · decode **45.50 t/s** · prefill 1038.7 t/s | TTFT `<<FINAL_S1_TTFT_MS>>` ms · TPOT `<<FINAL_S1_TPOT_MS>>` ms · decode `<<FINAL_S1_DECODE_TS>>` t/s · prefill `<<FINAL_S1_PREFILL_TS>>` t/s | `<<FINAL_S1_DELTA>>` |
| S2 4096/256 | 2457.0 ms · 22.50 ms · 44.63 t/s · 1667.4 t/s | `<<FINAL_S2_TTFT_MS>>` · `<<FINAL_S2_TPOT_MS>>` · `<<FINAL_S2_DECODE_TS>>` · `<<FINAL_S2_PREFILL_TS>>` | `<<FINAL_S2_DELTA>>` |
| S3 32768/256 | 20 461 ms · 22.88 ms · 43.88 t/s · 1601.4 t/s | `<<FINAL_S3_TTFT_MS>>` · `<<FINAL_S3_TPOT_MS>>` · `<<FINAL_S3_DECODE_TS>>` · `<<FINAL_S3_PREFILL_TS>>` | `<<FINAL_S3_DELTA>>` |
| S4 131072/256 | 85 641 ms · 24.11 ms · 41.64 t/s · 1530.5 t/s | `<<FINAL_S4_TTFT_MS>>` · `<<FINAL_S4_TPOT_MS>>` · `<<FINAL_S4_DECODE_TS>>` · `<<FINAL_S4_PREFILL_TS>>` | `<<FINAL_S4_DELTA>>` |
| P1 131072/1 | 85 759 ms · prefill 1528.4 t/s | `<<FINAL_P1_TTFT_MS>>` ms · `<<FINAL_P1_PREFILL_TS>>` t/s | `<<FINAL_P1_DELTA>>` |
| M2 pure decode | 29.9 ms step · 66.9 t/s pure agg (wall 2.833 t/s) | `<<FINAL_M2_PURE_STEP_MS>>` ms · `<<FINAL_M2_PURE_AGG_TS>>` t/s (wall `<<FINAL_M2_WALL_TS>>` t/s) | `<<FINAL_M2_DELTA>>` |
| M4 pure decode | 36.9 ms · 108.3 t/s pure agg (wall 2.872 t/s) | `<<FINAL_M4_PURE_STEP_MS>>` · `<<FINAL_M4_PURE_AGG_TS>>` (wall `<<FINAL_M4_WALL_TS>>`) | `<<FINAL_M4_DELTA>>` |
| M8 pure decode | 63.0 ms · 127.0 t/s pure agg (wall 5.859 t/s) | `<<FINAL_M8_PURE_STEP_MS>>` · `<<FINAL_M8_PURE_AGG_TS>>` (wall `<<FINAL_M8_WALL_TS>>`) | `<<FINAL_M8_DELTA>>` |
| churn b1/b2/b3/b4/b5/b6/b7/b8 (decode-batch ladder, if run) | 21.8 / 27.9 / 33.9 / 34.4 / 54.5 / 54.8 / 55.2 / 55.6 ms (arm A, `notes/36` §6.5.1) | `<<FINAL_CHURN_ROW>>` | `<<FINAL_CHURN_DELTA>>` |

`<<FINAL_MATRIX_NOTES>>`

**Scorecard vs the llama.cpp yardstick (same weights, same box** — `pp512 857`,
`pp4096 2190`, `pp131072 1728`, `tg128 46.2 / 41.5 / 35.3 t/s at 0/32k/128k`**)**: `<<FINAL_SCORECARD>>`

---

## 18. Where the time goes now (round-2 state)

All of §18 is measured on the round-2 shipped config. Ownership: **`notes/37` (rev 5.4) §5 owns
the decode budget**, `notes/33` §9 **owns the prefill family table**, `notes/35` **owns the
decode trace**; where they overlap, the note that owns the line is named. Revs 5.1–5.4 of
`notes/37` folded in the `ar-fuse` census (`notes/45`), `profile-decode`'s trace, and
`gdn-outproj`'s L1; §5.1's family map is still marked **provisional** by its own author.

### 18.1 Decode: the step is four comparable blocks, not one kernel

Budget for one decode step (rank 0, FULL-graph replay; `notes/37` §5, `notes/35` §1; trace
`busy_adj` is 3–6 % above the unprofiled step because the profiler is on):

| budget line | c1 | c4 | c8 | source |
|---|---:|---:|---:|---|
| **unprofiled step** (canonical) | **21.433** | **34.53** | **55.58** | `kfusion-gdn`; c4 = reval2 |
| trace `busy_adj` | 22.83 | 35.56 | 58.73 | FULL-graph trace, median steady step |
| **collective bucket** (skew-corrected) | **6.07** (26.6 %) | **7.23** (20.3 %) | **11.51** (19.6 %) | 99 nccl nodes = 98 ARs + 1 logits AG |
| — 96-AR chain L1 (transfer-only floor) | 3.53 | 4.63 | 7.57 | `ar-fuse` in-graph L1 |
| — peer-arrival / replay skew | 2.54 | 2.60 | 3.94 | trace minus chain |
| **HBM at roof** for the shipped byte set | **3.60** | **5.28** | **9.22** | 2.766 GB/token (c1); 7.094 GB/step (c8, MULTIVEC) at 769 GB/s |
| **HIP-graph node floor** | 2.5–2.6 | 2.5–2.6 | 2.8 | 1.26–1.41 µs/node × ≈1.2–1.5 k (c1) / 1.5–1.8 k (c8); smallest real GEMV node 3.74 µs |
| residual = unprofiled − collective − HBM | 11.77 | 22.02 | 34.85 | |
| …of which node floor | 2.6 | 2.6 | 2.8 | |
| **kernel block** | **9.17** | **19.42** | **32.05** | |
| implied effective BW of the kernel block | 302 GB/s | 209 GB/s | 221 GB/s | (27–39 % of the read roof) |

**The collective line, in full.** At TP8 there are **99 collective nodes/step = 96 layer
all-reduces + 1 embedding all-reduce at idx 0 + 1 PLE all-reduce at `model.layers.1.ple` + 1
logits all-gather** (idx 98, `grid=[2,1,1]`, 87.8/159.5/273.6 µs — last-token logits only)
(`notes/37` rev 5.2; `notes/45` §2). Per-node medians: **steady idx 31–97 = 46.2 / 56.8 / 97.2 µs;
early idx 1–30 = 75.0 / 90.9 / 125.2 µs**; the embedding AR at idx 0 carries the **13.3 / 17.6 /
13.5 ms** launch skew (removed as `skew` in the trace). The bucket therefore splits into
**transport 3.53/4.63/7.57 ms** (what a faster collective can remove) and **skew
2.54/2.60/3.94 ms** (peer-arrival/replay alignment — a stream-ordering lever, not transport).
The `ar-fuse` chain L1 is the floor; the real step pays ~10–19 µs/call of skew on top.

**The kernel families** (`notes/37` §5.1, skew-corrected medians; provisional classification):

| family | c1 ms (%) | c4 ms (%) | c8 ms (%) | calls c1→c8 | read |
|---|---:|---:|---:|---:|---|
| collective | 6.07 (26.6) | 7.23 (20.3) | 11.51 (19.6) | 99 | 98 ARs + 1 AG; §18.1 |
| gemm_dense | 6.09 (26.7) | 8.28 (23.3) | 12.44 (21.2) | 352→352 | GDN in-proj grouped (0.62→1.83), QSA/lm_head/shared-expert Q8 GEMVs, **+ the 36-call fp16 rocBLAS `Cijk…HHS` GEMM at 105–110 µs = 3.78 / 3.77 / 3.97 ms — batch-independent, attributed to GDN `out_proj`**; c8 also 12-call `triton_matmul` 1.35 ms (QSA indexer) |
| hc | 3.18 (13.9) | 5.76 (16.2) | 11.50 (19.6) | 292→580 | HC mixes: **1.9×** its c1 byte roof (1.694 ms), **3.4×** at c8 (fp16 2-pass); 11.50 ms = the HC L1 11.837 ms ✓ |
| norm_elem | 3.42 (15.0) | 4.09 (11.5) | 5.32 (9.1) | 811→1171 | RMSNorm/residual/quantize elementwise; **4.2–4.5 µs/call = latency floor** |
| moe_expert | 1.27 (5.6) | 3.48 (9.8) | 7.95 (13.5) | 144 | routed experts: **2.6×** c1 roof (0.489 ms), **2.0×** c8 roof (3.91 ms for 80 routes); c8 `moe_q8_0` (48+48 calls) + weighted sum |
| gdn | 0.69 (3.0) | 3.99 (11.2) | 4.26 (7.3) | 72 | GDN core (conv/scan/recurrence) |
| attention | 0.93 (4.1) | 1.70 (4.8) | 2.75 (4.7) | 98 | QSA sparse attend + indexer |
| other | 0.84 (3.7) | 0.79 (2.2) | 0.83 (1.4) | 66 | incl. `topkRank` 0.759 ms (48 calls) |
| fill | 0.24 (1.0) | 0.23 (0.7) | 0.62 (1.1) | 57→152 | fills negligible on decode |
| moe_route | — | — | 0.38 (0.7) | 48 | routing at c8 |
| ple | 0.03 | 0.04 | 0.04 | 5 | |
| **busy_adj total** | **22.83** | **35.56** | **58.73** | 1996→2787 kernels | |

**One-line diagnosis (trace):** at c1 the step is **28 % collectives + 17 % HBM + 12 % nodes +
43 % kernel execution** (gemm_dense 27 %, norm_elem 15 %, hc 14 %, moe 6 %); at c8 it is
**21 % collectives + 17 % HBM + 5 % nodes + 58 % kernel execution** (gemm_dense 21 %, hc 20 %,
moe 14 %, norm_elem 9 %, gdn 7 %). The step is **kernel-execution- and collective-bound, not
launch-bound** (the node floor is 11 % at c1 and 5 % at c8).

*Caveat on the family split (kept, not silently resolved):* `_hc_gemv_wide` is classified in
`gemm_dense` in `notes/37` §5.1 (hc = 11.50 @c8, matching the HC L1 11.837) but in HC in
`notes/35` §5 (HC + hc_gemv = 13.41 @c8). The 1.91 ms `_hc_gemv_wide` is the difference;
the budget line (kernel block 32.05 ms) is identical either way. `notes/37` rev 5.4 owns the
budget; `notes/35` owns the trace and its family table is explicitly provisional.

### 18.2 Prefill: the 4096-token step, resolved into families

The 4096-token prefill is **2452.8 ms unprofiled TTFT** at the round-2 base
(2457.8 ms = 1666.5 t/s on the scoreboard row; `notes/33` §9.2 control), i.e. **1667 t/s vs
llama.cpp's 2190** on the same box. `profile-decode`'s P4 trace (one 4096-token prefill, one
output token) has **3519 kernels on one stream, busy_sum 2782.3 ms, span 3109.0 ms**; the
skew-corrected **honest device time is 2444 ms** (`notes/33` §9.1: replacing all 99 collectives
by their 2.24 ms median gives 2782.3 − 560.6 + 99 × 2.24 = 2443.6 ms ≈ unprofiled 2452.8 ms,
0.4 %). `notes/33` §9 **owns this table**:

| # | family | trace GPU ms | honest ms | share | calls | key kernels (calls × ms) | efficiency vs own roof |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | **expert MoE** | 630.1 | 630 | **25.8 %** | 674 | `moe_q8_0<true>` 48×7.30=350.3; `moe_q8_0<false>` 48×3.65=175.2; `moe_weighted_sum` 21.6; `silu_and_mul_quantize` 18.3; `quantize_q8_1` 56.6; align/topk 6.5 | w1+w2 45–48 % of 769 GB/s byte roof; L1 601 ms (+5 %) |
| 2 | **rocBLAS fp16 GEMMs** | 610.0 | 610 | **25.0 %** | 337 | **HC down+inject 354.7 (97×3.66) + HC up 145.1 (96×1.51) = 499.8 (20.4 %)**; router 46.3 (48×0.96); GDN out_proj 40.8 (48×0.85); shared-expert fp16 23.1 (48×0.48) | HC down 7.7 TF vs L1 13.3 TF; HC up 17.8 TF (67 % roof); router 11.1 TF |
| 3 | **QSA attention** | 312.7 | 313 | **12.8 %** | 98 | **`_qsa_sparse_paged_gqa_splitk` 12×24.65 = 295.8**; `_qsa_mqa_paged_rows` 12×1.03; indexer/prepare ~4.5 | **0.78 TF useful / 1.08 TF padded = 3–4 % of fp16 peak**, issue efficiency ~17–20 %, spill+latency bound |
| 4 | **Q8 dense MMQ (gguf)** | 313.1 | 313 | **12.8 %** | 292 | `mul_mat_q8_0<false>` 217×1.30=283.1; `<true>` 72×0.41=29.7 | ~12.6 TF = 73–84 % of the measured 15–17 TF MMQ → near own roof |
| 5 | **all-reduce** | 560.6 | **222** | **9.1 %** | 99 | `ncclDevKernel_Generic_4`; 21 MB payload per AR × 96 | ~6–8 GB/s ring; structural (TP8, 2/layer); 560.6 is profiling skew |
| 6 | **GDN chunked** | 213.2 | 213 | **8.7 %** | 312 | `chunk_gated_delta_rule_fwd_kernel_h` 36×4.14=149.0; `recompute_w_u` 28.2; `chunk_fwd_kernel_o` 17.5; merge 5.2; kkt 4.6; sigmoid_mul 6.3 | ~0.4 TF/GPU (~1 % peak) — second-worst |
| 7 | **HC elementwise** | 94.0 | 94 | **3.8 %** | 290 | `_hc_combine_norm` 95×0.70=66.8; `_hc_gate_mix` 97×0.26=25.3; `_hc_silu` 1.6 | combine_norm ~480 GB/s (62 % roof) |
| 8 | fill/zero | 19.1 | 19 | 0.8 % | 517 | `FillFunctor<half>` 470×39 µs=18.5 | **retracts the "2.9 % fills" claim** |
| 9 | elementwise/copy | 18.6 | 19 | 0.8 % | 683 | copy/index/vec | |
| 10 | gdn conv/scan | 4.8 | 5 | 0.2 % | 73 | causal_conv1d 2.8, post_conv 2.0 | |
| 11 | PLE | 2.9 | 3 | 0.1 % | 6 | `_ple_conv` 1.9, `_ple_gate` 0.7; its `ple_key` GEMM 16.8 ms sits in the Q8-dense row | |
| — | norm/rope/sampling/other | 3.3 | 3 | 0.1 % | ~86 | | |
| | **total** | **2782.3** | **2444** | 100 % | 3519 | | |

The 65 % "unattributed" of the earlier draft is therefore resolved into **MoE 25.8 % + rocBLAS
fp16 25.0 % (HC 20.4 %) + QSA 12.8 % + Q8 dense 12.8 % + AR 9.1 % + GDN 8.7 %**, not one
unknown. **Three items are >300 ms: MoE w1 (`moe_q8_0<true>` 350.3), HC down+inject (354.7) and
QSA split-k (295.8)**. The historical "HC trace 499.8 vs L1 335.9 ms = +49 %, unresolved"
(`notes/35` §0 item 6) was **resolved afterwards** to one GEMM call form — the engine's
`F.linear(x, W[336,10240])` picks `MT128x64x16_SE` (7.7 TF) while a row-major `[10240,336]`
operand picks `MT128x128x16_SE` (11.4 TF) — i.e. a B-operand layout/call-form gap worth
~147 ms (6.0 %), and the `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` fix is §17.3
(`docs/gfx906-notes/42_hc_opt.md` §11; `notes/33` §9.5/§10.4; folded in `notes/37` rev 5.3).

### 18.3 Ceilings (measured or arithmetic from measured constants)

**Decode** (`notes/37` §8; rank 0, c8, aggregate = 8 tokens / step):

| assumption | bytes/step/rank | ms | aggregate t/s | attainability |
|---|---:|---:|---:|---|
| all dense weights + HC read once, 74 distinct expert routes, activations ×8 | 5.570 GB | 7.24 | **1105** | partly unreachable: dense charged at 0.96 ms vs the **4.6–5.1 ms measured read-once floor** (+3.6–4.1 ms); HC-once needs an 8-row Q8 kernel (below gate) |
| + 96-AR chain transfer floor (7.57 ms) | 5.570 GB | 14.81 | 540 | transfer-only lower bound — not the real-step cost |
| + **real-step trace collective** (11.51 ms) | 5.570 GB | 18.75 | **427** | the wall of the current collective structure |
| + read-once dense only, HC ×2 (today's byte set), trace collective | 7.094 GB | 20.73 | 386 | today's kernel set, byte-roof only |
| weights fully shared incl. experts (top-10 makes this non-physical) | 3.159 GB | 4.11 | 1948 | not reachable |
| batch-1 equivalent | 2.766 GB | 3.60 | 278 | + trace collective 6.07 ms → **103** |

Measured at the round-2 base: **143.9 t/s at 8 streams** (55.58 ms) and **45.6 t/s at 1 stream**
(21.43 ms, AR-constrained c1 ceiling 103). The ~2.5× between ~350–360 t/s (dense charged at its
measured floor) and 144 is the **32 ms kernel block** (gemm_dense 12.44 incl. the 36-call `Cijk`
3.97, HC 11.50, moe 7.95, norm_elem 5.32, gdn 4.26, attention 2.75), the **21 % collective
share**, and the unreachable dense byte-roof term. Even a perfect engine cannot reach 1948
because top-10 routing makes expert reads per-token.

**Prefill** (`notes/37` §7④): the 4096-token gap to llama.cpp is ~586 ms (2453 vs 2190 t/s).
The measured prefill levers and their ceilings: HC down+inject call form ~−147 ms (6.0 %),
QSA sparse kernel 2× = ~−148 ms (6.0 %), GDN chunked up to −190 ms (7.7 %), dense two-plane
repack +3.57 % measured (~−88 ms, available but default-OFF), MoE bandwidth recovery ≤ +14 %
(~+350 ms) not attempted. **If levers 1–3 and 5 hit their measured ceilings:
2453 − (147+148+190+88) = 1880 ms → ~2180 t/s ≈ llama.cpp's 2190**, with the MoE recovery on
top. That is the honest prefill statement — it requires four levers to land simultaneously;
none of them alone reaches 1800 t/s.

### 18.4 The remaining gap, stated plainly

* **Decode c1.** 21.43 ms = 6.07 collective + 3.60 HBM + 2.6 nodes + 9.17 kernel. The single
  largest identifiable item is the 3.78 ms GDN `out_proj` rocBLAS GEMM (37 GB/s), L1-measured
  fixable to 0.325 ms (`notes/47`, e2e §17.3); after it, `norm_elem` 3.42 ms over 811
  latency-floor calls and `hc` 3.18 ms (1.9× its byte roof) are the next terms. The AR line is
  28 % of the step and only ~2.2 ms of it is transport (the rest is skew).
* **Decode c8.** 55.58 ms = 11.51 collective + 9.22 HBM + 2.8 nodes + 32.05 kernel. HC 11.50
  (3.4× its byte roof), gemm_dense 12.44 (3.19 multivec + 1.83 grouped + 1.35 triton indexer +
  3.97 Cijk), MoE 7.95, norm_elem 5.32, GDN core 4.26. The dense weight-sharing lever is
  **closed** (MULTIVEC banked it; a perfect wide kernel adds ≤0.5 ms — `docs/gfx906-notes/43_wide_gemv.md`
  §9.4), so the remaining c8 work is kernel geometry and the collective line, not more
  weight-sharing.
* **Prefill.** 1666.5 t/s at the round-2 base (2457.8 ms) vs llama.cpp 2190: the levers in
  §20 are worth ~−573 ms combined at their measured ceilings; the round's adopted prefill
  levers are in §17.3 and the final number is in §17.1/§17.5.

---

## 19. Closed leads, negative results, and retracted claims

Half the value of the night is what was ruled out. Every row below was measured; "closed" means
the pre-registered gate was not met or the mechanism was shown to be impossible — none of these
should be re-proposed without a new mechanism. Numbers are as measured; the "note" column owns
the detail.

### 19.1 Closed leads

| # | lead | measurement | verdict | note |
|---|---|---|---|---|
| 1 | **MoE wide-token-tile prefill kernel** (tile 32/64 for Q8_0 grouped GEMM) | M=4096: shipped tile-8 chain 12.52 ms/layer vs tile-32 17.88 (**1.43× slower**) and tile-64 13.93 ms; w1 7623 → 9192 / 6962 µs; M=512 2238 → 5441 / 5324 µs; M=2048 6851 → 11161 / 7375 µs. **Bitwise identical** (maxabs 0.0) at every M — a pure reschedule, so the loss is scheduling, not semantics | **NO-GO**; no e2e boot spent; patch left default-OFF/unmerged (`VLLM_GFX906_MOE_PREFILL_TOKEN_TILE`, `scratch/wt-moerepack`); only 64-hot-expert routing would win, which the model's router does not produce at 4k | `notes/33` §3/§4/§5 |
| 2 | **"fills are 2.9 % of prefill"** | the trace that showed it (`/tmp/p8d`) is the **2-layer `qwen4exp-dummy`** model (hidden 256, 4 experts, `--load-format dummy`, TP2, 512-token batches), not the 48-layer real model; real path fills are **14.8 ms** (L1, `Y.zero_` in the MoE op) / **19.1 ms** (P4, `FillFunctor<half>` 470×39 µs) = **0.6–0.8 %**; decode fill 0.24/0.23/0.62 ms | **retracted**; fills are not a lever at either stage | `notes/33` §3.4/§5, `notes/37` §7⑤ |
| 3 | **Wide Q8 GEMV** (weight-sharing one weight read for the 8-row batch) | on the real TP8 shard mix the dense read-once cost is **4.6–5.1 ms**, not the 0.96 ms byte-roof: shipped 8× stream **9.38**, `C_MULTIVEC8` (in tree) **5.07**, `C_WIDE8` **6.17** (worse than multivec), `C_WIDE8R2` 5.28, best `C_WIDE8V4` **4.78**, fork repacked `F_GEMV` 4.60. Cause: 82 % of bytes are in N ≤ 1536 shards → 192–384 waves on 60 CUs = launch/occupancy-bound, not bandwidth-bound; L2 amplification was not the binding constraint. e2e difference to MULTIVEC ≤ **0.5 ms** | **NO-GO**; kernel correct (`maxrel ≤ 4.9e-4`) but not faster; do not enable `VLLM_GFX906_Q8_MULTIVEC_WIDE`; ledger lever ① restated: dense weight-sharing is **≤4.7 ms e2e total, ≤0.5 ms beyond MULTIVEC** — the "330–437 t/s via lever ①" reading is withdrawn | `docs/gfx906-notes/43_wide_gemv.md` §0/§9, `notes/37` §7① |
| 4 | **HC Q8 decode** (dp4a up-gate; `VLLM_QWEN4EXP_HC_Q8`) | 97-mix chain: fp16 4-row 5.679 ms; Q8 v1 5.252; Q8 v2 (dp4a) 5.575 → **−0.10 ms at M=4** (gate 1.5 ms); single 8-row pass 9.906 vs 11.819 → **−1.91 ms at c8** (at the gate, not through it). Down-projection halves (27.9 → 14.1 µs, 1.98×); up-gate is geometry-bound (2560 CTAs × 1 output column; dp4a 35.7 µs vs fp16 25.2 µs). Quality is not the obstacle (activation-quant error 3.3–3.5e-4). **Prefill Q8-MMQ is 1.77× slower** (595.2 vs 335.9 ms) → no prefill reroute; HC prefill stays fp16 | **dropped / default-OFF**; below the land gate; one more build (split down/up + 8-row template) is the only path to −2.5…−4.5 ms, not attempted | `docs/gfx906-notes/42_hc_opt.md` §0/§10.5, `notes/33` §10.4, `notes/37` §7① |
| 5 | **TP2×PP4 / TP4×PP2 shard layout** | **B boot FAILED**: load OK 15.81–16.16 GiB/rank zero-offload, capture FULL 2/2 (4–6 s) OK, KV 3,623,481 tokens (13.82×; caveat: exactly 4× the ~0.94 M expected from 11.55 GiB, matches `pp_size` → token accounting unverified — do **not** quote 6.2× concurrency), PP warmup materialised, then all 8 workers hung in `qwen_triton_warmup` "Warming up Qwen GDN Triton kernels"; GPU4 pinned 100 %, other 7 idle, no traceback, no dmesg reset; killed 00:18:28 (562 s of a 900 s budget). Eager would re-enter the same unconditional `kernel_warmup()` path — prediction, not run. **P2P matrix** (corrected): 64 MiB same-switch 28.174 vs cross 26.973 GB/s = **+4.5 %** (z=+141.6), but **5 KiB flat 0.995×** (26.69 vs 26.82 µs) and 1 MiB/64 KiB same-switch 2–4 % *slower* | **INVALID** (B never answered) → **TP8 stands**; topology argument for TP2×PP4 dead as a bandwidth argument; what survives: rank-count collective latency and replicated-tensor traffic (throughput, not c1 TTFT); retry only after the GDN warmup wedge is fixed (−4.2…−4.5 GiB/rank and +61 % KV memory/rank were measured) | `notes/44` §3/§4.4/§5 |
| 6 | **AR 96→48 by concatenating attn+MoE payloads** | the two payloads per layer are not independent: `AR_attn(l) → HC combine_and_mix → MoE → AR_moe(l) → HC+attn(l+1)` is a strict serial chain; concatenation would feed the MoE an unreduced attention output — different math, not rounding. Hypothetical price if legal: 1.72 ms c1 / 3.72 ms c8 (in-graph L1) | **dead**; no pairing/reordering of the 96 is legal | `notes/45` §0/§3, `notes/37` §7③ |
| 7 | **NCCL_ALGO=Tree / Simple (env-only collective win)** | eager 5 KB: default Ring **83.84 µs**, Tree **83.52**, Simple **137.20**, Tree+Simple **119.68**; at 10 MB Tree 1380 vs 939 µs | **dead end**; no free NCCL env win; matches `profile-decode`'s sweep | `notes/45` §0/§4, `notes/35` §3 |
| 8 | **Push-8 custom AR** (`VLLM_GFX906_CUSTOM_AR_PUSH=1`) | **L1 timing INVALID**: in a spawned process `import vllm` degrades the RCCL group 10–10,000× (5 KB AR 87.5 µs → 1.48 s; push-8 242–247 ms), independent of flag and import order; the in-graph arm had a one-rank spin. **Correctness valid**: order-exact vs deterministic rank-order fp32-accumulate reference (`torch.equal`), all 8 ranks bit-identical, ≤1 fp16 ULP vs RCCL (`max|push−ref|` 3.39e-3 @5 KB, 3.88e-3 @10 KB). **E2E NOT MEASURED**: the env-ON boot engaged the custom path at init (`push-based one-shot on 8 PCIe ranks`, `Using ['CUSTOM']`) but never reached a forward — weight loading was **disk-bound on a cold page cache** (PLE host phase 173 s vs 31 s; 4.4 weights/s vs 52/s); aborted 01:03 | **NOT MEASURED, default-OFF**; no evidence of an AR defect (no push kernel ran in-engine); transport-only headroom is ~2.2 ms c1 / ~5.3 ms c8; retry needs pre-warmed shards (§8.4) — **`<<AR_RETRY_RESULT>>`** | `notes/45` §0/§7/§8/§9 |
| 9 | **Breakable CUDA graphs + FULL_AND_PIECEWISE** | capture failed at `Capturing CUDA graphs (PIECEWISE): 0/13`, 2m13s in: `breakable_cudagraph.py:398 _capture` → `qwen4_exp/amd/model.py:331 linear_attn` → `gdn_linear_attn.py:1128` → `fla/ops/chunk.py:212` → `fla/ops/cumsum.py:210` → **`fla/ops/index.py:29 prepare_chunk_indices`: `triton.cdiv(prepare_lens(cu_seqlens), chunk_size).tolist()`** → `RuntimeError: Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned`. Not OOM (0.07 GiB captured), deterministic, every prefill-bearing batch hits it; a coarser grid cannot help. Escape `VLLM_QWEN4EXP_GDN_CHUNK_PREFILL=0` changes the prefill algorithm → not a fair test | **blocked, not a null** — the piecewise/prefill-graph lever is untested until the host sync is hoisted out of the captured region (static chunk indices per captured shape or a break point at the GDN op); no retry spent | `notes/36` §6.5.2/§6.5.4 |
| 10 | **MTP** (old verdict "−26.4 % / −32.4 %, real loss, reject") | **the old A/B never booted the MTP arm on the shipped config**: `bench/ab_l3.py:276-288` applied `--extra-flags` to all arms and then **overwrote** the `mtp2` arm's flags, discarding the cudagraph block; base arm resolved `mode=NONE, FULL_DECODE_ONLY, [1,2,4,8]`, MTP arm `mode=VLLM_COMPILE, FULL_AND_PIECEWISE`, capture sizes up to 48 — so "−26 %" compared MTP-on-arm-A (33.6 t/s) against base-arm-B (45.7 t/s), i.e. it folded three config deltas into "MTP". The other three arms were audited clean (`repack`, `moe_ladder`; `tp` never ran result). Clean re-test: one boot `mtp-retry` on the two-flag base + `-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8] --speculative-config {"method":"mtp","num_speculative_tokens":2}` on the fused 178 GiB MTP GGUF | **`<<MTP_BOOT_RESULT>>`** — decision rule pre-registered in `notes/41` §3.6 (win: `dec_c1` > baseline +5 % and `L ≥ 1.5` with FULL graphs; c8 step > 56.5 ms → single-stream win only; `L < 1.3` → model failure; lower with FULL + `L ≥ 1.5` → real loss; no FULL capture → stop). KV caveat for MTP rows: lookahead slots cost ~24 % of the pool (451 k vs 585 k tokens @262144) | `notes/41` §1/§2.2/§3.6/§4/§5–§6, `notes/40` §4.1 |
| 11 | **QSA c8 "fused-path fallback"** (`≤4→≤8` guard) | the native `run_qsa_decode` path is disabled at **all** M in the shipped env: `qsa.py:769-770` requires `VLLM_GFX906_QSA_FUSED_PREPARE != "0"` but the shipped env sets `=0`, and `qsa.py:886-898` additionally requires `not is_current_stream_capturing()` while decode is FULL-graph replay; the trace has the **same 8 kernel names and same 98 calls/step at c1/c4/c8** (only durations scale). The `notes/31` §9.5 `attn_done` c4→c8 delta is 4 extra rows through the generic chain, not a fallback premium. **The real c8 regression** was the 12-call indexer projection: `LLGemm1` 6.7 µs (c1) → `_small_m_gemv` 13.3 µs (c4) → **`triton_matmul` 112.3 µs (c8)** = 1.35 ms (handled by `notes/48`, §17.3) | **dead as framed**; do not build a ≤4→≤8 guard arm; a native-fused arm needs `QSA_FUSED_PREPARE=1` (TP8 unproven — the `=0` was a TP4 shape-assert workaround), `<=8`, capture-safety or eager-only, and a numeric gate — its own phase | `notes/35` §5, `notes/46` §0.7, `notes/31` §9.5 |
| 12 | **MoE expert de-duplication** (merge duplicate routes) | routed experts contribute 3.008 GB/step at c8 but only 0.225 GB (7.5 %) is removable by de-duplication; at most **≤0.4 ms** (0.41 ms priced) | **dropped**; not worth a kernel change | `notes/37` §7②, `docs/gfx906-notes/43_wide_gemv.md` §1.3 |
| 13 | **MoE 144→96 launches** (merge w1/w2 or experts) | waves are already large (w13 `960` blocks = 1920/2400 wavefronts at c1; w2 `12800` blocks at c1): consolidation adds no waves and saves only 48 graph nodes ≈ **0.06–0.18 ms** | **dropped**; not worth a build | `notes/46` §0 item 4/§3 |
| 14 | **HC 3-kernel → 1 fusion** | N→D→U is a hard cross-CTA dependency → grid-wide barrier; 194 barriers × 1–3 µs ≈ the 194 launches saved (0.3–1.1 ms), with deadlock risk | **rejected on arithmetic**; not attempted | `notes/21` 22:50 |
| 15 | **Router as a prefill lever** | router 46.3 ms = **1.9 %** of prefill (48×0.96 ms = 11.1 TF, near its own roof) | **not a prefill lever**; its 240 MiB/token cost is a decode problem | `notes/33` §9.3 |
| 16 | **Launch-count / "~2000 launches × 5.9 µs" ledger line** | current tree: **≈1.2–1.5 k launches at c1 / ≈1.5–1.8 k at c8**; the smallest real GEMV node measures **3.74 µs in-graph**, not the 1.26 µs `fill_` node floor; graph replay is **not node-bound** (2.5 ms node floor vs 21.5 ms step) | **stale line retired**; the remaining block is kernel execution/latency, not dispatch; "11.85 ms c1 residual = launch overhead" is wrong | `notes/46` §0.5/§1, `notes/35` §2/§0 |

### 19.2 Numbers that were corrected or withdrawn this round

| claim (as first written) | correction | owner |
|---|---|---|
| fills = 2.9 % of prefill (72 ms) | **0.6–0.8 %** (15–19 ms); the 2.9 % trace was the 2-layer dummy model | `notes/33` §5, `notes/37` §7⑤ |
| QSA split-k ≈ 0.52 TF / 12.9 GFLOP/layer, 1–2 % of peak, "up to ~280 ms headroom" | FLOPs were **2× low** (PV dot dropped): **19.34 GFLOP/rank/layer useful** (25.8 all-pairs), **0.78 TF useful / 1.08 TF padded = 3–4 %** of the 26.4 TF roof; headroom ~3–4×, not ~30×; launch-config ceiling **1.99×** | `notes/49` §0, `notes/33` §9.3, `notes/37` §7④ |
| HC prefill "L1 335.9 ms vs trace 499.8 ms, unresolved +49 %" | resolved: the engine's `F.linear(x, W[336,10240])` selects the slow `MT128x64x16_SE` tile (7.7 TF); row-major B / `x @ W.t().contiguous()` selects `MT128x128x16_SE` (11.4 TF L1; 13.2 TF ceiling); worth **~−120…−147 ms** (see §17.3/§20) | `notes/35` §6 (open), `notes/33` §9.5/§10.4, `docs/gfx906-notes/42_hc_opt.md` §11 |
| "MTP is a real −26 %/−32 % loss" | **harness config drift** (see §19.1 #10); old verdict withdrawn in `notes/29` §5.2 and re-tested | `notes/40` §4.1, `notes/41` §2.2 |
| "push-8 AR flag makes weight loading 15–20× slower" (first hypothesis, 01:03) | **retracted**: cold page cache caused by `UNMAP_CHECKPOINT` at the previous clean shutdown (PLE 173 s vs 31 s; 4.4 vs 52 weights/s; `Cached` 127→80 GB, `MemFree` 225–310 GB); the flag adds no load threads/kernels | `notes/45` §8.3 |
| "P2P: 3.1 TB/s for a 64 MiB peer copy" | **harness bug**: `torch.cuda.synchronize()` with no argument syncs only the current device (GPU0); for 42/56 ordered pairs the copy ran on another device and the timer measured enqueue latency. Fixed with `sync_all()` (every device around each timed block); corrected run reproduces the 27–28 GB/s anchor; both artifacts kept, only the corrected one quoted | `notes/44` §3 |
| "the collective is exonerated" / "`VLLM_DISABLE_PYNCCL=1` predicted no-op" | wrong (brought forward from §14/`notes/26` §10): the PyNccl call path cost 13.3 s/call **inside the engine**; standalone microbenchmarks cannot veto an engine-only symptom (`notes/38` §8) | `notes/26` §10, `notes/27` §0.1, `notes/38` §8 |
| "KV cache size is boot-stable" | **±0.5 % boot-to-boot** on the same base/binary: 584,612 / 585,499 / 586,829 / 587,273; record per boot; never gate on equality | `notes/36` §6.5, `notes/38`, `queue_status.md` §8 |
| "~96 all-reduces/step" | **99 collective nodes/step = 98 ARs + 1 logits all-gather** (96 layer ARs + embedding AR idx 0 + PLE AR layer 1 + AG idx 98); the old 96-AR count omitted the embedding/PLE ARs and the AG | `notes/37` rev 5.2, `notes/45` §2 |
| "8-stream aggregate = wall-clock aggregate of the M8 cell" | cell-mean TPOT and wall aggregates are **prefill-admission-bound** (M8 wall 5.86 t/s); the decode engine capability is the **pure step** (`8 × 1000 / step`); wall aggregate must not be read as serving throughput | `notes/29` §A.4/§P.6 |

---

## 20. What is left

Ranked by measured headroom on the round-2 canonical config. "Headroom" is the arithmetic bound
from the owning note, not a promise; every item needs its own pre-registered A/B before adoption,
and a boot costs 3–5 min warm / 5–6 min cold. Nothing on this list is a >3 ms single-stream
decode win: the large weight-sharing and fusion levers were closed in §19.

| # | lever | measured headroom (bound) | how to attack | owner note |
|---|---|---|---|---|
| 1 | **AR transport + skew** | transport **~2.2 ms c1 / ~5.3 ms c8** (96-AR chain floor 3.53/4.63/7.57 vs trace 6.07/7.23/11.51); optimistically **~3.1 / ~6.5–7.7 ms** if a one-shot push also shortens early-node flag propagation; c8 ideal-byte ceiling 427 → 595 t/s (or 650–725 optimistic); **skew 2.54/2.60/3.94 ms** is a separate stream-ordering/replay-alignment lever | (a) push-8: fix the L1 harness (load `_C_custom_ar` directly or read the engine graph trace; do **not** `import vllm` in the worker), pre-warm the 6 shards, one warm env-ON boot vs a warm flag-OFF control on the same binary, gate c1 ≤20.0 / c8 ≤52 (`notes/45` §8.4); (b) skew: measure the idx-0 launch skew and early-node inflation vs replay order / stream ordering (`notes/37` §7③) | `notes/37` §7③, `notes/45` §9 |
| 2 | **Kernel-efficiency block (②)** | kernel block **9.17 ms c1 / 19.42 c4 / 32.05 c8** (302/209/221 GB/s effective vs 769 roof). After the pending GDN `out_proj` fix: **norm_elem 3.42 / 5.32 ms over 811/1171 latency-floor calls (4.2–4.5 µs each)**, **hc 3.18 / 11.50 ms (1.9× / 3.4× its byte roof)**, **moe 1.27 / 7.95 ms (2.6× / 2.0×)**, **gdn core 4.26 @c8**, attention 2.75 @c8 | (a) fuse the norm/elementwise/quantize glue (811 c1 calls, no weight traffic — the clearest count target); (b) kernel geometry for HC (down 176–385 GB/s; up-gate 2560 CTAs × 1 output column) and MoE; arithmetic: halving gemm_dense + norm_elem at c1 = **−4.8 ms → 16.6 ms (60 t/s)**; 25 % across the block = −2.3 ms → 19.1 ms (52 t/s) | `notes/37` §7②, `notes/35` §5.1, `notes/46` |
| 3 | **QSA / GDN multi-row kernels** | QSA prefill: after the 1.99× narrow-tile fix the remaining headroom is **+100–190 ms** (a BLOCK_M=16/32 masked kernel sharing one K/V tile across 16–32 rows × 3 heads computes 1.33× the FLOPs at 16–32× less K/V traffic/FLOP; at 4–8 TF that is 3.2–6.5 ms/layer vs 11.9 now); GDN chunked **up to −190 ms** (213 ms at ~0.4 TF ≈ 1 % of peak; `chunk_h` 149 ms — the 16x4 pin already addresses this one); GDN decode core 4.26 ms @c8 | (a) expose the indexer's group selection as a bitmask (or build a dense T×1024-bit mask = 512 KB @T=4096) and write a gfx906 fp16 flash-attention-style masked kernel with unchanged sparse numerics (`notes/49` §7); (b) sweep the other pinned FLA kernels (`chunk_o` 17.5, `kkt` 4.6, `solve_tril` 5.2 ms at stake; `gdn_pin_sweep_probe.py` pending a 1-GPU slot) and extend the override map | `notes/49` §7, `notes/33` §10.4/§11, `notes/37` §7④ |
| 4 | **Dense two-plane repack** | **+3.57 % prefill measured** (+~88 ms) on the canonical config; kernel +34…+55 % on the model's dense GEMM list, bitwise identical; flag `VLLM_GFX906_Q8_REPACK_MMQ=1` is **default-OFF and not in the canonical env** | add the flag to the canonical env, one `quick_probe --attach` (c1/c8 unchanged by construction; prefill is the only cell) and adopt if the ~+3.5 % reproduces; no code work | `notes/29` §5.2/§15.5, `notes/13`, `notes/37` §7④ lever 5 |
| 5 | **MoE bandwidth recovery (two-phase loader)** | MoE w1/w2 525.5 ms at **45–48 %** of the 769 GB/s byte roof; ceiling **≤ +14 % prefill (~+350 ms)**; the wide-token-tile route is closed (§19.1 #1), so this is the only remaining MoE-prefill lever | PR #21698's two-phase `load_tiles_q8_0` (VRAM→reg→LDS) targets the loader the repacked path already uses, but the single-phase loader is still used by the canonical dense MMQ and the MoE prefill kernels: L1 probe of the two-phase pattern on w1/w2; one boot only if L1 ≥ 3 % | `notes/33` §5/§6, `notes/37` §7④ lever 4 |
| 6 | **Prefill minor families** | HC elementwise **94 ms** (3.8 %; combine_norm 66.8 at ~480 GB/s = 62 % roof); GDN `out_proj` fp16 40.8 ms; router 46.3 ms; prefill AR 222 ms (structural, 99 × 21 MB) | fuse/narrow the HC elementwise chain (next contained target after the GEMM layout fix); not worth a dedicated boot alone | `notes/33` §9.2, `docs/gfx906-notes/42_hc_opt.md` §11.5 |
| 7 | **Scheduler policy arms (not run)** | admission-cadence policy (C `lpt1024`, F `interval2` + interactions D/G) was not run: B was the gate and failed on the FLA host sync. Predictions stand in `notes/36` §3; E (graph coverage) is orthogonal to C/F. This is a *scheduler policy* lever on mixed bursts, **not** a hardware or single-stream lever | if a policy slot ever runs: baseline = final canonical config, headline = mixed-2 short p99/p90 + ladder, `chunk_step_ms` as unchanged control; needs the `fla/ops/index.py:29` host-sync hoist first if piecewise graphs are wanted | `notes/36` §6.5.4 |
| 8 | **QSA native fused decode** | not a c8 fallback (retracted, §19.1 #11); a real native-fused arm is a separate phase: `QSA_FUSED_PREPARE=1` at TP8 (unproven; the `=0` workaround was a TP4 shape assert), guard `<=8`, capture-safety or eager-only, numeric gate | only after numeric/PPL validation at TP8; not a quick launch-count win | `notes/46` §0.7 |

---

## 21. How the work was run

The round's process changes were themselves a response to `notes/40` (the independent retro of
the first 29.5 h). Short version: **the unit of cost is a boot, the unit of evidence is an
in-engine A/B, and the unit of provenance is a scoreboard row.**

### 21.1 Cheap validation: `bench/quick_probe.py` (`notes/38`)

* **Cost model:** warm boot ≈ 3–4 min (75–250 s depending on page cache), cold ≈ 5–6 min;
  `quick_probe.py --attach` ≈ **16–40 s**; the canonical 3 cells = c1 step + prefill@4096 +
  c8 step, one discarded warmup, ~30–40 s after a boot. Full matrix ≈ 50 min → **milestone /
  publication only** (`notes/38` §1).
* **Ladder:** L0 correctness (CPU, seconds) → L1 kernel (1 GPU, 1–3 min) → L2 module →
  **L3-cheap** (`quick_probe`) → L3-full (`run_matrix.sh`). A change that is only L3-visible
  (scheduler, graphs, collectives, config) may skip L1; a kernel change may not skip L1
  (`notes/38` §2).
* **`--check`** compares a no-op row against the reference windows (pinned to `kfusion-gdn`:
  c1 21.433 ms ±10 %, c8 **band 54.5–56.5 ms**, agg 141.6–146.8, prefill 1666.5 ±10 %, TTFT
  492.6 ±10 %); a dirty serving tree refuses with exit 6; every row appends to
  `results/scoreboard.csv` with SHA, env_sha, env_delta, flags_delta, binary hash, `bin_stale`,
  KV tokens, capture, all-reduce backends (`notes/38` §4/§5).
* **Pitfalls made mechanical:** mixing the legacy `-cc.cudagraph_capture_sizes` with
  `decode_cudagraph_capture_request_sizes` raises `ValueError`; `--check` must not be passed on
  a config whose env is deliberately different (it will read out-of-band by design); the c8
  number is a band, not a point (boot-to-boot ±1–2 ms).

### 21.2 Two-lane GPU policy and the boot contract (`notes/34`)

* **ENGINE lane** = 8 GPUs exclusive, one boot at a time (a 188 GB load + one engine; two
  concurrent loads OOM and pollute both measurements). **PROBE lane** = 1–2 GPUs per agent,
  up to 4 concurrent, engine-free microbenchmarks (`notes/34` §1–§2).
* **Boot contract** (from `notes/40` §5): acquire the lock before booting; pre-register the
  decision the boot can change; **≤3 boots per hypothesis**; kill at **T+15 min** with no new
  information; handoff directly to the next owner (not via the lead); boot logs must record
  `Model loading took N GiB`, the presence/absence of `Estimated … offload`, and `GPU KV cache
  size`; a boot without those three lines has zero explanatory power (`notes/34` §4).
* **Result:** the round's engine chain ran end-to-end on this contract (A→E→B sched slot, the
  MTP clean boot, the env-ON arms, the final matrix); one boot (B, the breakable arm) failed
  in capture and is recorded as *blocked*, not as a negative result (§19.1 #9).

### 21.3 The pre-warm finding: every clean boot is cold for the next one

`VLLM_GFX906_UNMAP_CHECKPOINT=1` calls `posix_fadvise(DONTNEED)` on the GGUF shards at the end
of every **clean** shutdown (`release_gguf_checkpoint_mappings`, `gguf_loader.py:330`):
`released 6 checkpoint mappings, VmSize 416.7 → 240.7 GB`. The 175–188 GB checkpoint is dropped
from page cache, so the **next boot is cold** unless the exact GGUF set is pre-warmed.

| observation | warm boot (after pre-warm, e.g. `kfusion-gdn`) | cold boot (after a clean shutdown, e.g. AR attempt) |
|---|---:|---:|
| weight-load rate | 52/s (6,224 in 119 s) | 4.4/s (1,866 in ~7 min) |
| PLE host-table phase | 31 s | 173 s |
| load → `Model loading took` | ~50–61 s (warm) / 165 s (colder host) | not reached in >9 min |
| `Cached` vs the 175 GB checkpoint | ~177–205 GB | 127 → 80 GB (`MemFree` 225–310 GB) |

**Standing recipe:** before a timing-sensitive boot, pre-warm the exact GGUF set the boot loads
(`cat Qwen3.8-…-0000{1..6}-of-00006.gguf > /dev/null`, 188 GB in 2 m 12 s ≈ 1.4 GB/s; verify
`Cached` ≥ ~170 GB), or boot immediately after a boot that was killed before release. The
"20-minute slow load" of the first push-8 AR attempt was **this**, not the AR flag
(`notes/45` §8.3; `notes/36` §6.5; `queue_status.md` §8). Also recorded: **KV cache size is not
boot-stable** (±0.5 %: 584,612 / 585,499 / 586,829 / 587,273 on the same base) — record it per
boot, never gate on equality.

### 21.4 The evidence-grade rule (`notes/38` §8)

**When a symptom exists only inside the engine process, only an in-engine A/B is evidence.**
A standalone microbenchmark can falsify "the library is slow"; it cannot falsify "the engine's
call path is slow". The PyNccl case cost ~5 h: standalone it measured 43 µs, so it was declared
not the bottleneck — in-engine it was a fixed **13.3 s per call**, and one env var
(`VLLM_DISABLE_PYNCCL=1`) removed it. Fingerprint table adopted:

| symptom fingerprint | look first at |
|---|---|
| GPU idle + host CPU high + triton/compile artifacts growing | host-side compile (autotune / Inductor / JIT) |
| GPU idle + host blocked in synchronize + no compile | communicator / event / stream (in-engine A/B only) |
| GPU busy but throughput low | kernel config / bandwidth / occupancy (L1 microbench valid) |
| fixed multi-seconds per call, independent of payload | fixed overhead/timeout, not bandwidth |

### 21.5 Retro and the harness-bug guards (`notes/40`, `notes/41` §4)

* **Retro scorecard** (`notes/40` §0): 29.5 h audited, 95 documented boots, 15.3 h engine-alive
  (52 % of wall clock), ~48 % of boots decisive; best ROI = the cudagraph A/B (2 boots / 21 min
  → 3.53× decode); the three costly habits: a standalone number given veto power over an
  engine-only anomaly (~5 h), instrumentation that destroys attribution (device-wide
  `synchronize` markers), and **no provenance gate** — the MTP arm's missing flags put a false
  "MTP is a real loss" into the notes.
* **The `ab_l3.py` flag-overwrite bug and its guard** (`notes/41` §4.1): `--extra-flags` was
  applied to every arm and then the `mtp2` arm's `flags` were **replaced** with a string that
  omitted the cudagraph block; the documented invocation therefore booted the MTP arm on the
  rejected default config. Fix: `mtp2` no longer spells `--speculative-config` in its flags;
  the mtp block **appends**; and a new invariant `assert_extra_flags_survived(arms,
  args.extra_flags)` raises `SystemExit` if any arm's final flags lost a whitespace-separated
  `--extra-flags` token (plus an explicit `--speculative-config` check on `mtp2`). Verified
  CPU-only with `--dry-run` 16/16, including a simulated overwrite (guard fires) and the fixed
  plan (passes); the other three arms were audited from their `plan.json`/`cmd.sh`/boot logs:
  `repack` and `moe_ladder` clean, `tp` never ran a result.
* **The cold-cache misdiagnosis, retracted** (`notes/45` §8.3): the first push-8 AR boot was
  aborted on a "15–20× slower load with the flag ON" hypothesis; the cache evidence
  (`Cached` 127 → 80 GB, `MemFree` 225–310 GB, PLE 173 vs 31 s) and the next warm boot showed
  the previous *clean* shutdown had dropped the checkpoint. The retraction is recorded in
  `notes/45` §8.3 and the retry protocol in §8.4.
* **The P2P sync bug** (`notes/44` §3): the first pairwise matrix used
  `torch.cuda.synchronize()` with no argument, which syncs only the current device (GPU0);
  for 42/56 ordered pairs the copy ran on another device, so the timer measured enqueue latency
  and produced **3.1 TB/s** for a 64 MiB peer copy — physically impossible on PCIe 4.0 x16. The
  lead caught it from the raw matrix; the fix is `sync_all()` around each timed block plus
  56/56 checksum round-trips; the corrected run reproduces the 27–28 GB/s anchor and is the
  only one quoted (the invalid artifact is kept for the record).
* **Provenance discipline:** every scoreboard row records `utc, mode, ok, sha, env_sha,
  env_delta, flags_delta, dirty, binary_c, binary_mtime, bin_stale, csrc_dirty_since_build,
  step_c1, step_c8, agg, prefill, ttft, kv_tokens, capture, allreduce, tp, pp, …`. `bin_stale`
  means a **rebuild-requiring** change landed after the build (a commit or uncommitted edit
  under `csrc/` or a C/C++/build file); **Python-only** `vllm/` commits and docs do not stale
  the binary (`notes/38` §4, refined during the round: the earlier any-`vllm/`-commit rule would
  have false-alarmed `bin_stale=1` on Python-only default-OFF commits). A row with
  `bin_stale=1` and `csrc_dirty_since_build=1` really is older C++ than the tree — rebuild
  before publishing it as a reference. Docs-only commits may advance HEAD during a boot, so the
  boot row records the tree SHA at boot start and the `.so` hash separately; at final fill the
  final row's `<<FINAL_PROVENANCE_CELLS>>` are recorded in §17.4.
* **Still open as process debt** (`notes/40` §2/§3): the shipped config is still a multi-flag
  env block + flags + tree SHA rather than code defaults with witnesses; a mechanical
  effective-config diff between A/B arms (resolved `compilation_config`, env, `Using []`)
  should replace the by-eye check; and the git hooks / commit discipline (no `git add -A`,
  ≤5 MiB, docs-only commits) remain worth keeping.

---

## 22. Reproduce

Everything below runs from the workspace root, one engine at a time, with the 8 GPUs otherwise
idle. `<<FINAL_*>>` values are the final canonical row (§17.4); the historical baseline row is
`kfusion-gdn` in `results/scoreboard.csv`.

### 22.1 The canonical config (final, verbatim)

```bash
# env (call it FINAL_ENV; ';'-separated, passed to the container by bench/server_restart.sh):
export FINAL_ENV='<<FINAL_ENV_BLOCK>>'

# flags (call it FINAL_FLAGS; includes --tensor-parallel-size 8 and the frozen flags):
export FINAL_FLAGS='<<FINAL_FLAGS>>'
```

* model: `/home/powerfulghost/qwen38-flash-next/models/Q8_0/` — six shards
  `Qwen3.8-Flash-Next-Q8_0-0000{1..6}-of-00006.gguf`, 188.2 GB, 1224/1224 tensors mapped
  (`notes/09`); MTP rows use the fused 178 GiB
  `Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf`.
* image: `gfx906-py:v2` `sha256:a5c7b6498b2f8abfaf3979780f9a54c96ea74b0c5e1b9e31858bf307863df81f`.
* extension: `_C.abi3.so` `<<FINAL_SO_SHA>>`; tree HEAD `<<FINAL_HEAD>>`; engine sources
  `<<FINAL_ENGINE_COMMIT>>`.
* expected boot witnesses: `Model loading took 20.31 GiB` (or the recorded value), **no**
  `Estimated … offload` line, `GPU KV cache size: <<FINAL_KV_TOKENS>>`, capture
  `<<FINAL_CAPTURE>>`, `Using [] all-reduce backends … 'tp:0'` and `'ep:0'`, `TP8/PP1`,
  `eager=0`, resolved `cudagraph_mode=FULL_DECODE_ONLY` (no PIECEWISE pass).
* board precondition: `docker ps` shows no vLLM container; `rocm-smi --showuse --showmemuse`
  all 0 %; `git -C gfx906-vllm status --porcelain` empty; the six shards in page cache (§21.3).

### 22.2 Boot + canonical probe (one boot, ~4–5 min warm)

```bash
cd /home/powerfulghost/dsh_inference_optimize
export no_proxy=localhost,127.0.0.1,::1 NO_PROXY=localhost,127.0.0.1,::1
python3 bench/quick_probe.py --self-test                 # PASS 80/80, CPU-only
python3 bench/l3_e2e.py --self-test                      # PASS 16/16, CPU-only
bash infra/gpu_alloc.sh acquire 8 final-matrix 60        # lease; engine lane only
# (a) boot the final canonical server (or use the exact server_restart call from notes/29 B.2):
bash bench/server_restart.sh restart --label tp8final --port 8100 --gpus all \
  --log logs/ab/server-tp8final-8100.log --env "$FINAL_ENV" --flags "$FINAL_FLAGS" \
  --ready-timeout 1200
cat logs/ab/server-tp8final-8100.log.kv.txt               # KV tokens + all-reduce backends
# (b) the canonical 3 numbers from the live server (~16–40 s):
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --attach --port 8100
# (c) full L3 matrix (S1–S4, P1, M2/M4/M8; ~50 min, 3 reps + 1 warmup):
MATRIX_GPU_WINDOW=1 bash bench/run_matrix.sh \
  --base-url http://127.0.0.1:8100 --server-log logs/ab/server-tp8final-8100.log \
  --max-model-len 262144 --tag tp8final
# (d) tables: python3 bench/reval2_tables.py --arm tp8final   (metrics.json/tables.txt under results/)
# stop + release:
bash bench/server_restart.sh stop --label tp8final --port 8100
bash infra/gpu_alloc.sh release final-matrix
docker ps; rocm-smi --showuse --showmemuse                 # expect 0 containers / 0 %
```

Notes: `quick_probe.py` boot mode defaults to the two-flag adopted env (`kfusion-gdn` pin);
the final config's extra env flags are passed as `--extra-env`/`--env` or by editing the boot
block (use the verbatim string above, not a reconstruction); `--check` is only valid against the
reference row it is pinned to; the probe's `agg_c8` is `8 × 1000 / step_c8_ms` (pure decode),
never the wall-clock cell aggregate (`notes/38` §3, `notes/29` §A.4). The full matrix command
and per-cell split are in `notes/29` §B.3; the `--cell` split (`S1,S2` then `S3,S4` then
`M2,M4,M8,P1`) lets early numbers be reported before the long-context cells finish.

### 22.3 Reproduce the round's individual levers

Each is the same protocol with one env/flag delta; the row, the pre-registered gate and the
verdict are cited in §17.2/§17.3 and §19 (`notes/36` §6.5, `notes/46` §7, `notes/47` §6,
`notes/48`, `notes/49` §6, `docs/gfx906-notes/42_hc_opt.md` §11, `notes/33` §11, `notes/45`
§8.4). In short: boot the base config, `quick_probe.py --attach` (16–40 s), then boot the
delta (env-only or flag-only; one variable at a time), compare the same 3 cells + provenance;
kernel changes additionally require the L1/L0 gate and the numerics gate (PPL b1/b8, canary)
before any adoption. The authoritative per-row record is `results/scoreboard.csv`; the raw
traces/tables are under `results/` (`results/2026-12-14/`, `results/2026-12-15/`,
`results/kernel/`, `results/mixed/`, `results/quick_probe/`).

---

*End of §17–§22. §1–§16 above are the round-1 record; §15 is superseded by §16 for the
batch-5–8 decode/concurrency cells, and §16's shipped numbers are the round-2 start row in
§17.1. Provenance for every number in §17–§22 is in the cited note or results file; the
`<<FINAL_*>>` cells were filled from the final run's `metrics.json`/`tables.txt` at
`<<FINAL_FILL_TIME>>`.*
