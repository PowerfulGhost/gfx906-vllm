# 35 — Where the decode step actually goes: kernel-level breakdown of the shipped TP8 config

Owner: `profile-decode` (delegated by `lead`). Date: **2026-12-14 / 15**, Asia/Shanghai.
Tree: `gfx906-vllm` @ `gfx906-opt`; boot SHA and `.so` recorded per run in §9.
Everything here is measured from torch-profiler traces, in-engine probes, or standalone
microbenchmarks on the same 8× MI50 box; no number is extrapolated without saying so.

**Question.** The shipped configuration (TP8×PP1, Q8_0 Qwen3.8-Flash-Next, FULL decode
cudagraph, notes/29 §A) decodes at **22.0 ms/step single-stream** and **60.0 ms/step at
8 streams**. The per-rank weight-byte floor for one token is ~0.6-1.1 ms, so batch 1 is
20-35× off HBM. Where does the time go: a few big kernels, thousands of small ones,
memory fills, collectives, or host gaps?

---

## 0. TL;DR

_(filled from the engine run — see §4-§7)_

## 1. Method and provenance

* **Trace capture**: torch profiler through vLLM's worker-side profiler, enabled at boot
  with `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/pd",
  "torch_profiler_activities":["CUDA"],"torch_profiler_with_stack":false}'`; one
  `/start_profile` ... `/stop_profile` window per cell, so the window contains exactly
  the prefill + decode steps of the requests sent inside it. CUDA-activity-only because
  CPU activities on this stack cost ~0.5-1 ms per kernel of host time (notes/16 §0).
* **Step boundaries**: one FULL cudagraph replay == one decode step, and the replay is
  visible in the trace as a `cuda_runtime` `hipGraphLaunch` event; kernels are grouped
  between consecutive graph launches. `bench/pd_breakdown.py` uses those anchors and
  falls back to a gap threshold if the anchors are absent.
* **GPU busy** is the union of kernel intervals over streams (collectives run on a
  second stream, so summing durations would double-count overlap).
* **Requests**: the fixed 512-token-id prompt, `temperature=0`, `ignore_eos`,
  `min_tokens`-free, `max_tokens=16` (15 decode steps) for the profiled cells; a
  concurrency-8 cell sends 8 identical requests simultaneously so they pad to the `[8]`
  graph. Unprofiled controls in the same boot give the honest step time.
* **Profiler perturbation**: kernel durations and counts are unaffected (verified on this
  stack, notes/16 §0/§5), but host-side interposition inflates wall time and therefore
  the per-burst `span`; `busy` (sum of kernel durations) is the trustworthy device number.

## 2. HIP graph node cost (the price of every kernel-fusion idea)

Measured standalone with `scratch/pd_graphbench.py`: one captured HIP graph holding N
identical trivial kernels, replay timed with CUDA events; clocks sampled from the DPM
sysfs node *during* replay to prove the loaded state (the box idles at 930 MHz / 350 MHz
and must be at 1725 MHz / 800-1000 MHz for the number to mean anything).

| nodes N | fill_ device time | us/node | add_ device time | us/node |
|---|---:|---:|---:|---:|
| 1 | 11.8 us | (launch-dominated) | 12.5 us | |
| 16 | 33.0 us | 2.06 | 35.4 us | 2.21 |
| 64 | 103.0 us | 1.61 | 112.8 us | 1.76 |
| 256 | 384.0 us | 1.50 | 421.3 us | 1.65 |
| 1024 | 1301.6 us | 1.27 | 1456.5 us | 1.42 |
| 2048 | 2596.0 us | 1.27 | 2903.3 us | 1.42 |
| 4096 | 5181.4 us | 1.26 | 5794.2 us | 1.41 |

* **Per-node replay cost: 1.26 us (fill) / 1.41 us (add)**, measured with sclk=1725 MHz
  sampled inside the timing loop (n≥1024 rows).
* Graph-launch fixed cost: **intercept 8.9-11.0 us**; host-side submission of a replay is
  ~6.7 us, so at these node counts the device is the limiter, not host launch.
* Replay time is linear in N up to 4096 nodes (no knee).
* Published gfx1100/MI350X numbers are **2.75 / 2.6-2.7 us per graph node** (notes/39
  G1); on MI50/gfx906 the marginal node is cheaper at **~1.3 us**. Consequence for the
  fusion budget: fusing 1000 kernels saves ~1.3 ms of dispatch, not 3 ms; the 22 ms
  decode step is **not** a node-count floor (§7 prices it against the measured count).

## 3. All-reduce env sweep (is there a free collective win?)

Standalone 8-rank RCCL all-reduce through the same process group the engine uses
(`scratch/pd_ar_bench.py`, one rank per GPU, 200 timed iterations after 20 warmup;
lease-exclusive 8-GPU window, clocks loaded). Payloads are the engine's real ones:
hidden 2560 fp16 = **5 KB at batch 1**, 40 KB at batch 8.

| payload | default (Ring) | `NCCL_ALGO=Tree` | `NCCL_PROTO=Simple` | `Tree+Simple` |
|---|---:|---:|---:|---:|
| **5 KB** | **83.84 us** | 83.52 us | 137.20 us | 119.68 us |
| 10 KB | 84.16 | 121.12 | 136.16 | 120.00 |
| 40 KB | 137.12 | 140.96 | 137.20 | 141.44 |
| 320 KB | 160.40 | 196.80 | 160.80 | 198.32 |
| 10 MB | 939.44 | 1379.68 | 938.72 | 1376.80 |

**Verdict: there is no free win from the collective environment.** Tree is neutral at
5 KB and costs +44-47 % on 10 KB-10 MB; Simple costs +64 % at 5 KB. The engine runs the
default protocol and that is already the best of these four.

**Scale note**: 96 all-reduces per step (48 layers × 2) at 83.8 us standalone predicts
**8.05 ms/step** of collective time at batch 1, i.e. ~37 % of the 22.0 ms step. (The
older 6.5 ms estimate used the PyNccl custom communicator's 68 us, notes/30; the shipped
tree uses the torch PG / RCCL path — §4 measures the in-graph number.)

## 4. Batch-1 decode trace (c1, 512-id prompt, 16 output tokens)

_(filled from the engine run)_

## 5. Batch-8 decode trace (c8, 8 simultaneous 512-id requests)

_(filled from the engine run)_

## 6. 4096-token prefill attribution (one prefill step, 1 output token)

_(filled from the engine run; cross-check with moerepack's L1 numbers)_

## 7. The ledger: what the 22.0 ms step is made of

_(filled from the engine run)_

## 8. Ranked fix list with expected gain

_(filled from the engine run)_

## 9. Artifacts and provenance

* Boot command: `scratch/pd_RUNBOOK.md` §1 (shipped argv + profiler config); container
  log `logs/ab/pdprof-8100.log`, provenance in `/tmp/pd/boot_provenance.txt`.
* Traces: `/tmp/pd/{B1,B8,P4}_*rank{0..7}*.pt.trace.json.gz` (8 ranks each);
  copies of the analyser outputs and `client.json` timing files under
  `results/2026-12-14/decode_profile/`.
* Microbenchmarks: `scratch/pd_graphbench.py`, `scratch/pd_ar_bench.py`;
  raw results `results/2026-12-14/decode_profile/graphbench*.json|log`, `ar_*.json|txt`.
* Analysis: `bench/analyze_step_profile.py` (lead's burst/table analyser) and
  `bench/pd_breakdown.py` (per-step anchors, union-busy, 5-way + fine families).
