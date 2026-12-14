# queue_status — live GPU-board ops table (owner: `quartermaster`)

Last update: **2026-12-15 00:44 +08:00** · truth from `docker ps -a`, `rocm-smi`,
`infra/gpu_alloc.sh status`, log/result mtimes, `git -C gfx906-vllm`, agent reports.
Lanes: **ENGINE** = 8 GPUs exclusive; **PROBE** = 1 GPU/agent (≤4 concurrent, no engine);
solo 8-GPU probes run alone. **ENGINE preempts PROBE leases** (5-min notice; short TTLs).

## 1. Board state

| lane | holder | evidence | since | next |
|---|---|---|---|---|
| **PROBE (8 GPU, solo)** | `ar-fuse` — push-8 vs RCCL L1 (`ar-push-l1`, `ar_push_l1.py`) | lease `…003127` 8 GPUs, container up; 1–2 min | 00:31:27 | release → **AR env-ON boot** |
| **ENGINE (8 GPU)** | — free; last: quick-probe `probe-mv` slot 00:00:20–00:08:09 (closed cleanly) | 0 containers / 0 leases / rocm 0 % between slots | 00:08 | AR env-ON → GDN env-ON → profiler → sched A→E→B → mtp-boot → [HC env-ON last, drop if overrun] |

### Frozen build / binary identity — every boot from now on pins these

| item | value |
|---|---|
| build | `a154805d8d` — combined hc-opt + ar-fuse + kernel-fusion, exit 0 at 00:28, `logs/hc_build_v2_002146.log`, `vllm-0.1.dev12521+ga154805d8.rocm714` |
| `_C.abi3.so` | sha256 **`b4fe2226cb378aaf9c7eb32d6fdcb4404d23503d8db1099fbcbedc02c310f00a`**, 131,199,128 B, 00:27:57 |
| `_rocm_C.abi3.so` | sha256 **`3907faadd49c1e41f228a30ceb86c1214f2d502f9ba55935a75cbe68513cd589`**, 40,689,992 B, 00:24:43 |
| relinked | `_C_stable_libtorch` 8abb566c…, `_moe_C_stable_libtorch` 7043e1ea…, cumem 22499b72…, fs_io dbdea8eb…, spinloop 9fa8f4ea… |
| manifest | `scratch/build_manifest_a154805d8d.txt` |
| HEAD | `601bbb6e29` (docs-only: `a154805d8d` + shard note-44 `601bbb6e29`); engine diff `c81c19213c..HEAD -- csrc vllm tests` = exactly the 3 patches (8 files); tree clean; pushed to fork |
| packed model | `b4fe2226…` → old `7d9d98fe…` (23:41) → old `4b3cb104…` (12-13 18:30; reval2 rows + quick-probe calibration + shard A ran on `7d9d98fe…`) |

`vllm-0.1.dev12521+ga154805d8`; new .so built from engine sources `a154805d8d`. Docs-only commits
after that move HEAD, not engine sources — record boot HEAD + `.so` hash together.

## 2. Agent table

| agent | task | lane / slot | state | last result / waiting on |
|---|---|---|---|---|
| `ar-fuse` | push-8 custom all-reduce (`VLLM_GFX906_CUSTOM_AR_PUSH=1`), 96 AR chain | **L1 running** → AR env-ON boot | running L1 | `ar_push_l1.py` → go/no-go in-graph c1 per-AR ≤25 µs + no rank divergence; then env-ON boot (verify custom path engaged in log + env_delta) |
| `profile-decode` | engine profiler boot (decode c1/c8 + prefill-4096 trace; P4 family table + kernel-fusion QSA question; `analyze_prefill_profile.py`) | ENGINE #3 | ready | GO after GDN env-ON; record `.so` `b4fe2226…`, HEAD; ships unprofiled c1/c8 control (same-binary shipped baseline) |
| `sched-throughput` | A→E→B, 3 boots ~30–35 min; stop+hand back at 3 boots | ENGINE #4 | ready | GO after profiler; pin `EXPECT_SO_SHA=b4fe2226cb37…`; A = same-binary shipped baseline |
| `mtp-boot` | clean MTP re-test boot (notes/41 §3; grid `[1,2,3,4,5,6,8,12,24]`; label mtp-retry :8100) | ENGINE #5 (last mandatory) | ready | GO after sched; gets `EXPECT_TREE_SHA`/`EXPECT_SO_SHA`/`EXPECT_ROCM_SHA` + manifest `scratch/build_manifest_a154805d8d.txt`; control = printer/sched-A same-binary rows else old calibration w/ caveat |
| `hc-opt` | dp4a v2 **L1 done, below gate**: numerics PASS (decode rel 3.3–3.5e-4; 8-row bit-exact); up-gate 35.7 µs (v1 33.1, fp16 25.2) — 2560-CTA geometry bound; net M=4 −0.10 ms, M=8 −1.91 ms | ENGINE **last, optional** | waiting (CPU) | HC env-ON boot moved to very last slot; **drop if overrun** (own rec: c1 gate 20.5 fails, c8 ~54.96 just inside ≤55) |
| `kernel-fusion` | grouped GDN impl `f81b1bc04b` in build; 1-GPU post-build check | PROBE done? | check ran 00:30 (`kernel-fusion-check`) | PASS/FAIL + maxrel + GDN env-ON boot (`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`, cut ≥−0.4 ms c8); env-OFF control = profiler boot / sched A attach |
| `shard-strategy` | P2P matrix + A control + failed-B post-mortem; note 44 committed `601bbb6e29` | — | done | TP8 stands; no retry now |
| `reval2` | matrix + arm3 + docs; notes committed `0ae9997db1` | — | done (idle) | — |
| `moerepack`, `mtp-retry` | exited; notes committed `8e56ee60e1` | — | done | — |
| `roofline-model`, `research-web` | done (notes/37, notes/39) | — | done | — |

## 3. Results log (ordered)

- **quick-probe calibration `probe-mv`** (old `.so` `7d9d98fe…`, boot 00:00:26, boot_s 233.8, row 00:04:36):
  **c1 21.97 ms / c8 56.87 ms / agg 140.7 t/s / prefill 1663 t/s / TTFT 497.1 ms**; `--check` PASS
  (attach 22.02/56.78/140.9/1671/492.5). `sha=83f4699d10`, `env_sha=c35804da`, `bin_stale=0`,
  `dirty=0`, KV 584,612, capture [1,2,4,8], AR [], env + `Q8_MULTIVEC=1`. Rows 1–2 of scoreboard.
- **shard A attach** (same server, 00:07:11): **c1 21.98 / c8 56.74 / agg 141.0 / prefill 1669 / TTFT 495.6**
  (label shardA); numerics: ppl 1.23188, forced-NLL 0.16044. Row 3.
- **shard B (TP2xPP4) — FAILED TO BOOT**: boot 00:09:06; load 15.81–16.16 GiB/rank zero-offload
  (115–152 s); FULL capture 2/2; **KV 3,623,481 tokens (13.82×)** at 00:14:29; PP warmup materialised
  00:14:40; then all 8 workers stuck in `Warming up Qwen GDN Triton kernels` (00:14:48) — GPU4 = rank4
  pinned 100 %, 7 idle; EngineCore shm-broadcast 60 s waits 00:15:31/16:31/17:31; killed 00:18:28 by
  capture-stall guard (240 s after first capture line; boot 562 s); no traceback. Eager would NOT help
  (`gpu_worker.py:1636` calls `kernel_warmup` unconditionally; `qwen_triton_warmup` at
  `kernel_warmup.py:314`). Verdict **INVALID class → TP8 stands**; 1 boot of 3 spent, fallback not spent.
  KV caveat: 13.82× matches pp_size=4 → "reported by engine, needs PP token-accounting verification".
- **P2P (28-pair hipMemcpyPeer, solo)**: 64 MiB same-switch 28.174 vs cross 26.973 GB/s (+4.5 %, z=+142);
  5 KiB 0.995× flat → switch only prices bulk P2P.
- **AR/NCCL_ALGO (closed)**: 5 KB default Ring 83.84 µs / Tree 83.52 / Simple 137.20 / Tree+Simple 119.68;
  10 KB Tree 121 vs 84; 10 MB Tree 1380 vs 939 → no free win. **ar-fuse in-graph**: 5 KB 36.8 µs/AR,
  40 KB 78.9 → 96-chain **3.53 ms c1 / 7.57 ms c8** (eager 88.9 µs); 96→48 concat infeasible.
- **moerepack**: wide MoE tile NO-GO; HC prefill pair 335.9 ms = 13.7 % (down 13.3 TF=50 % roof, up
  19.4 TF=74 %); Q8 reroute 1.77× slower → prefill stays fp16.
- **wide-gemv**: NO-GO (best 324 GB/s < 400; ≤0.5 ms e2e vs multivec).
- **kernel-fusion**: occupancy generic 16 blk/CU, multivec 28; grouped GDN in-proj M=1 24.71→10.48 µs/layer
  (−0.51 ms/step), M=8 88.20→34.52 (−1.93 ms/step); QSA c8-fallback candidate RETRACTED (native path
  disabled at shipped env; `QSA_FUSED_PREPARE=0` + not-capturing guard).
- **hc-opt v2** (new `.so`): numerics PASS; up-gate 35.7 µs (v1 33.1, fp16 25.2) — geometry bound;
  M=4 chain 5.679→5.575 (−0.10 ms), M=8 9.906 vs 11.819 (−1.91 ms); expected e2e c1 ~21.8–21.9
  (gate 20.5 fails), c8 ~54.96 (≤55 borderline) → **below gate; HC boot last/optional**.

## 4. Engine chain (lead's latest order)

1. `ar-fuse` 8-GPU L1 (running) → **AR env-ON boot** (`VLLM_GFX906_CUSTOM_AR_PUSH=1`, TP8 shipped +
   MULTIVEC=1, port 8100/8102; attach 40 s; verify custom path engaged in log + env_delta; numerics
   bounded, no rank divergence; gates c1 per-AR ≤25 µs, ~−1.5–2 ms c1 / −4–5 ms c8).
2. **GDN env-ON boot** (`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`, attach 40 s; gate ≥−0.4 ms c8 else keep
   only `row>=128` guard; env-OFF control = profiler/sched-A same-binary rows).
3. `profile-decode` **profiler boot** (P4; unprofiled c1/c8 control; attach for kernel-fusion env-OFF if
   desired; also QSA question).
4. `sched-throughput` **A→E→B** (3 boots, ~30–35 min; stop+hand back; A = shipped baseline on new `.so`).
5. `mtp-boot` (1 boot, label mtp-retry :8100).
6. `hc-opt` env-ON **only if time allows** (last; drop if overrun).
All: lease first, 3 provenance lines, T+15 kill, new `.so` `b4fe2226…` + HEAD pinned, env deltas recorded.

## 5. Open risks / notes

1. AR/GDN env-ON boots must verify the env actually engaged (custom AR: log shows push path, not silent
   fallback; GDN: `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` in env_delta) and record the 3 provenance lines.
2. Same-binary control: calibration row + shard A are on old `.so` `7d9d98fe…`; profiler boot and sched
   arm A give shipped-env control rows on the new `.so` `b4fe2226…`. `bin_stale` should read 0.
3. Docs commits allowed (tree clean, engine diff vs `c81c19213c` stays the 3 patches); record boot HEAD.
4. Probe TTLs 10–15 min when an engine is queued; engine preempts probe leases.
5. `ar_push` compiled for world sizes (4,6,8) — TP8 fits.
6. `sched` budget 3 boots; follow-ups need new GO. `mtp-boot` grid `[1,2,3,4,5,6,8,12,24]` (record
   exact-grid mismatch as finding, not kill).

## 6. Intervention log (recent)

| time | event / action |
|---|---|
| 23:33:35 | reval2 released; burst GO; frozen `c81c19213c` |
| 23:35–23:41 | build #1 → `.so` `7d9d98feac9d`; moerepack/wide-gemv NO-GO; profile graphbench; hc-opt v1 below gate |
| 23:46–23:58 | kernel-fusion L1/occ; AR/NCCL closed; P2P fixed; ar-fuse in-graph 3.53/7.57 ms |
| 00:00–00:08 | quick-probe `probe-mv` slot: 3 rows (calibration ×2 + shard A), `--check` PASS, teardown clean |
| 00:09–00:18 | shard B TP2xPP4 boot → hung in GDN Triton warmup → killed 00:18:28 (capture-stall guard); KV 3.62M recorded |
| 00:19:43 | orphaned `shard-B` lease released by QM; BUILD WINDOW OPEN; TP8 stands |
| 00:21–00:28 | 3 commits (`a154805d8d` hc-opt, `87b5262313` ar-fuse, `f81b1bc04b`+`a4adf1e76f` kf) → **BUILD OK 00:28** → `_C.abi3.so` `b4fe2226cb37…`, `_rocm_C` `3907faadd49c…`; manifest written; pushed fork; docs `601bbb6e29` (note 44) |
| 00:29–00:32 | hc-opt 1-GPU v2 checks: numerics PASS, L1 below gate (−0.10 c1 / −1.91 c8); kernel-fusion 1-GPU check; lead: HC env-ON moved to last/optional; chain = AR L1 → AR boot → GDN boot → profiler → sched → mtp |
| 00:31:27 | ar-fuse `ar-push-l1` 8-GPU lease, L1 running (`ar_push_l1.py`); **overran** — ~2 min per eager size (5120 at 00:34:02, 10240 at 00:35:57, 20480 never landed); QM killed container 00:38:13 to unblock the chain |
| 00:38–00:42 | ar-fuse localization: RCCL 5 KB eager **95.9 µs pre-`import vllm` → 850,995 µs post-`import vllm`/CA** (8,900× slower); PUSH 242–245 ms → **L1 harness INVALID** (env poison, not push arithmetic; order-exact/agree OK). New quick script: eager arms done 00:40:56, then **one-rank spin (GPU3 99 %, others idle, ~100 s no output)** = in-graph push suspect deadlock; container exited 00:42:2x; QM kill crossed its exit; board free 00:42:36 |
| 00:43 | **AR env-ON boot GO** with hard watchdog (3-min health / c1>1 s → kill, report, release): shipped + `Q8_MULTIVEC=1` + `VLLM_GFX906_CUSTOM_AR_PUSH=1`, TP8, :8100; then GDN env-ON (kernel-fusion script ready) → profiler → sched (base env = shipped + MULTIVEC confirmed; `EXPECT_SO_SHA` `b4fe2226cb37…`; TP8; engine code `a154805d8d`) → mtp-boot → HC optional |
