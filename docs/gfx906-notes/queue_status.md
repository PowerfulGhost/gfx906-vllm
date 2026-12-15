# queue_status — live GPU-board ops table (owner: `quartermaster`)

Last update: **2026-12-15 05:50 +08:00** (final, post round 3) · truth from `docker ps -a`, `rocm-smi`, `infra/gpu_alloc.sh status`,
log/result mtimes, `git -C gfx906-vllm`, agent reports. Lanes: **ENGINE** = 8 GPUs exclusive;
**PROBE** = 1 GPU/agent (≤4 concurrent, no engine); solo 8-GPU probes run alone; **ENGINE preempts PROBE leases**.
**Tree freeze rule**: engine work only in GO-commit windows; WIP lives in worktrees/scratch; `git status --short`
must be empty at every boot; no foreign containers during an engine boot (probes only in pre-warm gaps).
**Boot contract**: `infra/gpu_alloc.sh acquire 8 <label> [ttl]` before boot; ≤3 boots/hypothesis;
3 provenance lines (`Model loading took N GiB`, absence of `Estimated … offload`, `GPU KV cache size`);
no `git add -A`; record HEAD + `.so` hash; release lease + rocm 0 % after every slot.
**Numerics rule (new, mandatory)**: every boot runs the **batch-8 decode PPL/coherence gate FIRST**
(`scratch/numerics_gate.py`); RED → stop + teardown (only actual numeric RED stops; tooling/path errors must be reported, not abort).

## 1. Board state (03:33)

| lane | holder | evidence | since | next |
|---|---|---|---|---|
| **ENGINE (8 GPU)** | `reval2` **final matrix** `qwen38-ab-tp8final-8100` (+ cell runner containers) | `docker ps` up; GPU 100 %; lease `tp8final` (slot 03:26:28→04:15:28) | 03:26:28 boot (attempt-2) | gate **GREEN** 03:31; cells → board-free ≈04:11–15 |
| PROBE | none | — | — | profile-decode flagged warm boot (~04:25–35) after matrix, lead-approved |

Attempt-1 (03:21:49) aborted 03:25:15 on a **driver path bug** (gate read `logs/tp8final/numerics-final.json`,
file was `logs/reval2/numerics-final.json`) — numerics were CLEAN; preserved `logs/tp8final/boot1-gatepath-bug/`.
No orphan leases (only dead `lead-baseline` lease). No foreign containers.

## 2. Frozen build / binary identity (BOOT-CRITICAL — this changed at 03:11!)

| item | value |
|---|---|
| **NEW `.so` (post-fix, current)** | `_C.abi3.so` sha256 **`ff25938d2c7d2b38cda3b9ba64badc939e255dfc6852c118834fcead624e0e50`**, 131,145,368 B, mtime 03:11:43; `_rocm_C.abi3.so` **`6997287e09254105dc8b3817e89db5ea1604e13a7c509b82c3da1d5d546991ac`**, manifest `scratch/build_manifest_d8c175c0f0.txt` |
| engine source commit | **`d8c175c0f0`** = csrc-only revert of kernel-fusion grouped-multivec arm (+row>=128 guard); `git diff f81b1bc04b^ -- csrc/quantization/gguf/gguf_kernel.cu` = 0; `strings _C.abi3.so \| grep -c grouped_multivec` = 0; `vllm-0.1.dev12580+gd8c175c0f.rocm714` |
| Python fix in tree | **`95bee55420`** (delete rows-5–8 matrix-major split in `try_grouped_gguf_linear_mmvq`; grouped GDN in-proj only at `num_tokens==1`) |
| installed build version | `vllm-0.1.dev12580+gd8c175c0f.rocm714`; build log `logs/kfusion_rebuild_d8c175c0f0.log` (rc=0) |
| old `.so` (OBSOLETE — do not boot) | `b4fe2226cb37…` (00:27 build#2, contains the batch-8 corrupting csrc arm) |
| expected provenance at boot | `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`; HEAD = docs commit ≥ `deaf4aeff4`/`60e6e66ce5` (engine pinned d8c175c0f0) |
| fork | `fork/gfx906-opt` behind local; push after final docs batch |

## 3. Canonical config — FINAL (lead-confirmed; measured by final matrix)

ENV (verbatim, single string):
`VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1;VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1;VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1;VLLM_GFX906_QSA_PREFILL_NARROW=1;VLLM_GFX906_FLA_CHUNK_H_TILE=16x4;VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`

FLAGS (verbatim): `--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`

Dropped/closed: `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` (no-win, dropped); MTP (separate single-stream mode, default OFF);
`VLLM_GFX906_HC_DP4A`, AR push (default OFF, below gate); TP2xPP4 shard B (invalid).

## 4. Numbers (final binary)

**Re-based control row** (`iso-revert`, two-flag base + `[1..8]`, `.so ff25938d`, HEAD `60e6e66ce5`, env_sha 9f208440, KV 584,168):

| row | c1 ms | c8 ms | agg t/s | prefill t/s | TTFT@512 ms |
|---|---:|---:|---:|---:|---:|
| boot 03:15:55 | 21.478 | 56.660 | 141.193 | 1665.0 | 493.2 |
| attach 03:16:12 | 21.484 | 56.642 | 141.238 | 1668.3 | 491.3 |

Control numerics: prompt_ppl 1.231880, batch1 1.167915, batch8 median **1.151875**, coherent, first_div [49,27,49,4,27,4,4,4].
**Final config (matrix attempt-2) gate GREEN** 03:31: prompt 1.231880, batch1 1.1195, batch8 [1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15, 1.118]×2, first_div 4/24/27/61, 8/8 coherent; KV 589,491.

**FINAL RESULT (`tp8final`, attach row 04:12:17Z, sha 551bce3909, env_sha a9cee315, `.so ff25938d`, KV 589,491, bin_stale 0, csrc_newer 0, capture [1..8]):**

| row | c1 ms | c8 ms | agg t/s | prefill@4096 t/s | TTFT@512 ms | TTFT@4096 ms |
|---|---:|---:|---:|---:|---:|---:|
| final `tp8final` | **17.867** | **52.195** | **153.271** | **2004.677** | **462.017** | **2043.222** |
| fixed control `iso-revert` | 21.484 | 56.642 | 141.238 | 1668.265 | 491.314 | 2455.246 |
| delta | **−3.617 (−16.8 %)** | **−4.447 (−7.9 %)** | **+12.0 (+8.5 %)** | **+20.2 %** | **−29.3 (−6.0 %)** | **−412 ms** |

Ladder pure step: c1 17.89 / c2 24.29 / c3 27.50 / c4 30.95 / c5 41.18 / c6 43.60 / c7 50.58 / c8 52.97 (TPOT c8 52.89); churn b1..b8 17.90/24.30/27.50/31.00/41.25/43.65/49.55/50.70 (b7 −1.15 vs b8 → 8-row padding remains in MoE/GDN at 7 active streams);
S1–S4 TTFT 464.5/2039.0/16798.4/70665.8 ms (prefill 1102/2009/1951/1855 t/s), P1 70887 ms (1849 t/s); M2/M4/M8 median-ITL 26.40/33.47/56.54 ms, wall agg 3.402/3.416/7.156 t/s.
c1 decomposition: GDN out_proj −3.48 (−16.2 %); c8: out_proj ≈−3.4 + SMALL_M/indexer ≈−1.05; c1 17.89 = hc-mmq 23.19 −3.48 (out_proj) −1.77 (M-gated copy) → M-gate closed the bundle regression.
Coherent c8 family map (trace `logs/tp8final/trace/`, HEAD a6e5297032): collective 11.22 / hc 11.48 / gemm_dense 9.24 / norm_elem 5.75 / moe_expert 5.28 / gdn 4.23 / attention 2.67 ms; c8 kernel block **26.24 ms (270 GB/s)** (build#2 32.05/221; moe 7.95→5.28 routing-corruption-inflated, gemm_dense 12.44→9.24), c1 block 5.95 ms (465 GB/s), kernels/step 1996/3003; controls c1 17.99 / c8 50.47.

Old numbers now VOID at c8: `kfusion-gdn` 21.433/55.580/143.9/1666.5/492.6 (c8 outputs corrupt); all build#2 boots
00:27–03:11 (hc-mmq, gdn-outproj, qsa-maxm, sched E b5–b8, mtp c5–c8, pdprof c8) have valid timings but **invalid c8 outputs**.
c1 wins stand (GDN out_proj −3.48 ms); prefill wins stand (hc-mmq 2017.1 t/s).

## 5. Incident log (batch-8 decode corruption) — CLOSED

- Introduced by committed `f81b1bc04b` (00:10), effective in installed build#2 `.so` from 00:27.
  New grouped-multivec arm in `ggml_mul_mat_vec_q8_grouped_dispatch` (`type==8 && vecs 5..8`) writes
  matrix-major output, ignoring sharded `dst_stride`/row-offset → reached by QSA `qkv_proj` sharded path →
  rows 5–8 q/k/v mixed → garbage batch-8 (c1–c4, prefill exact; env-independent).
- Detected 02:44 by finally gating batch-8 numerics (`logs/44_shard/{A,gdn-outproj}.json`, `logs/reval2/numerics-*.json`).
- Isolated: iso-legacy (grid innocent) → iso-fix (Python fix insufficient) → iso-nogdn (GDN flag innocent)
  → qsa profiler trace (12 QSA qkv_proj calls/step = 48/12/48 kernel calls B1/B4/B8) + kernel-fusion csrc review.
- Fixed: csrc revert `d8c175c0f0` + rebuild `.so` `ff25938d…` (03:11) + Python `95bee55420`; validated by
  `iso-revert` clean batch-8 (median 1.151875, coherent) and final-matrix gate GREEN.
- Open follow-ups: MTP c5–c8 / per-position acceptance collapse likely partly same bug → re-measure on coherent base;
  c8 family map (note 37/§18) measured on build#2 → re-take via flagged warm boot (profile-decode, ~04:25–35).

## 6. Agent / deliverable state

| agent | state |
|---|---|
| `reval2` | final matrix running (attempt-2); gate GREEN; will report rows + venue note + `notes/29 §Q`/`notes/31 §9.8`; teardown + rocm 0 % |
| `doc-writer` | notes/99 re-based + resolution committed (`deaf4aeff4`, `551bce3909`); fills §17–§22 from real matrix when I send result |
| `kernel-fusion` | csrc revert `d8c175c0f0` + rebuild; note 46 §8 corrected (root cause/fix/gate) |
| `hc-opt` | M-gate `e0098e0562`; note 42 §11.6 correction due in docs window |
| `gdn-outproj` | note 47 corrected (`acca6ffce1`/`dc2ee21166`): c1 17.952 VALID, c8 VOID; §6.6 fill from matrix |
| `qsa-indexer` | timings banked (c1 21.44–21.55, c8 54.55–54.62 on corrupt base); mechanism trace = note 48 §6.1; note-48 commit after matrix |
| `profile-decode` | stand-by; flagged warm-boot recipe ready (`scratch/pd_final.sh`, `pd_final_RUNBOOK.md`) |
| `moerepack` | isolation boots done (iso-legacy/iso-fix/iso-nogdn) + control row; idle |
| `prefill-attn` / `mtp-boot` / `ar-fuse` / `sched-throughput` / `kernel-fusion` / `quick-probe` | done/idle; no GPU |
| `lead` | root |

## 7. Timeline

- 03:11 rebuild done (`.so ff25938d`), 03:15:55 control row clean, 03:21 attempt-1 (path-bug abort), 03:26:28 attempt-2, 04:12:17 matrix DONE, 04:20:27 profile flagged boot up, 04:23 trace done, 04:2x profile teardown (0 containers/0 leases/rocm 0 %).
- Docs commits landed: `551bce3909` (99 re-based), `e886c52b5d` (33 s12-13), `0ce991b29c`/`5e1af75f42` (37 rev 5.12/5.13), `98ab805454` (48), `9af9aa1094` (47 final), `76ad79490c` (42 §11.6), `89a6cdf5aa` (29 §Q/31 §9.8/38 §11, pushed fork), `c07faa2905` (33 s14), `a6e5297032` (37 rev 5.14).
- Pending at 04:30: doc-writer §99 mirror commit (repo mirror still 33 `<<` placeholders; workspace filled), hc-opt §11.6 attach-row patch; then QM final gate (tree clean, 99==mirror, notes==mirrors, csrc/vllm/tests diff empty) + `git push fork gfx906-opt` + final HEAD to lead; lead read-through → push before 09:00 (report target ~05:30).
- Post-report optional: MTP re-measure on coherent base (c5–c8 / p2 collapse likely same rows-5–8 bug), `num_spec_tokens=1` c8, moerepack `gdn_pin_sweep_probe` (1 GPU), `quick_probe --check` re-band (c8 control 56.65 / final 52.19; old kfusion-gdn band stale).

## 8. Round 3 (05:00–08:15) — prefill parity push; FINAL state

- **A. dense two-plane repack `VLLM_GFX906_Q8_REPACK_MMQ=1` — ADOPTED** (boot `tp8repack`, 05:05:30→05:12:27,
  `.so ff25938d`, gate GREEN 05:08:43, env_sha `fc6b76ea`, tree `84dc14db80`): **c1 17.956 / c8 52.382 /
  agg 152.724 / prefill_4096 2090.69 (+4.29 %) / TTFT@512 447.912 / TTFT@4096 1959.162**; S2 1957.90 ms
  (2092.0 t/s); P1 68,137.96 ms (1923.63 t/s, pp131072 1.11×). Decode unchanged within noise (bit-exact
  permutation). **Trade: Model loading 20.31→20.95 GiB/rank (+0.64 GiB), KV 589,491→539,812
  (−49,679, −8.43 %, 2.25×→2.06×)** — the "no VRAM cost" premise was wrong; adopted with the caveat.
- **B. QSA multi-row masked prefill — CLOSED NEGATIVE**: L1 best 1.02× (11.16 attn + 0.50 build = 11.67
  ms/layer vs narrow 11.93); issue efficiency 17 % vs 36 %, 235–256 VGPR → 1 program/CU; bound +100–190 ms
  does not materialize; not adopted, no flag, no e2e boot (`notes/49` §7.1 `182dde67dd`).
- **Pinned-FLA sweep** (moerepack, 1 GPU): only `chunk_o` −3.3 ms/step bitwise (below e2e noise, not
  adopted); kkt/merge64/solve16 already optimal → "~27 ms" retracted (`notes/33` §15 `eced184dd7`,
  `notes/37` rev 5.20 `e84c321c9d`). **GDN-chunked "~−60 ms config ceiling" withdrawn** (`notes/37`
  rev 5.21 `477f201187`); ~80 ms = kernel-redesign territory.
- **Final canonical row = `tp8repack`**; `tp8final` (17.867/52.195/2004.677/462.017) is the preceding
  full-matrix row; `iso-revert` (21.478/56.660/141.19/1665–1668/493.2) is the coherent control.
- **Final parity vs llama.cpp**: pp4096 2092 vs 2190 = **0.955×** (~55 ms gap); pp512 1143 vs 857 = 1.33×;
  pp131072 1924 vs 1728 = 1.11×; decode c1 55.7 vs 46.2 = 1.21× (32k 1.29×, 128k 1.42×). No remaining
  config/tile lever in the measured set; only MoE two-phase (≤ +14 %, untested) and kernel redesign.
- **Final HEAD**: `f34fbb6c215146d2b1b0c5788752c4729fea3b37` (37 rev 5.22 FINAL; doc-writer 99 `049f4ab821`
  + roofline 37 rev 5.22; docs-only after build `d8c175c0f0`; fork == local).
- B tried/closed: QSA multirow 1.02×; moerepack sweep done; profile trace re-taken coherent (c8 50.47 ms /
  kernel block 26.24 ms / 270 GB/s); MTP re-measured coherent (c1 S1 74.93 t/s +33.6 %, S2 78.23 +43.5 %,
  c2 +9.7 %, c3–c8 −47…−58 %; p2 collapse VOID = build#2 bug; gate RED D-only range artifact, lead-waived;
  c1/c2-only serving mode, not adopted; KV 466,957).

---
**Last update: 2026-12-15 07:02 (lead)** — round 4 closed at 06:47; canonical row `tp8moe`
(17-var env, `.so 66b8fb13`, KV 536,707, gate GREEN; c1 17.915 / c8 51.633 / agg 154.94 /
prefill 2137.908 / TTFT@512 438.727 / TTFT@4096 1915.892 / S2 1914.15 / P1 66 577.8). Board:
0 containers / 0 live leases (1 dead lead-baseline), rocm 0 % ×8; all agents stood down.
Final report `notes/99` (2092 lines) + `notes/40_retro_2.md` (overnight retro + 3 rules).

---
**Last update: 2026-12-15 09:16 (quartermaster)** — round 5 closed 07:38; round 6 closed 09:15. Canonical row **`tp8k6f`** (21-var env = 19-var `tp8gdn` + `VLLM_GFX906_MOE_W2_LOOP=16` + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`; `.so _C 45e121a97a8c4779…` (b2), `_rocm_C db821bb4…`; tree `428a312ace`; env_sha `56563a5d`; KV 536,707; gate GREEN 09:03:50): c1 17.942 / c8 51.670 / agg 154.829 / prefill_4096 2260.634 / TTFT@512 433.310 / TTFT@4096 1811.881 / S2 1813.25 ms (2258.9 t/s) / P1 63,230.2 ms (2073.0 t/s). Same-binary control `tp8k6fo` (b2, 19-var): 17.971 / 51.580 / 2158.765 / 1897.382 / S2 1895.0 / P1 66,035.5 → ΔS2 −81.75 ms, ΔP1 −2,805.3 ms, Δc8 +0.09 → acceptance PASS → T3 (MoE w2 expert-loop, op-level −56.6 ms/48L, bitwise) + T2 (QSA fulltail −22.2 ms/12L, maxabs 3.05e-5) adopted; first-attempt `tp8k6` c8 +2.10 ms trap = un-gated w2 loop at M=8 (MMQ path, grid ~100) → fixed by M≥128 gate (`428a312ace`), c8 restored. Parity pp4096 1.032× / S2 1.031× / P1 1.20× / pp512 1.38× — prefill parity crossed. T1 (GDN chunk_h rewrite) + T4 (decode glue fusion) closed negative (0 ms / −0.41 ms c8). Round-5 canonical was `tp8gdn` (19-var env, `.so 66b8fb13`, prefill 2160.066, S2 1895.6, P1 66,009.6; GDN recompute/chunk_o overrides −12.06 ms/36L, paired A/B). Rows chain: `tp8final` → `tp8repack` → `tp8hc` → `tp8moe` → `tp8gdn` → `tp8k6f` (+ control `tp8k6fo`; diagnostic `tp8k6off`/`tp8k6`). Builds/backups: `logs/k6_moe_build.log` (b1 a721d9e7), `logs/k6_moe_build2.log` (b2 45e121a9); `scratch/_C.abi3.so.{66b8fb13,a721d9e7,45e121a9}.bak`. Board: 0 containers / 0 live leases / rocm 0 % ×8; all agents stood down. Final report `notes/99_FINAL_REPORT.md`; round-6 record `notes/50_kernel_round6.md`; retro-4 `notes/40_retro_4.md`.
