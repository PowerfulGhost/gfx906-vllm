# 40 — Retro-3: incremental window 07:00 → 07:25 (round 5: GDN chunked config sweep + `tp8gdn` boot)

**Window** 2026-12-15 07:00:00 → 07:25:25 (+08:00). **Data as of 07:27**: `tp8gdn` attach row in (`results/scoreboard.csv` line 21, 07:22:52), S2 07:23:12, P1 07:25:25; measurement `DONE 07:25:25`; **teardown done by 07:26:39: 0 containers, 0 live leases**; 99/entry docs not yet updated (correct).
**Inputs**: `notes/40_retro_2.md` §2–§5, `notes/38` §13.1–13.3, `notes/34` addendum, `notes/33` §17 (committed blob == working copy), `results/kernel/moe/gdn-r5-20261215-0720/*`, `scratch/gdn_r5/*`, `logs/ab/server-tp8gdn-8100.log*`, `logs/tp8gdn/*`, `logs/quick_probe/gate-*tp8gdn/*`, `results/scoreboard.csv`, `results/2026-12-14/l3/*tp8gdn*`, `git -C gfx906-vllm`, `docker ps`, `infra/gpu_alloc.sh ls`, `list_agents`, `ps`, `find -newermt`, `/tmp/tp8gdn_measure.out`.

## 0. Headline (numbers first)

- **L1 record (paired A/B, 8 alternating rounds × 3 reps, CV 1.0 %):** `rec32` −0.2298 ms/layer = **−8.27 ms/36L**; `o64` −0.1018 = **−3.66**; combined **−0.3350 ms/layer = −12.06 ms/4096-token prefill** (base 1.690±0.2 %, cand 1.356±0.3 %, rounds −0.340…−0.334); additive −8.27 + −3.66 = −11.93 ≈ −12.06 ✓; **bitwise identical** (o 0/3,145,728; final 0/98,304).
- **`tp8gdn` row (measured, no waiver):** attach prefill **2160.07 t/s / TTFT@4096 1896.24 ms** (+22.2 t/s = +1.04 % vs tp8moe 2137.91 / +19.6 ms), c1 **17.957** (17.915; flat), c8 **51.532** (51.633; flat), TTFT@512 438.26 (flat); **S2 1894.9 / 1896.3 → mean 1895.6 ms (2160.8 t/s)** vs gate ≤1908 → pass by 12.4 ms; **P1 65973.6 / 66045.6 → 66.01 s** vs 66.578 → −568 ms (−0.85 %); gate GREEN; `sha 07f9ce3d1c`, `bin 66b8fb13`, `dirty=0`.
- **vs projection** (2151.5 t/s / S2 1902.1 / P1 66192): attach +8.6 t/s, S2 −6.5 ms, P1 −182 ms better → transfer ≈ 100–160 % of the −12.06 ms op delta (attach noise + tp8moe baseline drift; do not claim >100 % as mechanism). **Both pre-registered legs pass; S2/P1 are the solid ones.**
- **Cost:** 1 L1 lease 07:07:03–07:14:07 (7 min, 3 probe runs, 0 boots) + 1 boot (created 07:17:26, ready 07:20:00, gate 07:20:24–07:21:07, attach 07:21:07/07:21:53, S2 →07:23:12, P1 →07:25:25) + 1 commit `07f9ce3d1c` 07:16:32. **One spurious gate RED** (auto re-run: D max 66 > band 64; min D 4; corrupt = 1–3) cost ~1.5 min (45 s attach attempt + retry `--no-strict`, gate re-run GREEN); no row lost.
- **Compliance:** 13.1 ✓, 13.3-4 gate-first ✓, boot contract ✓, docs convergence ✓; **13.2-1 ✗** (prefill gate margin 0.1–0.15× noise; S2 2–3×) and 13.2-3 ✗ (no pre-written miss disposition).

## 1. Velocity (07:00 → 07:25): what did the 25 min buy?

- Bought: verified bitwise-identical **−12.06 ms/36L** (best config in swept space; next-best ≥ −11.5 ms at worse CV) → **0.977× → ~0.986× llama** (attach 2137.9 → 2160.1 t/s, S2 1914.15 → 1895.6 ms, P1 66.58 → 66.01 s) + the closure datum "GDN chunked config ceiling = −12 ms / 0.6 %" for `notes/99` §20 row 3.
- Marginal rate: **+0.6–1.0 % / 25 min ≈ 1.6–2.4 %/h** vs round-3 repack +4.3 % / 7 min ≈ 37 %/h, round-4 tail +0.9 % / 35 min ≈ 1.5 %/h → round-4-tail rate, 15–20× below the productive phase. Time: 7 min L1 + ~12 min boot/gate/attach/S2/P1 + ~5 min commit/docs (overlapping).
- **Honest verdict:** L1 clearly worth 7 min (0 boots, bitwise-safe, closes the config question); **the boot is the bet** — it proves +1.0 % (0.977× → 0.986×, real but no narrative change) and buys the "config levers exhausted" close-out line. Closing at `9853e3df85` (07:02) would have saved ~20 min and 1 boot. Worth it because the row landed 07:22:52 and passed both legs with **no waiver debate**; net negative if S2 had missed or the row slipped past ~07:30. **No further boot in this window**: config ceiling measured; remaining items are kernel redesign (QSA asm, MoE w2, HC epilogue, GDN kernel rewrite).

## 2. Efficiency

- **Boots:** exactly **1** engine boot (`tp8gdn`, 07:17:26; `qwen38-ab-tp8gdn-8100`; live lease `20261215-071726…` 8 GPU, expires 07:47). L1: **0** e2e boots → **L1-first respected** ✓.
- **L1 probe runs = 3, one 7-min lease** (07:07–07:12), 0 hangs: `validate.csv` = cold warm-up (baseline **1.924 ms/layer** vs steady 1.63–1.69, `gdn_r5_probe.py:123`; `rec_64x64_w4s2` delta −0.2584 vs paired −0.1018 = **2.5× inflated**; not cited in §17); `full.csv` = 24-arm single pass, baseline **1.666 → 1.877 (+12.7 %, +0.211 ms / ~1.5 min)**, late arms inflated (`o_64x64_w4s2` −0.1285 vs −0.1018), 2 `chunk_h` configs FAILED OutOfResources (LDS > 65536; expected); `paired.csv` = **L1 record** (8 alternating rounds × 3 reps, per-round median + CV; combined CV 1.0 %; `rec32s3` CV 31 % outlier −0.445 → excluded; base 1.690 (0.2 %), cand 1.356 (0.3 %)).
- **Waste:** 2 of 3 runs gave no usable delta (~4 of 7 min GPU), caught inside the same lease, 0 boots; the paired run alone (~1 min) was necessary → §13.4. `paired.log` records torch/GPU but not `vllm.__file__`/HEAD → §13.4-4.
- **Gate / `--check`:** external gate = FIRST measurement 07:20:24 → **GREEN 07:21:07**; attach 07:21:07; no `--no-check` anywhere. Auto-gate re-run → **spurious RED 07:21:52** (D max 66; §3d) → retry `--no-strict` 07:21:53, gate **re-run GREEN**, then c1 → prefill_4k → c8 → S2 → P1. Gate-first held on both attempts ✓.
- **Provenance** (`tp8gdn_measure.sh`): HEAD `07f9ce3d1c`, `.so` `66b8fb13…` mtime 06:17, `csrc newer than .so: 0`, `tree dirty: []`, 19-var env witness (`FLA_RECOMPUTE_TILE=32x32`, `FLA_CHUNK_O_TILE=64x64x4`, `FLA_CHUNK_H_TILE=16x4`, `MOE_TWO_PHASE=1`); server log: `FLA pin overrides active: chunk_fwd_kernel_o=BK=64,BV=64,w=4,ns=2 … chunk_h=BV=16,w=4,ns=2`; load 20.95 GiB / 57–79 s; KV cache **539,812**; row `dirty=0 bin_stale=0 csrc_dirty_since_build=0 gate=GREEN`, note "round-5 GDN overrides (retry --no-strict)".
- **L1 imports:** `vllm.model_executor.layers.fla.ops.{chunk,chunk_delta_h,chunk_o,wy_fast}`; probe ran 07:11–07:12 on a clean tree at `9853e3df85` (wy_fast/gfx906_pin edits landed 07:15:58, commit 07:16:32) → base = pre-round-5 engine code, candidate = same JIT op with BK/BV args.

## 3. Method compliance & new lesson

**(a) 13.1 L1-baseline rule — COMPLIANT ✓.** Base arm = engine's own modules and defaults: `recompute_w_u_fwd` autotuned (9 configs), `chunk_o` pinned `BK=32,BV=32,w2,ns2`, `chunk_h` `BV=16,w4,ns2`; docstring "baseline = engine config"; no copied kernel, no hipcc, no rebuild. Minor gap: `paired.log` lacks `vllm.__file__`/HEAD → §13.4-4. (Same-op A/B, best form of 13.1-3.)

**(b) New lesson — single-pass sweeps drift; only alternating paired A/B is an L1 record.** Cold baseline 1.924 → steady 1.69; within-run drift +12.7 % (`full.csv`); wrong deltas (2.5× on `validate`, late arms inflated on `full`). Paired A/B (8 rounds × 3 reps, per-round median + CV) gives base 1.690±0.2 % / cand 1.356±0.3 %, combined CV 1.0 %, and exposes bad arms (`rec32s3` 31 %). → **§13.4**.

**(c) Units — §17 ×36 ✓; raw artifacts keep ×48 residue.** Committed `notes/33` §17 title/table use **×36** (`−12.06 ms/×36`; 36 = 12 blocks × 3 GDN; 48 = 36 GDN + 12 QSA, s9.2); working copy == committed blob. But `full.csv`/`validate.csv` only have `delta_48`; `full.log:3` says `x48 = 80.0 ms` and its `per-prefill` column is ×48 (`rec_32x32` −10.3 ms = −0.215×48; true ×36 = −7.7 ms); `paired.csv` has both `delta_48` and `delta_36`. **Cite only `paired.csv`/§17; ×36 = delta_48 × 0.75.** → §13.4-3.

**(d) Gate calibration — VIOLATION of 13.2-1 (and 13.2-3), plainly.** Pre-registered `prefill ≥ 2150 or S2 ≤ 1908` from projected 2151.5 / 1902.1: prefill margin **+1.5 t/s = 0.07 %** vs attach noise ±10–15 ms ≈ **±11–17 t/s** → **0.1–0.15× noise**; S2 margin **5.9 ms** vs ±2–3 ms → **2–3×**; the "or" gate passes on whichever cell noise favours; §17 pre-writes **no disposition** for a miss <1× noise ("predicted to pass on both legs by a hair"). Outcome: attach prefill 2160.07 passes 2150 by +10 t/s ≈ 0.6–0.9× noise (consistent with the projection mean — not independent evidence); **S2 1895.6** passes 1908 by 12.4 ms ≈ **4–6×** noise and beats baseline by −18.6 ms = **6–9×** noise; P1 −568 ms vs ±80 ms = **7×** noise. **Accept on S2/P1 + op-level + cross-cell consistency; prefill leg directional only**; log the 13.2-1 defect in 99 §19.2 (13.2-4).
**New live lesson — D band `[3,64]` too tight:** same boot, three gate evals: external D=[4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61] (max 61 → GREEN); quick_probe auto re-run D=[4,4,4,4,4,24,27,27,27,27,27,27,27,61,61,66] (**max 66 > 64 → RED**); retry GREEN. min D = 4 in all; PPL healthy (prompt 1.23188, c8 1.072–1.251); corruption signature = **1–3**; D varies run-to-run (24↔27, 61↔66) → max > 64 with min ≥ 4 is healthy tail. `notes/38` §11 line 438 ("3-64; healthy 4-51") is stale. → **§13.5**.

**(e) Boot contract — FOLLOWED ✓.** L1 07:07–07:12 → impl edits 07:15:58 → commit `07f9ce3d1c` 07:16:32 → boot created 07:17:26. `git diff --stat 9853e3df85..HEAD` = `wy_fast.py` (+29), `gfx906_pin.py` (+189/−36 region), `notes/33` (+78): **Python-only, no csrc**, `.so` `66b8fb13…` unchanged (mtime 06:17), `csrc newer than .so: 0` → no rebuild drift confound; tree clean during boot. No probe on GPUs during load: L1 lease released 07:14:07; no `results/kernel/*` or `scratch/*` outputs after 07:12; boot lease 07:17:26; gate started 07:20:24 = 24 s after `Application startup complete` 07:20:00. Only mtimes 07:15–07:25: `notes/33` 07:15, lease json/lock 07:17, `tp8gdn_measure.sh` 07:17, `logs/tp8gdn/*` 07:20–07:21. (`scratch/pp4-tree/.../wy_fast.py` 07:15:58 = **hardlink** to `gfx906-vllm`'s file — same inode, link count 2; stale worktree, 19 pre-existing dirty files; no writes at 07:15–07:25.)

## 4. Org / queue + idle check

- **Board 07:20:42:** 1 container `qwen38-ab-tp8gdn-8100`; `gpu_alloc.sh ls`: free 0; 1 live lease `20261215-071726-g292-z20-0-cf4faa95` (8 GPU, expires 07:47, label `gdn-tp8gdn-boot`); 1 dead lease `20261213-181856…` (expired yesterday 19:18:56; bookkeeping only, no hold — cosmetic cleanup for QM). 07:25:02: engine + P1 client `distracted_carson` (l3_e2e `docker run --rm`, normal, started 07:23:12). **07:26:39: 0 containers, 0 live leases** → teardown complete, only the dead record left.
- **Agents (list_agents 07:21):** running = lead, quartermaster, moerepack, retro-3; **all others inactive**, incl. doc-writer, roofline-model, reval2 → docs owners NOT woken before the row ✓ (avoids round-4's 4–6 commits/round). moerepack: L1 lease 07:07:03–07:14:07 released ✓; no lease held. **No agent idle > 30 min while holding a lease.**
- **Docs churn:** repo commits since 07:00 = **4**: 3 retro-2 close-out (07:01:49, 07:02:08, 07:02:46) + 1 round-5 `07f9ce3d1c` (code + `notes/33` §17 in one commit). 06:00–07:00 had 8. Round-5's own docs footprint: **1 commit, 1 note**; 99/29/queue_status untouched before row accepted ✓ → retro-2 docs rule works. Post-row: one close-out pass (99 §20 + entry docs + mirror) — do not fan out.
- **Blocking:** none; attach row in 07:22:52, S2 07:23:12, P1 07:25:25, teardown 07:26:39. Pending: 99 §19.2/§20 + entry-doc Last update + mirror, spurious-RED note, `--check` pin re-pin. Wake doc-writer **once**, after lead posts the row.

## 5. 立即执行 — 2 rule changes (lead applies; retro-3 edits only this note)

### 5.1 `notes/38_cheap_validation.md` — new **§13.4** (after §13.3): paired A/B + drift

```markdown
### 13.4 L1 sweep 必须交替配对 A/B；单遍扫描的 delta 在 baseline 漂移 > 5% 时作废（2026-12-15 07:25，retro-3）

**教训（round-5 GDN chunked；代价：2 个单遍 run 作废 ≈ 4 min GPU，幸在同一 lease 内发现）**：单遍 sweep 的 baseline 会漂：
`validate.csv` 冷机 baseline **1.924 ms/layer**（稳态 1.63–1.69），`rec_64x64_w4s2` 的 delta 被算成 −0.2584 ms（−12.4 ms/×48），
配对真值 **−0.1018 ms（−3.66 ms/×36）**，夸大 2.5×；`full.csv` baseline 1.666 → 1.877 ms/layer（**+12.7 %** / ~1.5 min），
晚段 `o_64x64_w4s2` 被抬到 −0.1285（真值 −0.1018）、`chunk_h` 臂整体虚高。只有配对 A/B 可信。

**规则**：
1. L1 量化（config/tile/op 级）必须用**交替配对 A/B**：同一进程内 `(base, candidate)` 逐轮交替 ≥8 轮 × 每轮 ≥3 rep；
   报 **per-round delta 的中位数 + round-CV**，同时报 base/cand 的 ms 与 CV；`rounds`/`reps` 写进 run log 与 CSV。
   round-CV > 5% 的 arm 不进结论（`rec32s3` CV 31% 弃；`rec32+o64` CV 1.0% 用）。
2. 单遍 sweep 只能粗筛方向（缩到 1–3 个候选），**不得**作为 L1 记录、不得用于 ×36 外推或 e2e 投影/验收线；
   单遍 run 内若 baseline 首尾差 > 5%，该 run 的 delta 全部作废（标 `VOID: baseline drift`，如 `validate.csv`/
   `full.csv`），重跑配对 A/B。
3. 外推单位写死 arch 层数：GDN **36**（12 块×3）、MoE **48**；CSV 列名显式 `delta_36`/`delta_48`，禁止复制他轮约定
   或写裸 `per-prefill`。round-5 的 `full.csv`/`validate.csv` 只带 `delta_48`、`full.log` 的 `x48`/`per-prefill` 均为
   ×48 残留（`rec_32x32` −10.3 实为 −7.7 ms/×36）——已作废；引用只认 `paired.csv` 与 `notes/33` §17。
4. run log 记 `vllm.__file__` + tree HEAD + `torch.__version__` + GPU；L1 在 commit 前、树干净时跑。
```

### 5.2 `notes/38_cheap_validation.md` — new **§13.5** (after §13.4): acceptance arm + D band

```markdown
### 13.5 验收臂必须是余量 ≥ 3× cell 噪声的 cell；batch-8 D 带按健康分布重标（2026-12-15 07:25，retro-3）

**教训 A（round-5 gate，违 13.2-1）**：预注册 `prefill ≥ 2150 或 S2 ≤ 1908`（投影 2151.5 / 1902.1）。prefill 余量
1.5 t/s = 0.07% vs attach 噪声 ±10–15 ms ≈ ±11–17 t/s → **0.1–0.15×** 噪声；S2 余量 5.9 ms vs ±2–3 ms → **2–3×**；
且 §17 未预写 miss < 1× 噪声的处置（13.2-3）。"或" 门实际由噪声决定。实测 attach prefill 2160.07（超门 +10 t/s ≈
0.6–0.9× 噪声）——过门但不构成独立 lever 证据；S2 1895.6（−18.6 vs tp8moe = 6–9× 噪声）与 P1 66.01 s（−568 ms = 7×
噪声）才是接受证据。**教训 B（tp8gdn 实测）**：D 带 `[3,64]` 上界太紧——同一 boot 三次 gate：外部门 D max 61 GREEN；
quick_probe 自动重跑 D=`[4,4,4,4,4,24,27,27,27,27,27,27,27,61,61,66]`，**max 66 > 64 → 误 RED**（min 4；corruption
签名 = 1–3；PPL 全健康）；retry 自动门 GREEN。D 逐次运行会变（24↔27、61↔66）。

**规则**：
1. 预注册逐 cell 写 `余量 = (gate − 基线) / 实测 cell 噪声`；**余量 < 3× 的 cell 只能作方向性观测，不得作为接受臂**；
   预期 e2e delta < 1× attach 噪声的 lever（−12 ms ≈ +13.6 t/s vs ±11–17 t/s），禁止用 attach prefill 做验收线——
   用 S2/P1 作接受臂，prefill 只报方向。
2. 若坚持写 prefill 门，阈值须离基线 ≥ 3× 噪声（本轮应 ≥ 2138 + 30…45 ≈ 2170），否则不写；并预写 "miss < 1×
   噪声" 处置（默认：按余量 ≥3× 的 S2/P1 臂 + 跨 cell 一致 + op-level 确认，lead 书面豁免）。
3. batch-8 D 判据改为：**min(D) ≥ 4 且无 1/2/3**（corruption 签名）；上界放宽到扫描上界（如 ≤ 256）或去掉，并按
   最近 ≥10 次健康 boot 的 D 分布重标（本轮健康实测 4–66；旧标 "4-51 / 3-64" 已过时）；同一 boot 的 D 多次重跑取
   并集，不得单次 max 超界即判 RED。
4. 误 RED 必须留痕：首轮 RED 的 gate 目录与 quick_probe.log 原样保留（本轮 `gate-20261214T232107Z-tp8gdn` +
   `logs/tp8gdn/quick_probe.log`）；retry 必须重跑 gate（`--no-strict` 不放行 numerics）；row note 写
   "gate GREEN on re-run after spurious D-band RED (max D=66)"。
```

## 6. Retro-2 rule compliance verdict

- **§13.1 L1 base arm = engine's own op — YES ✓**: engine modules + engine defaults in `base_state()`; clean tree at `9853e3df85`; no copied kernel/hipcc; only gap = `vllm.__file__` not logged (§13.4-4).
- **§13.2-1 gate margin ≥ 3× cell noise — NO ✗**: prefill +1.5 t/s vs ±11–17 t/s = 0.1–0.15×; S2 5.9 ms vs ±2–3 ms = 2–3×; "or" gate noise-decided (both legs passed anyway). **§13.2-3 pre-written miss <1× disposition — NO ✗**: §17 only "predicted to pass on both legs by a hair"; no disposition rule. **§13.2-4 (calibration defects → 99 §19.2) — open**: no waiver needed; record the 13.2-1 defect + spurious RED there.
- **§13.3-1 prefill-only null band (c1 ±0.05 / c8 ±0.2) — YES ✓**: c1 17.957 vs 17.915 (+0.042), c8 51.532 vs 51.633 (−0.10); both flat. **§13.3-3 `--check` pin — open**: no `--check` run; pin still at tp8final ±10 %; re-pin to `tp8gdn`/canonical in close-out.
- **§13.3-4 gate-first literal — YES ✓**: external gate 07:20:24–07:21:07 GREEN before attach 07:21:07; retry cells after gate re-run GREEN 07:21:53.
- **§34 addendum-1/2 boot contract — YES ✓**: L1 07:07–07:12 → code 07:15:58 → commit 07:16:32 → boot 07:17:26; Python-only, `.so` `66b8fb13…` unchanged, csrc newer 0, dirty []; no probe during load.
- **§34 addendum-4/7 docs frozen, 1 docs commit/round, no docs owners before row — YES ✓**: 4 commits since 07:00 = 3 retro-2 tail + 1 round-5 (`07f9ce3d1c`, code + notes/33 only); doc-writer/roofline/reval2 inactive; 99 untouched before row.
- **§34 addendum-5 phase boundary — borderline → now closed**: this boot was the last config lever (GDN chunked ceiling = −12 ms); after the row lands, no further boot; remaining = kernel redesign.

## 7. Contradictions / open items for lead

1. **Spurious gate RED is in the logs, not corruption:** `gate-20261214T232107Z-tp8gdn` (D max 66) + `logs/tp8gdn/quick_probe.log` show RED 07:21:52; external gate same boot GREEN 07:21:07 (D max 61); retry gate GREEN. PPL healthy; min D = 4 (corrupt = 1–3). Row note says only "(retry --no-strict)"; do not let 99/entry docs say "tp8gdn gate RED" without "spurious D-band, re-run GREEN"; do not suppress the first RED either. `notes/38` §11 line 438 "3-64 / healthy 4-51" is stale.
2. **99/entry docs/mirror not yet updated for round 5** (grep 07:24: only 2137.9 / 2140.0 / 0.977×; no tp8gdn row). Correct order: lead posts row + 13.2-1 defect in 99 §19.2 → one close-out commit (99 §20 row 3 GDN config ceiling closed, 0.986×, entry-doc Last update, mirror). One doc-writer wake, one commit — no fan-out.
3. **Raw-artifact ×48 residue** vs committed §17 ×36: `full.csv`/`validate.csv` `delta_48`; `full.log` `x48 = 80.0 ms` and `per-prefill` = ×48; `paired.csv` has both. §17 + paired.csv consistent; citing full/validate requires ×36 = delta_48 × 0.75.
4. **Transfer >100 %:** attach +22.2 t/s (vs +13.6 projected), S2 −18.6 ms (vs −12.0), P1 −568 ms (vs −386) — all better than projection; attach within noise, S2/P1 3–7× noise but possibly includes tp8moe baseline drift. Report "at least the projected −12.06 ms/36L; measured e2e −0.85 % P1 / −18.6 ms S2"; do not claim >100 % transfer as mechanism.
5. **`validate.csv` is a warm-up run** (cold 1.924 vs steady 1.63–1.69) beside the record; add a one-line `README`/`NOTE` in `results/kernel/moe/gdn-r5-*/` or rely on §17/§13.4-3.
6. **Row facts:** `results/scoreboard.csv` 21 lines (header + 20 rows); last row = `tp8gdn` attach 07:22:52; `c8 51.532` flat vs 51.633 (band 51.0–53.5) ✓; `prefill_4096 2160.066` (first row > 2150); `.so 66b8fb13` unchanged; S2/P1 not in scoreboard (l3 dirs only) — state them from `results/2026-12-14/l3/20261214T232252Z-tp8gdn-s2` / `…232313Z-tp8gdn-p1`.

*Sources: `results/kernel/moe/gdn-r5-20261215-0720/{paired.csv,paired.log,full.csv,full.log,validate.csv,lease.env}`, `scratch/gdn_r5/{gdn_r5_paired.py,gdn_r5_probe.py,tp8gdn_measure.sh}`, `notes/33` §17 (commit `07f9ce3d1c`), `git -C gfx906-vllm log/diff/status`, `logs/ab/server-tp8gdn-8100.log*`, `logs/tp8gdn/*`, `logs/quick_probe/gate-*tp8gdn/*`, `results/scoreboard.csv` line 21, `results/2026-12-14/l3/*tp8gdn*`, `/tmp/tp8gdn_measure.out`, `docker ps`, `infra/gpu_alloc.sh ls`, `list_agents`, `ps`, `find -newermt`.*
