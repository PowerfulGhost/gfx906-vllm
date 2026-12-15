# 40 — Retro-5: independent audit of the round-6 close (09:22–09:28)

Window audited: round 6 (07:53–09:21), close pushed. Audit by retro-5 (not the lead), 09:22–09:28.
Inputs: `40_retro_4` (121-line post-edit == docs copy), `50`, `38` §4/§12/§13.4–8, `99` §1/§17–§22, `37` rev 5.26, `29` §Q, `33` §18/§19, `49` §8.1/§8.2, `40_retro_3`, scoreboard rows 22–26, `logs/tp8k6*`, `scratch/k6_*`, `git log 30f0771429..HEAD` (16 commits), diffstat. Audit-time HEAD **`cb865892a9`** (2 commits past `33177de935`; see C).

## 0. Headline (4 dimensions)

- **A Arithmetic: 12/12 core checks exact; 1 unallocated remainder** — parity/transfer/c8/sha/env/KV all recompute; the b1 c8 regression leaves **+0.43 ms (20.8 %)** unallocated and unflagged.
- **B Consistency: canonical/control/diagnostic/env agree** across 99/37/29/33/49/50/38/scoreboard/logs; stale sweep clean except **1 live "must re-pin" (50 §5-6)**, 1 historical "current canonical is tp8gdn" (38:361), **two `tp8k6` row-note defects**, and the **QSA −220 vs −121 ms** wording split.
- **C Compliance: 7/7** — §13.4 paired A/B, §13.5 margins (S2 27–41×, P1 35× noise; c8 0.3×-band guard), §13.6 rule text matches the trap; §13.7/§13.8 **present** (09:22, `cb865892a9`; retro-4 renumbered 134→121 lines).
- **D Efficiency/org:** 4 boots + 1 warm re-attach, 0 failed, 0 wasted; 2 rebuilds both critical path; c8 trap ≈25–28 min ≈30 % of window, **worth it** (would ship c8 +4.1 %, outside band 50.8–53.0); 16 commits = 3 engine + 13 docs; board 0/0, no idle lease holder; **2 of 3 user steers not attributed**.
- **E Open items:** order consistent in 50 §5 / 99 §20 / 37; QSA −220 vs −121 and w1 −50…−70 vs ~50–77 mismatches; 50 §5-6 stale pin; 29/38 carry no round-7 order (not contradictory).
- **Verdict: audit clean — 30 checks, 0 numeric mismatches; 6 documentation/provenance gaps (all docs-only; no number, row or gate claim is wrong).**

## A. Arithmetic (recomputed)

- 2260.634/2190 = **1.03225** → 1.032× ✓; S2 4096/1.81325 = **2258.93 ms**, /2190 = **1.03147** → 1.031× ✓; P1 131072/63.2302 = **2072.93 t/s**, /1728 = **1.19961** → 1.20× ✓; pp512 1181.6/857 = **1.3788** → 1.38× ✓.
- Transfer: −56.6 − 22.2 = **−78.8 ms** nominal vs ΔS2 **−81.75** (103.7 %) and ΔTTFT@4096 **−85.50** (108.5 %). T2 e2e 22.2/81.75 = **27.2 %** of ΔS2; as ms, S2-residual **−25.15**, TTFT-residual **−28.9** → 99's "−25…−27 ms" is S2/chain-based, TTFT reaches −28.9 (conservative, not wrong).
- c8: 51.580 → 51.670 = **+0.090** ✓; b1 51.559 → 53.643 = **+2.084** (+4.04 %, warm 53.665 ±0.02) ✓. Op-level M=8 87.2 → 121.6 µs/layer = +34.4 × 48 = **+1.651 ms** = 79.2 %; **remainder +0.433 ms (20.8 %) unallocated** (grep 0.43/0.433/remainder: none). 50 §3 says "NOT JIT/noise/routing", but 50 §5-6 / 99 §19.2 say T2's 3e-5 flips decode routing, shifting c8 **±1–2 ms**, and the b1 pair is control pre-T2 vs treatment post-T2 → remainder plausibly T2-routing, not excluded. **Overclaim + gap.**
- `.so b2 45e121a9…` = `tp8k6fo`/`tp8k6f` `binary_c`; b1 `a721d9e7` = `tp8k6off`/`tp8k6` ✓. KV **536,707** all four rows ✓. env_sha 56563a5d on `tp8k6`×2/`tp8k6f`; 17f12669 on `tp8k6off`/`tp8k6fo` ✓. Env: 19 base + `MOE_W2_LOOP=16` + `QSA_PREFILL_FULLTAIL=1` = **21** canonical, 19 control ✓.

## B. Consistency

- Canonical `tp8k6f`: 99 §1/§17.4/§22, 37 rev 5.26, 29 §Q, 50 §4, 33 §19, 49 §8.2, row 26 agree on numbers/`45e121a9`/`428a312ace`/21-var/`56563a5d`/536,707 ✓. Control `tp8k6fo`: 99:900, 50:55, 37:823, row 25 ✓. Diagnostics: 99:898–900, 50 §3, 49 §8.2, rows 22–24 ✓.
- Stale sweep: `2160.066`/`2137.9`/`51.53` only preceding-row or dated history; `0.986×` only round-5/history or "0.986→1.032" chains; `tp8gdn` canonical only dated Rev 5.25 (37:673/1571/2341, 29:1406); `tp8k6f` prefill never 2159/2161 (those are `tp8k6fo`/S2-rep values) ✓.
- **Live stale (1):** 50 §5-6 (210–212) "re-pin `--check` to `tp8k6f` (currently `tp8gdn` … **must re-pin**)". Pin done 09:10: `bench/quick_probe.py` REF = `tp8k6f` (190ff), 38 §4/§12, 99 §17.4/§21.1/§22, 37 remaining. Pin-fix `d87ee776de`/`33177de935` fixed 99/37, **missed 50 §5**. **Historical stale:** 38:361 "current canonical row is `tp8gdn` … pin is now `tp8gdn`" in a "history" paragraph.
- **`tp8k6` rows 23/24:** 08:36:01 row (JIT attach 1544.696/2651.655; 21-var; sha `f5582a8af1`; `.so a721d9e7` b1; `bin_stale=1`) **is not marked JIT-polluted in its note** — copied from `tp8k6off`: "tree `807ee3a83a`" (build anchor, not row sha), only `MOE_W2_LOOP=16`, QSA flag/T2 tree omitted. 08:39:51 warm row (2267.821/1806.139) says "**canonical row**" — misleading (canonical *`tp8k6`* cell, diagnostic; canonical = `tp8k6f`). 99:899 lists only the warm row; 50 §3/§19.2 + 99 §19.2 do flag the JIT row, but the scoreboard note itself is wrong/under-marked. **Fix notes** (or annotate 50 §3).
- **b1 control pre-T2:** recorded — 50:122–123 ("`f5582a8af1` landed during load — the control imported the pre-T2 `qsa.py`, QSA flag absent"), 49:748–751, 33:1411. 99:898/§17.5–§19.2 omit the pre-T2 asymmetry (only "no drift"); one clause closes it. **`bin_stale`:** b1 artifact explained (38 §13.7; 99:831/§17.4; 0 csrc newer; op A/B proves kernel in binary); b2 `bin_stale=0` ✓.
- **T2 L1 miss + rule:** −22.2 vs ≥ −25 = **−11.2 % (2.8 ms)**, recorded as miss adopted on the pre-registered e2e S2 arm, not an L1 pass (99 §19.2, 50:68/170, 49 §8.1/§8.2) ✓. 49:731–732 pre-registers "treatment S2 ≤ control S2 − 55 ms adopts both"; 50:170 adds |Δc8| ≤ 0.3 and ΔP1 ≤ −1500. The c8 leg matches §13.6-2 (">0.2 ms fail"; 0.3 stricter). "Pre-registered" is asserted in 49/50/99; **no timestamped rule text** embedded (08:19–08:20 statement not quotable) — minor evidence gap, not a contra.

## C. Compliance with the just-written rules

- **§13.4:** T3 in-engine op A/B (3905.2 → 2779.4/2725.4 µs/layer, bitwise sha256 `29b8c144…`); T2 paired rounds (11.87–11.96 → 10.03–10.10, CV 0.1–0.2 %); rebuild drift isolated by same-binary control (control ≡ tp8gdn ±0.1 %). ✓
- **§13.5:** ΔS2 −81.75 vs ±2–3 ms = **27–41×**; ΔP1 −2805.3 vs ±80 ms = **35×**; leg margins S2 26.75 ms over −55 = 9–13×, P1 1305 ms over −1500 = 16×. Δc8 +0.09 vs ±0.3 ms = **0.3×** — non-inferiority guard, not an acceptance arm; b1 +2.10 failed it by 7×. ✓
- **§13.6:** rule text (620–629: band 50.8–53.0, ">0.2 ms 即 fail", keep failed row) matches: b1 53.643 outside band → disallowed, fixed `428a312ace` (`n_tokens >= 128`), b2 51.67; row kept, attribution 50 §3 + 99 #23 ✓. Trap caught by the pre-registered |Δc8| ≤ 0.3 leg before adoption, not after ✓.
- **§13.7/§13.8:** **present** in `notes/38` 631–665 (commit `cb865892a9`, 09:22); 40_retro_4 §5 rewritten to cite them (121 lines == docs copy); 13.8 = warmup_4096 before attach, cold-JIT ~0.76 s as serving caveat, >512-row warmup follow-up — consistent with 99 §19.2/§22.2, 50 §3 ✓.

## D. Efficiency / org

- Boots: **4 + 1 warm re-attach**, 0 failed, 0 wasted: `tp8k6off` (created 08:19:15, row 08:25:07), `tp8k6` (08:30:21, row 08:36:01 JIT), warm re-attach 08:39:51, `tp8k6fo` 08:54:26, `tp8k6f` 09:04:49. JIT cell recovered by one 1.5-min re-attach; warm-up now in `tp8k6_measure.sh` (38 §13.8).
- Rebuilds: **2** — b1 `a721d9e7` 08:09:23, b2 `45e121a9` 08:47:51; both critical path. **c8 trap cost:** 08:36 → 09:04 = 1 rebuild + 2 boots ≈ **25–28 min = 30–34 %** of the 82-min window. Worth it: alternative = ship c8 53.64 = **+4.1 %** vs 51.58, outside 50.8–53.0, a decode regression on a prefill round; diagnosis also produced §13.6. Payback: −81.75 ms S2 / −2.8 s P1 + clean c8. If c8 +4.1 % had been acceptable, b1 already had S2 −83.85/P1 −2.82 s and could have closed ~08:40; it was not acceptable.
- Commits: `30f0771429..HEAD` = **16** = **3 engine** (`807ee3a83a`, `f5582a8af1`, `428a312ace`) + **13 docs** (incl. `cb865892a9`); `33177de935` was HEAD at 09:21; tree clean, branch `gfx906-opt`, HEAD `cb865892a9`. `428a312ace..HEAD` = 14 files, docs-only after the engine commits (csrc diff `a1b7c9e9da..HEAD` = `moe.cuh`).
- Agents: lead + retro-5 running, **all others inactive** → no idle agent can hold a lease. Board **0 containers / 0 live leases** per QM (`queue_status.md` 09:16 / `0b2a5de218`); not re-queried (read-only).
- **User steers (3):** (1) parallel csrc/HIP builds → scratch `hipcc`: recorded **only** in 40_retro_4 §3 ("user's pushback was right"), not in 50/99 §18; (2) "slow is fine, no 9:00 rush" → same-binary control pair + M-gate: outcomes recorded (50 §4, 99 §17.5/§19.2), steer not attributed; (3) "llama.cpp prefill far from HW ceiling" → yardstick: "reference yardstick" 99:75/§15.4/§16.6/29 §Q + 18.4/37 remaining, but explicit "not the wall" attribution absent. → **flag: 3-line "user steers → consequences" in 50 §0/99 §18.4.**

## E. Open items (round 7)

- 50 §5: w1 expert-loop (−50…−70 ms/48L) > QSA HIP (−220 ms class) > HC 8-row/Q8 > HC epilogue 18–21 ms > GDN deprioritized (−6.5…−10.4 ms/36L at 1.5–2 h) > warmup tooling.
- 99 §20 / 37: w1 **~50–77 ms/48L**; QSA **~121 ms/12L residual**; HC 8-row/Q8 **c8 −1.5…−2.0 ms** (−0.9…−1.0 c1); HC epilogue 18–21 ms; GDN deprioritized; warmup + re-pin done. 29 §Q = row/parity; 38 §13.7/§13.8 = warmup/pin rules; no round-7 order there (not contradictory).
- **QSA mismatch:** 50 §5-2 and 40_retro_4 §6 say "**−220 ms class**"; 99:1541/37:734/845/901/1777 say residual **≈121 ms/12L**; 99:1544 qualifies "−220 ms class **if** narrow+fulltail is replaced wholesale". Fix 50 §5-2 + retro-4: "residual ≈121 ms/12L; −220 only if the 296 ms trace family goes".
- **w1 mismatch:** "−50…−70" (50 §5, retro_4) vs "~50–77" (99/37); both project 7.09 ms/layer = 340 ms/48L, 48 % useful bytes. Unify (suggest −50…−77). HC 8-row/Q8 has no number in 50 §5. Warmup: 50 §5-6 / 99 §20 / 37 / 38 §13.8 / 40_retro_4 ✓; re-pin stale only in 50 §5-6 (see B).

## 立即执行 (2 items, docs-only)

1. **Stale pin text:** `notes/50` §5-6: drop "re-pin `--check` to `tp8k6f` (currently `tp8gdn` … **must re-pin**)" → "`--check` re-pinned to `tp8k6f` 09:10 (38 §4/§12)"; `notes/38` §4 history: "current canonical row is `tp8gdn`" → "round-5 canonical was `tp8gdn`; round-6 canonical is `tp8k6f`". Only live contradiction with the pin state; the pin-fix pass missed 50.
2. **Caveat/attribution pass:** (a) allocate the **+0.43 ms** c8 remainder or mark unallocated; replace "NOT … routing" with "routing not excluded (T2 3e-5 token flips shift c8 ±1–2 ms; op-level = 1.65 of 2.08)"; (b) row notes: 08:36 `tp8k6` add "JIT-polluted attach (1544.7/2651.66); row tree `f5582a8af1`; `.so a721d9e7` b1"; 08:39 row "canonical row" → "canonical `tp8k6` cell (b1) — diagnostic, not canonical"; (c) 3 user steers → consequences block; (d) QSA −220 → ≈121 ms/12L, w1 range unify; (e) in-flight 50 pre-registration sentence: replace "mtime 08:18" with "created 08:14:32, last edited 09:07:47 after the row; rule stated in 08:19–08:20 briefs" (see G); fix `scratch/k6_moe/e2e_rows.csv` `tp8k6` tree → `f5582a8af1`.

## F. Check log (30 checks, 0 numeric mismatches)

A1 1.032× / A2 S2 2258.93 ms = 1.031× / A3 P1 2072.93 = 1.20× / A4 pp512 1.38× / A5 transfer −78.8 vs −81.75, −85.5 / A6 T2 share 27.2 % / A7 c8 +0.09 ✓, b1 +2.084 = 1.651 + **0.433 unallocated** ✗ / A8 `.so` b1/b2 ↔ rows / A9 KV 536,707 ×4 / A10 env_sha ×5 / A11 env 21 vs 19 / A12 vs-tp8gdn deltas (prefill +4.66 %, S2 −82.35, P1 −2779.4) ✓.
B1 canonical ×7 docs + row / B2 control ×4 + row / B3 diagnostics ×4 + rows / B4 stale-number sweep clean / B5 **50 §5-6 live stale** ✗ / B6 **38:361 stale wording** ✗ / B7 **rows 23/24 notes** ✗ / B8 pre-T2 b1 control recorded (50/49/33; not 99) / B9 bin_stale b1/b2 ✓ / B10 T2 miss + adoption recorded ✓ / B11 pre-registration: see G.
C1 §13.4 ✓ / C2 §13.5 S2 27–41×, P1 35×, c8 0.3× guard ✓ / C3 §13.6 text↔event ✓ / C4 §13.7–§13.8 present, 09:22 ✓.
D1 4+1 boots, 0 failed / D2 2 rebuilds critical path / D3 c8 trap 25–28 min, worth it / D4 16 commits = 3 engine + 13 docs / D5 board 0/0, agents idle / D6 **2 of 3 steers unattributed** ✗.
E1 w1 range mismatch ✗ / E2 **QSA −220 vs −121** ✗ / E3 HC/GDN/warmup consistent / E4 29/38 no order list (ok).

Log spot-check (`logs/tp8k6f|tp8k6fo|tp8k6/measure.out`): S2 reps 1813.4/1813.1 → 1813.25; P1 63201.7/63258.7 → 63230.2; control 1897.1/1892.9 → 1895.0 and 66009.3/66061.7 → 66035.5; c1/c8 17.94/51.67 and 17.97/51.58; `tp8k6` 08:36 row c8 53.66, prefill 1545; `tp8k6f` warmup_4096 = 1834.57 ms (matches 99 §22.2 step 0b) ✓. Note: per-boot `ACCEPTANCE (S2 <= 1880 or prefill >= 2200)` is the harness's provisional 2-cell line (`tp8k6fo` reads MISS by design); the round-6 acceptance is the 3-leg same-binary pair rule above — not a conflict.

## G. In-flight fix pass observed at 09:28–09:29 (and one provenance correction)

- At audit read the lead's `docs/gfx906-notes/` working tree had an **uncommitted fix pass** (99/50/40_retro_4/38, +45/−19) addressing B5 (50 §5-6 re-pin, 38:361), the c8 remainder/routing caveat (50 §3), QSA −220→≈121 ms/12L, w1 −50…−77 and HC −1.5…−2.0 c8; `notes/` copies were still pre-fix. Findings B5–B7/E1–E2 describe the state at audit read; confirm the commit lands and mirrors to `notes/`.
- **Provenance correction to the in-flight pre-registration sentence** (50:175–178 claims the rule is "encoded in `scratch/k6_moe/k6_compare.py` (mtime 08:18)"): `stat` shows **Birth 08:14:32, Modify/Change 09:07:47** (row `tp8k6f` accepted 09:04:49); the only `__pycache__` is 09:07:47, and no 08:14–08:20 copy survives. So "mtime 08:18" is **false** — the honest wording is: "comparator created 08:14:32; rule stated in the 08:19–08:20 lead briefs; file last edited 09:07:47 after the row (content not byte-preserved)" — pre-registration still supported by the 08:19–08:20 briefs + 08:14 birth + adoption behaviour (control pair), but not by an untouched artifact. **Do not write "mtime 08:18".**
- `scratch/k6_moe/e2e_rows.csv` (09:08:32): the `tp8k6` row says `tree_head=428a312ace`, but scoreboard/50/49 say **`f5582a8af1`** (428a312ace is the b2 tree) — scratch-only arti fact; flag, don't cite.

**Bottom line:** round-6 close is numerically and evidentially sound — 0 wrong numbers, 0 wrong rows, adoption/gate logic matches the pre-registered rules; gaps are documentation/provenance only (50 §5-6 stale re-pin, 38:361, two `tp8k6` row notes, c8 +0.43 ms remainder / "NOT routing" overclaim, QSA −220 vs ≈121 ms/12L, 2/3 user steers unattributed, and the in-flight "mtime 08:18" claim) — all fixable in one docs commit, none touching the canonical row or the parity claim.

## H. Scope / limits of this audit

- Read-only: no re-run, no rebuild, no board/lease query, no git action; scoreboard + logs + notes + git history only; audit-time HEAD `cb865892a9`; `docs/` working tree had an uncommitted fix pass (G).
- Not independently verified end-to-end: slopes/noise bands (took ±2–3 ms S2, ±80 ms P1, ±0.3 ms c8 from §13.5/38 §6), per-op L1 raw CSVs (cited via 50/49/33), and the 08:19–08:20 briefs (not preserved in files).
- Line counts at read: retro_4 121 (prompt said 134; edited 09:22), scoreboard 26 lines = 25 rows + header (37 cols) ✓, notes/50 224 lines.

**One line for the user (本次复盘改变了什么):** Independent audit of the round-6 close: all numbers, parity, env/sha and gate logic check out (S2 −81.75 ms = 27–41× noise, P1 −2.8 s = 35×), the M=8 c8 trap was correctly caught and fixed by the pre-registered |Δc8| ≤ 0.3 leg; only docs remain — a stale "must re-pin" in `notes/50`, two misleading `tp8k6` row notes, a 0.43 ms c8 remainder worth flagging, the QSA "−220 ms" vs "≈121 ms/12L" wording, and one false "mtime 08:18" pre-registration provenance claim in the in-flight fix — no re-run, no rebuild, no rollback.
