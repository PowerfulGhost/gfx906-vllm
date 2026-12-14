# 40 — Retro-1: how this project has been run (independent audit)

Owner: `retro-1` (delegated by `lead`), 2026-12-14 22:25. Scope: read-only review of
`notes/21`, `notes/99` §10-15, `notes/29/30/31/34`, `results/`, `logs/` mtimes and
`git` history. **Ground truth = file mtimes + git timestamps + log lines. Where the
narrative and the timestamps disagree, this note reports the timestamps.**

**One-line verdict:** excellent experimental *instrument* (frozen configs, pre-registered
A/Bs, layered L0-L3, superb notes) wrapped in a weak *control loop* (no boot budget, no
kill criteria, standalone measurements given veto power over in-engine symptoms, no
provenance gate on A/B arms, and a 7.6 h unassigned block while the GPUs served a
customer). The engine went 0 → parity in 17 h, then two 2.25x/3.5x wins, but ~37 % of the
29.5 h was spent on two engine-only bugs whose decisive evidence was a shell command away,
and one published negative result (MTP) is invalid due to config drift.

---

## 0. Scorecard

| dimension | number | evidence |
|---|---|---|
| wall clock audited | **29.5 h** (12-13 16:42 → 12-14 22:00) | first/last file mtimes, `logs/` |
| code commits | 26 (19 carry the `agent:` prefix; 11 under the lead's git identity — a mix of relayed agent work and lead landings/squashes) | `git log --since='2026-12-13 16:00'` |
| docs commits | 19 | same |
| distinct agent identities that committed | 10 (+ team of ~12-15 incl. non-committing agents) | commit authors |
| engine boots documented | **95** unique boot logs >50 KB with an engine-init line (plus ~8-10 A/B boots whose server logs were overwritten → **~105 total**) | deduped scan of `logs/**` |
| logged engine-alive time | **15.3 h = 52 % of wall clock** | first→last timestamp per boot log |
| measured rows | 5060 in `results/summary.csv`; 72 L3 run dirs; 1730 L1 rows; 3 A/B verdicts | `results/` |
| result | single-stream decode **0.99-1.19x llama.cpp**, prefill 0.76-1.21x, 4-stream **2.16x**, 8-stream **134 t/s** after the cliff fixes (was 58) | `notes/29` §A, `notes/31` §9.2, `logs/reval2/ladder-c8.log` |

### Velocity: milestone vs wall clock

| h from T0 | local | milestone | evidence |
|---:|---|---|---|
| 0.0 | 12-13 16:42 | project start (clone/build) | `logs/github_clone_push.log` |
| ~1.0 | 17:39 | first engine boot (TP4, dies on QSA sharding) | `logs/qwen38_q8_serve_tp4.out` |
| **2.3** | 19:01 | **first tokens on the target model** — TP2xPP2, **0.1 tok/s** (expert PCIe streaming) | `logs/qwen38_tp2pp2_boot.out` ("generation 0.1 tokens/s") |
| 7.8 | 00:28 | first token on a legal 8-GPU zero-offload shape (TP2xPP4, TTFT 297 s) | `logs/ppc_tp2pp4_warmup1.out`, `964408313d` 00:33 |
| **15.6** | 08:15 | **first servable config**: TP8, TTFT 1.59 s, 10.76 tok/s (PyNccl skip) | `logs/tp8trace-auto.out`, `2bcc79abd6` 08:11, `e4f3711f40` 08:15 |
| **17.0** | 09:39 | **single-stream parity** w/ llama.cpp (44.8 vs 46.2 tok/s) after cudagraph arm B (77.6→22.0 ms) | `logs/cg-b.out` 09:38, `7c50faa1dd` 09:39 |
| 18.3 | 10:59 | matrix published: 45.63 tok/s, 4-stream 100 tok/s | `6ae7e87f61` §15 |
| **20.7** | 13:22 | concurrency fix #1 (HC >4-row chunking): 62.4→72.7 t/s @8 | `7931337d1d`, `notes/31` §5 |
| **21.5** | 14:12 | concurrency fix #2 (MMVQ band 6→8): 72.7→**134-140 t/s @8** (step 128.4→57.1 ms) | `15199cfa9c`, `notes/31` §9.5 |
| 21.7 | 14:26 | GPUs handed to the customer llama.cpp service (all 8) | `notes/32` |
| 29.3 | 22:00 | optimization loop resumes (reval2) | `logs/ab/server-reval2-8100.log.meta.txt` 21:59 |

### Return per hour, by phase (the honest version)

| phase | hours | boots | net result | verdict |
|---|---:|---:|---|---|
| 16:42-19:00 stack + ports + harness | 2.3 | 17 | working container/build, 3 kernel ports (+3-55 %), L0-L3 harness, first (broken) tokens | **best absolute value of the project** |
| 19:00-00:00 PP deadlock + "GDN wedge" | 5.0 | 15 | PP deadlock root-caused (py-spy); QSA TP4 load fix; wedge only *characterised*, 0 tok/s | low; the wedge was misdiagnosed (see §3) |
| 00:00-02:50 B2 fix + FLA autotune pin | 2.8 | 11 | first token on the target shape; **−150-variant compile storm removed** (0.1 → 8.8 s/token) | high |
| 02:50-08:15 TP8 pad + 13 s stall hunt | 5.4 | ~33 | PyNccl found at the very end; **2 orders of magnitude** (8.8 s → 90 ms/token), but 5 h for an existing env var | **highest leverage, worst efficiency** |
| 08:15-09:45 cudagraph A/B | 1.6 | 5 | **3.53x decode**, parity with llama.cpp | **best ROI: 2 boots, 21 min** |
| 09:45-12:35 matrix + 3 A/B arms | 2.8 | ~12 | publication numbers, repack +3.5 % (real), moe_ladder +2 % (1-rep, weak), **MTP verdict invalid** | medium |
| 12:35-14:12 concurrency cliff | 1.6 | 9 | **2.25x aggregate** at 8 streams (58→134 t/s) | **second-best ROI: 9/9 boots decisive** |
| 14:12-22:00 customer service | 7.6 | **0** | deliverable service live, but **zero optimization boots and no CPU-only work assigned 15:31-21:57** | worst wall-clock block (26 % of run) |

---

## 1. The experimental loop: boots, burn, decisions

**Cost model measured (not assumed).** `init engine (profile, create kv cache, warmup)` =
median **189 s**, p90 672 s, max **1587 s** across 56 boots that reached it. Working
configuration boot-to-healthy ≈ 190-210 s (notes/29 says 250 s; notes/38 says 75 s warm —
both are the *same* quantity measured at different cache states; the 75 s figure is right
only for a fully hot page cache, and it should not be used to plan the queue). In the
PyNccl-stall era a single TP8 boot cost **23-30 min** (startup forward 1369-1587 s;
`notes/27` §0.1, `logs/tp8trace-prof.out`). The queue design (notes/34) still plans on
"5-6 min per boot" — true today, but it was 5x wrong during the phase where most boots
were spent, and no one revised the budget then.

**Boots and decisiveness.**

| phase | boots | reached init done | "decisive" (produced a landed change or a number that survived into notes/29/31/99) | notes |
|---|---:|---:|---:|---|
| evening 12-13 16:42-24:00 | 32 | 20/32 | ~12 | 17 boots before 19:00 were config-space probes (each still produced the config status table) |
| night 12-14 00:00-08:15 | 44 | **18/44 (41 %)** | ~15 | 26 boots never got past engine init (killed wedges, failed profilers, confounded arms) |
| 08:15-09:45 | 5 | 5/5 | 4 | cudagraph A/B: 2 boots, 3.53x |
| 09:45-12:35 | ~12 | 12/12 | ~9 | 3 A/B verdicts + matrix; one arm invalid (MTP) |
| 12:35-14:12 | 9 | 9/9 | **9** | every boot priced a lever |
| **total** | **~102** | | **~49 (~48 %)** | strict definition ("changed a shipped default or a published number"): ~35 boots / 35 % |

**Measurements that did not change a decision** (identified, with cost):
- ~5 boots on the PLE/`--engram-config cpu_offload:false` "mitigated" arm silently ran
  **14.94 GiB/rank expert offload** instead of the claimed zero-offload config
  (`notes/27` §0.2). The PLE/host-memory conclusions from those boots were confounded.
- 2 profiler arms (45 min + 26 min) produced **no trace at all** (RPC timeout; roctracer
  interposition wedged the queues — `notes/27` §3.3).
- 1 compile/cudagraph arm burned **73 min** (06:00→07:13) on an engine that was already
  known to be confounded by the PyNccl stall (`logs/tp8trace-cg.out`; the arm's own log
  shows the 1369 s warmup). No kill criterion was applied.
- M2/M4/M8 cells were measured 3 times (eager 00:59, arm-B 10:11, reval2 22:00) because
  each fix changed the batch>4 kernel family; the third is legitimate, but the first two
  should have been scheduled once the cliff was known.
- 1 intentionally invalidated cell (b8mmq c8) — correctly labelled in `notes/31` §10.

**What the ideal loop would have looked like** — it is exactly what `notes/38` now
specifies (one boot → 3 canonical numbers → attach-mode iterations at 40 s; full matrix
only for publication; provenance gate). The problem is not that the team didn't find this
loop — it's that the spec arrived at **hour 30 of a 29.5-hour run** (`notes/38` mtime
22:21). It should have existed at hour 2, when the first boot cost 5 min and the first
matrix cost 50. The team improvised the same idea correctly from ~08:15 (frozen config +
targeted cells), which is why the last third of the project is 3-10x more productive per
boot than the middle.

---

## 2. Methodology verdict

**Habits that produced the most value**
1. **Pre-registered A/B with a numeric verdict rule, frozen config, reps + discarded
   warmup, interleaved arm order** (`notes/29` §5.2: 4 blocks off/on/on/off, |Δ| >
   max(1.5 %, 2σ)). Cudagraph A/B: 2 boots / 21 min → **3.53x decode**. This is the single
   best hour in the project.
2. **Layered L0/L1/L2 before L3** (`bench/`, notes/06/11). CPU-only gates let the QSA
   TP4 sharding, the MoE padding and the coupled `BLOCK_K` bug be proven *without a GPU*;
   boots were reserved for end-to-end questions. The L1→L3 repack dilution (+55 % kernel →
   +3.5 % e2e) was caught by the A/B, not by guesswork.
3. **Notes as the unit of progress** — commands, provenance, negative results and
   "do not re-run" lists (`notes/27` §2, `notes/29` §5.3, `notes/31` §9.1). This is why the
   project could resume after the 7.6 h gap at 22:00 at full context and why a stranger can
   audit it at all.

**Habits that produced the most waste**
1. **Standalone measurements given veto power over an explicitly in-engine anomaly.**
   `notes/26` §5.2 lists the exact fix — `VLLM_DISABLE_PYNCCL=1` — and dismisses it as
   "**predicted no-op**" because a standalone microbenchmark showed RCCL-subgroup ≈ PYNCCL
   within 6 %. The 13 s stall was, by then, *known* to exist only inside the engine process.
   That one skipped 25-min boot cost **≈5 h** (03:11 first TP8 stall → 08:05 resolution;
   17 % of the project). A cheaper path existed the whole time: the knob was catalogued in
   `notes/15_knobs.md` (216 env knobs) and the in-engine A/B is one boot. Rule to adopt:
   *when the symptom is engine-only, no standalone number can veto an in-engine toggle.*
2. **Instrumentation that destroys attribution.** `wedge_trace.wt()` used
   `torch.cuda.synchronize(device)` — device-wide — so every segment's marker drained the
   *previous* PyNccl wait and all segments looked equally guilty. This is stated in
   `notes/99` §14 ("why it disguised itself so well") only *after* the fact; it consumed
   the 01:00-08:00 window. Event-pair timing per segment (or, cheaper, a host-CPU /
   triton-cache-growth check at the first engine-idle stall) would have isolated both
   engine-process bugs in minutes: the FLA compile storm's fingerprint was `top` (200-450 %
   host CPU) + `ls ~/.triton/cache | wc -l` growing, observable at 20:00, but it was only
   found at 01:45 by a dedicated kernel agent.
3. **No provenance gate on measurements.** Two configs were silently different from the
   label: (a) the "zero-offload mitigated" TP8 arm actually offloaded 14.94 GiB/rank
   (5 boots); (b) **the MTP A/B arm booted without the shipped cudagraph flags** — see
   §4. (b) is the expensive one: it put a false "MTP is a real LOSS, reject" into
   `notes/99` §12/§15 and `notes/21` 12:30, and it was only caught by this audit.

Pinning defaults vs env-gating: good where it was done (PyNccl, FLA pin, HC chunking,
MMVQ cap are code defaults with witness lines + escape hatches). Bad where it was not: the
shipped config still needs a **7-variable `MATRIX_ENV`** plus 4 flags plus a tree SHA to
be reproduced; one forgotten variable silently changes the measurement (it happened twice).
Fold measured-good envs into code defaults with a one-line witness, and keep only the
knobs used for A/B. The provenance gate (compare resolved `compilation_config`, env,
`Using []`, shape between A/B arms) should be mechanical, not by eye.

---

## 3. Organisation verdict

**(i) Shared worktree / git index / core dump.** The written protocol (`notes/05` §1.3:
no file >5 MB, feature branches only, `gfx906-opt` coordinator-only) was abandoned at
night when agents committed directly to the shared main tree. Consequences, both real:
- 01:45:49 two agents commit on the same tree (0 s apart); at 02:09 `afa41633f6` has to
  "restore the timed wedge-trace markers **dropped by an index merge**". Cost: ~2 marker
  boots + rework (~20-30 min).
- 05:07:57 commit `8bf0de8113` swept a core dump into git. I verified the object:
  dangling commit `8bf0de8113` contains blob `b43ca254…` = **`core.7`, 859,672,576 bytes
  (1.9 GiB logical)**. The repair is visible in the reflog: branch `fix-nocore`, amend at
  05:08:39, `gfx906-opt` reset, re-commit at 05:08:52 with **`core.*` added to
  `.gitignore`**, force-push. The 860 MB blob is *still in the pack* as a dangling object.
  Cost: ~30 min + a force-push on a public fork; risk: one more `git add -A` away.
  Verdict: avoidable; `.gitignore` is a band-aid. Fix: pre-commit hook (reject >5 MB /
  `core.*`), agents never commit on `gfx906-opt`, core dumps written outside the repo
  (`ulimit -c 0`/`core_pattern` in `drun.sh`). **33 GB of core dumps are still sitting in
  the workspace root** (`core.1` 22 GB, `core.gpu` 6.9 GB, 7 more); disk is at 81 %.

**(ii) Two agents, same HC bug.** `31e642ef` (09:29:36, other agent, dangling) and
`85873c9833` (09:33:23, `tp8-trace`, merged) are the same fix, including the same coupled
`BLOCK_K` fix — so the cross-check did **not** discover the coupling; both found it
independently. Net: **negative but small** (~30 agent-min + a dangling branch + an
inconsistency in `notes/29` §4, which names the unmerged `gfx906-hcfix` as the fix while
§A ships `85873c9833`). It was caused by "fix ready" being announced before claiming the
work. The new shared task board (with claim/revision) is the right fix; use it before
touching code.

**(iii) GPU serialisation.** Physically forced and correctly enforced: a 188 GB model on
8x32 GB admits one legal shape at a time; two loads OOM and pollute measurements. The cost
is not serialisation but **utilisation and handoff**: 52 % of wall clock had an engine
alive, but the board sat idle during analysis/notes, and the "message lead → lead messages
next" protocol makes the lead the single-threaded lock. During the 7.6 h customer-service
block the board was not available — but neither was any CPU-only work scheduled, and
`notes/34` already lists four CPU-only workstreams. A `flock`ed lease + self-start queue
would remove the lead from the loop and keep the board hot.

**(iv) Handoff quality.** Narrative handoff is strong (cross-references everywhere; the
06:00 notes update let the 08:00 cudagraph plan be written in 20 min; reval2 booted with
the exact env block from `notes/29` B.2). Machine-readable provenance was weak exactly
where it mattered: `metrics.json.git_commit` recorded the vendored `./vllm` tree and
`tp=2/pp=4` (client default) until the 09:45 fix; the offload confound; and the MTP arm's
missing flags. Agents read each other's notes (the fixes in `notes/29` §7 are literally
"provenance issues found"), but neither humans nor agents diffed the *effective* configs
before judging an A/B. Handoff score: 8/10 narrative, 4/10 machine-checkable.

**(v) The manager's own split.** Early phase: good — 6 parallel agents in the first 3 h
(ports, build, harness, profiles). Middle night: the lead became integrator/scribe
(squashes, CPU-gate fixes, 19 docs commits) while the critical path was with 1-2 agents;
that was the right call, but the lead did not apply a "cheapest decisive control" rule to
the PyNccl hunt when it was 3 h in — that is the single most expensive management miss
(≈5 h). Late: landing the two cliff fixes personally was correct and fast. The late
failure is **priority and continuity**: at 14:12 the engine had just gained 2.25x and the
final report was already stale, yet 14:26-22:00 was given to the customer service with no
optimization/CPU workstream and 15:31-21:57 has no commit, note, or boot (the session
simply stopped). A single-point-of-failure lead with no scheduled continuation round is
worth ~7 h on a 29.5 h run.

---

## 4. Claims that do not survive spot-checking (log vs narrative)

1. **MTP verdict is invalid — config drift, not MTP cost.** `notes/29` §5.2 says "both
   arms use the fused MTP GGUF, only the arm differs" and records **−26.4 % / −32.4 %
   decode → "real LOSS, reject"**. The logs say otherwise:
   `logs/ab/restart-base/off/on.log` flags delta =
   `--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]`;
   **`logs/ab/restart-mtp2.log` has no `-cc.*` flags at all**. The resolved config in
   `logs/ab/server-mtp2-8010.log` is `mode=VLLM_COMPILE`, `cudagraph_mode=
   FULL_AND_PIECEWISE`, capture sizes up to 48 — while the base arm is `mode=NONE`,
   `FULL_DECODE_ONLY`, `[1,2,4,8]`. The MTP arm ran **arm A**, whose base decode is
   18.2 tok/s, so "−26 %" compares MTP-arm-A (33.6 t/s) against base-arm-B (45.7 t/s).
   `notes/39` §0.2 (external research, `notes/39`, written at 22:06) independently reports this exact
   silent vLLM/ROCm cudagraph downgrade as costing up to 60 % decode. **Nothing is known
   about MTP's true effect on the shipped config; it must be re-run with the flags.** The
   repack and moe_ladder arms did have the flags (verified in their logs), so those
   verdicts stand (moe_ladder is 1-rep, treat as a screen).
2. **§15 is not "final".** `notes/99` mtime 10:59; the two concurrency fixes landed
   13:22/14:12 and are not in it. Its M8 row says 128.1 ms / 58.3 t/s aggregate; the
   measured shipped default is now **59.7 ms / 134 t/s** (multivec would be 57.1 / 140).
   The report's headline is 3 h stale and must get a §16 (or the cliff fixes must not be
   claimed in the same document without a supersession banner).
3. **"The collective is exonerated" / "VLLM_DISABLE_PYNCCL=1 predicted no-op"**
   (`notes/26` §5/§5.2) — retracted in `notes/26` §10 and `notes/27` §0.1, but the wrong
   conclusion is still the body of the note; a future reader who stops at §5 is misled.
   Mark superseded sections at the top, not in an addendum at the bottom.
4. **"53 s" / "5 KiB vs 10 MB same cost"**: `notes/26` §5.1 itself corrects this — all
   "512-token" numbers were the same 10 MB dummy-forward buffer. Credit for the
   self-correction; the lesson is that the correction should have invalidated the
   "size-independent" branch of the hypothesis tree earlier.
5. Core-dump-in-commit: **confirmed with the actual git object** (see §3.i), contrary to
   what a plain `git log` shows (history was rewritten; the blob survives as dangling).

---

## 5. Ranked actions for the remaining ~10.5 h (until 09:00)

Ranked by expected effect on the rate of progress. #1 is an experiment *and* the first
application of the tooling fix that would have caught it.

1. **Provenance-gate every A/B, then immediately re-run the MTP arm with the shipped
   flags.** Add a hard check: the two arms' resolved `compilation_config` (`mode`,
   `cudagraph_mode`, capture sizes), env block, `Using []`, shape and KV must be identical
   except the named delta; abort the arm otherwise (parse the server `.log` + `.meta.txt`
   already saved per boot). Then re-run MTP depth 2 vs base, both with
   `-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]`.
   *Why:* the recorded −26 % verdict was measured across two different serving configs;
   external same-model evidence says MTP is +17-40 %. *Expected gain:* 45.6 → 53-64 tok/s
   single-stream (and proportionally at 8), or a clean null that retires the lever;
   **~20 min, 1 boot, 2 cells.** Highest expected value of anything left.
2. **Board contract: `flock` lease + boot budget + kill rule, self-serve handoff.**
   One owner at a time (claim the lease file, no lead in the loop), **≤3 boots per
   hypothesis**, any boot that has produced no new information by T+15 min is killed and
   re-scoped, handoff ≤8 min, next owner self-starts from the queue and runs a quick_probe
   line before claiming a result. *Why:* 41 % of night boots never reached engine init; one
   confounded arm burned 73 min; the 79-min fail would have been killed at 15.
   *Expected gain:* 1-2 h recovered tonight, and it prevents a repeat of the two worst
   historical failures.
3. **Freeze the config and publish once: reval2 → `notes/99` §16 → only changed cells
   afterwards.** After reval2, write §16 with the real shipped numbers (step c8 59.7 ms /
   134 t/s, c1 22.0 ms, and whether MULTIVEC is in or out), mark §15 superseded, and
   record the numeric-consequence of the batch>4 kernel switch (batch-1 vs batch-8 greedy
   ids already diverge in reval2 — explain it before publishing, don't bury it). Then ban
   full matrices: every later change is gated by `bench/quick_probe.py` and measured with
   only the affected cells. *Why:* three full matrices in 12 h, two already partly
   invalidated; the report is 3 h stale at the moment it matters. *Expected gain:* 1.5-2 h
   of boot time not spent re-measuring, and a deliverable that quotes 134 t/s instead of
   58.
4. **Never let a GPU block zero the team: assign the CPU-only stream explicitly.** While
   anyone holds the board (and especially if the customer service takes it again), one
   agent must be working on `notes/38`-style tooling, `notes/39`-style external evidence,
   §16, and the kernel/prefill static analysis (e.g. the 10-min read of
   `load_tiles_q8_0` against the unmerged llama.cpp Q8 PR found in notes/39). *Why:* the
   14:26-22:00 block produced 0 vLLM boots and, after 15:31, 0 commits/notes; `notes/39` at
   22:06 found — from reading only — the MTP artifact, two config-only arms and a +23-36 %
   prefill patch. *Expected gain:* converts a dead block into 2-4 candidate experiments
   with no GPU contention.
5. **Run the two config-only arms from notes/39 (1-2 boots) before any code work.**
   `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE` (external +3-9 % decode;
   the arch is already in the breakable list) and `--long-prefill-token-threshold`
   (targets the serialized-prefill pathology quoted as a separate finding in §15.3:
   538/651 ms cell-mean TPOT at M4/M8). *Why:* cheapest remaining upside, both in-tree,
   zero code; if either wins it also changes the M-cell answer. *Expected gain:* +3-9 %
   decode and a materially better cold concurrency cell, at 2 boots.
6. **Hygiene, 10 minutes: delete the 33 GB of core dumps; disable core dumps in the
   container (`ulimit -c 0` / `core_pattern` to /tmp); add a pre-commit hook (>5 MB →
   reject); `git gc --prune=now` after confirming the dangling core blob is gone; keep
   agents off `gfx906-opt`.** *Why:* the 05:07 incident was a live 1.9 GiB core in a
   commit, the blob is still in the pack, disk is 81 %, and every boot writes into the same
   tree. *Expected gain:* removes the chance of a 30-min history repair / failed write
   during the remaining hours (low probability, high cost).

### The three I would do right now (manager message)
1. Re-run MTP with the shipped `-cc.*` flags and provenance-gate the A/B (recorded verdict
   is config drift; +17-40 % decode is on the table for ~20 min).
2. Install the boot contract (lease + ≤3 boots/hypothesis + 15-min kill rule + self-serve
   handoff) before the queue moves past reval2.
3. One frozen re-validation → §16 with 59.7 ms / 134 t/s, then only changed cells; nothing
   else gets a full matrix tonight.
