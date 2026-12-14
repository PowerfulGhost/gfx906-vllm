# 38 — Cheap validation protocol: the L0→L3 ladder and `bench/quick_probe.py`

Owner: `quick-probe` (2026-12-14). Applies to **everyone** doing an iterative change on
this box. The companion operational docs are
[`34_gpu_queue.md`](34_gpu_queue.md) (who may hold the 8 GPUs),
[`06_bench_protocol.md`](06_bench_protocol.md) (binding measurement rules),
[`29_e2e_matrix.md`](29_e2e_matrix.md) Appendix B (how the full matrix boots/attaches) and
[`99_FINAL_REPORT.md`](99_FINAL_REPORT.md) §15 (the current reference numbers).

**The rule: never run the full matrix to validate an iterative change. Boot once, run
`bench/quick_probe.py`, read one line. The full matrix is for milestones only.**

---

## 1. Cost model — the unit is *boots*, not measurements

| action | cost | comment |
|---|---:|---|
| engine boot, cold | ~250 s | 188 GB load; avoid |
| engine boot, GGUF in **page cache** | **~75 s** | **never drop caches** (one `drop_caches` costs ~3 min of future boots) |
| 512-token prompt × 128 out, concurrency 1 | ~3 s | one probe cell |
| 512-token prompt × 128 out, concurrency 8 | ~25 s | one probe cell (prefill admission + 128 steps) |
| 4096-token prefill (TTFT only) | ~2.5 s | one probe cell |
| **`quick_probe.py` measurement set after boot** | **~30–40 s** | warmup + the 3 cells above |
| `quick_probe.py --attach` (server already up) | **~40 s** | the iteration loop: this is what you run |
| full matrix S1–S4 + P1 + M2/M4/M8, 3 reps | **~50 min** | ~all of it is long-context prefills + boots, not information |

Consequences:
1. **One boot, many measurements.** After a boot, extra 512/128 cells are nearly free.
   Do not restart the server between probe repetitions.
2. **A second boot must buy something** (an env/flag delta that is read at import, a
   different tree). If the change is data/prompt/code you can reload without a restart,
   reuse the live server with `--attach`.
3. **The first real line of a new config is the expensive one; every later line on the
   same server is ~40 s.** Iterate with `--attach`, not with `quick_probe.py` boot mode.

---

## 2. The ladder — which rung for which change

| rung | what | tool | cost | gate to advance |
|---|---|---|---|---|
| **L0 correctness** | unit tests, imports, `py_compile`, CPU dispatch checks, parity/golden bits, `bench/l3_e2e.py --self-test`, `bench/quick_probe.py --self-test` | pytest, bench self-tests | seconds, no GPU | must pass; else stop |
| **L1 kernel** | isolated kernel microbench on synthetic shapes | `bench/l1_kernel.py`, `scratch/*` probes | seconds–minutes, 1 GPU/job; 4 jobs on distinct GPUs in parallel | ≥ +3 % on the targeted shape class (CV < 3 %) |
| **L2 module** | one full decoder layer / MoE block / attention block, real weights, realistic M | `bench/l2_module.py` | 1–5 min, needs the layer's shard set | ≥ +2 % layer time (CV < 2 %) |
| **L3-cheap (this note)** | end-to-end canonical probe: 3 numbers + provenance on one boot | **`bench/quick_probe.py`** | boot + ~40 s; `--attach` ~40 s | any of the 3 numbers moves beyond noise; no provenance field changed unexpectedly |
| **L3-full** | S1–S4, P1, M2/M4/M8, 3 reps, report | `bench/run_matrix.sh` + `bench/l3_report.py` | ~50 min | **milestone / publication only**, after L3-cheap says "go" |

A change that is only **L3-visible** (scheduler admission, graph capture, all-reduce,
serving-config knob) may go straight to L3-cheap — that is the point of the probe — but
it still does not get a full matrix until it is being published or it changes long-context
behaviour (see §7).

### What `quick_probe.py` is *not*
* not a correctness gate — it has no golden outputs; L0/parity owns that;
* not a long-context probe — it uses 512-token prompts; the decode step is depth-flat on
  this engine (notes/29 §A.4: 22.0 → 23.9 ms over a 256× depth change) so it is a valid
  decode proxy, but a change touching the QSA/indexer or >4k prefill needs an S3/S4 cell
  on the **same boot** via `l3_e2e.py --cell S3,S4` (see §7);
* not a publication number — single rep, one boot. It is a gate, the matrix is the proof.

---

## 3. The canonical probe set (frozen — do not edit casually)

`bench/quick_probe.py` runs one discarded warmup request, then exactly these three cells:

| cell | n_in | conc | n_out | produced number |
|---|---:|---:|---:|---|
| `dec_c1` | 512 | 1 | 128 | **decode step c1** (and **TTFT@512**) |
| `prefill_4k` | 4096 | 1 | 1 | **prefill tok/s @ 4096** (TTFT only) |
| `dec_c8` | 512 | 8 | 128 | **decode step c8** → **aggregate tok/s c8** |

Definitions (notes/29 §A.4, the same code path as `scratch/b8_analyze.py`):
* **pure decode step** = per request, the median ITL after the last ITL > 200 ms
  (the interleaved-prefill stall marker), then the median over all requests' tails;
* **aggregate tok/s c8** = `8 × 1000 / step_c8_ms` — the *pure decode* aggregate. It is
  **not** the cell wall-clock aggregate (`S1.agg_out_tok_s`), which is prefill/admission
  bound and normally ~4× smaller (notes/29 §A.4 item 2);
* **prefill tok/s @ 4096** = `4096 / TTFT_ms` of the single 4096/1 request;
* **TTFT@512** = median TTFT of the c1 cell (after warmup, prefix caching off, so it is a
  real prefill number, comparable to matrix S1).

Matrix cell mapping: `dec_c1`/`ttft_512` ↔ S1 (S1 uses 256 out; the probe's 128 is enough
for a stable step and halves the c8 cost); `prefill_4k` ↔ S2 prefill;
`dec_c8`/`agg_c8` is the pure-decode c8 number from notes/99 §15.2 (matrix M8 uses a 32 k
prompt, so compare *pure step* trends, not the raw wall aggregate).

---

## 4. Output — one line + `results/scoreboard.csv`

stdout is exactly **one** scoreboard line (all diagnostics go to stderr):

```
quick_probe ok=1 mode=attach utc=2026-12-14T22:14:22+08:00 sha=deadbeef… sha_src=meta \
  env_sha=… dirty=0 bin=deadbeefdead bin_stale=0 csrc_dirty_since_build=0 \
  step_c1_ms=4.10 step_c8_ms=12.12 agg_c8_tok_s=660.1 prefill_4096_tok_s=1997 \
  ttft_512_ms=257.6 kv_tokens=586829 capture=[1,2,3,4,5,6,7,8] allreduce=[] \
  tp=8 maxlen=262144 boot_s=- probe_s=4.9
```

> ⚠️ The line above is a **mock-engine self-test artifact** (fast fake timings, fake SHA),
> shown only to pin the format. It is **not** a scoreboard entry. The first real line is
> appended when the board is handed to `quick-probe` (see §9).

The same row is appended to `results/scoreboard.csv` (header written on first append,
`flock`-protected), in this column order:

| column | meaning |
|---|---|
| `utc`, `mode`, `ok` | when, `boot`/`attach`, success |
| `sha`, `sha_src` | serving git SHA + where it came from (`meta` = server_restart's authoritative record; `local-tree-*` = best-effort local HEAD when no server log was found) |
| `dirty` | `0` = serving tree clean at boot; `1` = `--allow-dirty` override was used (row is NOT a committed-SHA reference); `?` = cannot determine |
| `binary_c`, `binary_mtime`, `bin_stale`, `csrc_dirty_since_build`, `build_commit_iso`, `bin_stale_commit` | identity + freshness of the **compiled extension** (`vllm/_C.abi3.so` short SHA-256 + mtime). `bin_stale=1` iff a **rebuild-requiring** change landed after the build: a commit or uncommitted edit under `csrc/`, a C/C++/CUDA path (`.cu .cuh .cpp .cc .cxx .h .hpp`), or build files (`setup.py`, `CMakeLists.txt`, `cmake/`, `*.cmake`). **Python-only** `vllm/` commits and docs/tests/notes do **not** stale the binary. "Since build" is anchored on the commit the build itself recorded (`vllm/_version.py` `commit_id`, or the venv dist-info `+g<sha>`), so the build commit (committed minutes before the `.so` mtime) is not stale; without an anchor it falls back to the wall-clock `so_mtime − 600 s` window. `csrc_dirty_since_build` narrows the test to `csrc/`; `build_commit_iso` is the anchor commit time; `bin_stale_commit` names the triggering commit (or `worktree`). A git SHA alone does not identify a stale `.so` — rebuild before publishing a reference line, or keep every arm of an A/B on the same `binary_c` and say so |
| `env_sha`, `env_delta`, `flags_delta` | hash + full strings of the number-affecting env/argv deltas of the live server. **`env_sha` is how you catch an A/B env arm** (e.g. `VLLM_GFX906_Q8_MULTIVEC=1`): same tree+capture but different `env_sha` = not comparable. If a `--attach` server was left over from someone's arm, its row is labelled by `env_delta` |
| `step_c1_ms` | pure decode step, concurrency 1 |
| `step_c8_ms` | pure decode step, concurrency 8 |
| `agg_c8_tok_s` | `8 × 1000 / step_c8_ms` (pure decode aggregate) |
| `prefill_4096_tok_s` | 4096-token prefill rate |
| `ttft_512_ms`, `ttft_4096_ms` | TTFT of the c1 cell / of the 4096 prefill |
| `kv_tokens`, `capture`, `allreduce` | provenance: `GPU KV cache size`, cudagraph capture sizes, the `Using [] all-reduce backends … 'tp:0'` list |
| `tp`, `pp`, `max_model_len`, `max_num_seqs`, `max_num_batched_tokens`, `eager` | serving config (from the server's meta/argv) |
| `port`, `label`, `boot_s`, `probe_s`, `note`, `tool` | run bookkeeping; `--note` is free text for an A/B arm |

Full trace (per-request ITL arrays, raw samples, cmd, env/flags, boot seconds) is written to
`results/quick_probe/<utc>-<mode>-<sha>.json`. **No number is ever typed by hand** — the
line, the CSV row and the trace are all computed from the measured requests.

**Schema evolution:** columns are only ever added at the end of the CSV. If the on-disk
header is from an older tool version, the next `append_scoreboard` migrates the file once
(old rows preserved, new columns empty) under a sidecar `.lock`, then appends; the header
and every row always align. (2026-12-15 02:0x update: +`csrc_dirty_since_build`,
+`build_commit_iso`, +`bin_stale_commit`; the 5 existing rows are migrated on the next
append.)

### Reference values a no-op change must reproduce (`--check`)

| field | reference | source |
|---|---|---|
| `step_c1_ms` | **21.433 ms** ±10 % | **`kfusion-gdn` reference row** (scoreboard 2026-12-15T00:51, shipped env + both adopted flags) |
| `step_c8_ms` | **band 54.5–56.5 ms** → `agg_c8_tok_s` 141.6–146.8 | **55.580 ms / 143.94 t/s on the canonical `kfusion-gdn` env.** History, all now OUTSIDE the band by design: 56.7–56.9 ms with MULTIVEC only, 60.0 ms pre-MULTIVEC (arm2). Old configs are reproduced with `--no-gdn` / `--no-multivec` and compared **without** `--check`; `env_sha`/`env_delta` say which env produced every row |
| `prefill_4096_tok_s` | **1666.5** ±10 % | `kfusion-gdn` reference row |
| `ttft_512_ms` | **492.6 ms** ±10 % | `kfusion-gdn` reference row |
| `kv_tokens` | ~584–587 k (config-dependent; record, don't assert) | notes/99 §15 / observed 586,829 |
| `capture` | **`[1,2,3,4,5,6,7,8]`** (new default: E split grid, 8 graphs) · `[1,2,4,8]` (legacy rows) · `split:dec[…]/pre…` (split with explicit prefill) | The boot default is now the **split decode grid** `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]` **instead of** the legacy `-cc.cudagraph_capture_sizes=[1,2,4,8]` (legacy also forces the *prefill* grid to [1,2,4,8] — the trap; changes graph count for b3/b5/b6/b7, c1/c8-reachable graphs are identical so `--check` and the reference bands are unchanged). Under `FULL_DECODE_ONLY` the effective capture set **is** the decode grid, so the column shows the plain grid; with an explicit prefill grid/max it shows `split:dec[…]/pre…`. **Never set both spellings** — the tree raises `ValueError` and the tool records `INVALID:mixed-legacy+split` (strict-provenance failure). `default` = parseable argv with no explicit grid |
| `allreduce` | `[]` | must be empty (PyNccl off); anything else is the 10-tok/s foot-gun |

`--check` compares the five numbers to the table (points: `--tol`, default 10 %; c8: the
54.5–56.5 ms band) and exits 5 on mismatch. Use it for **calibration / no-op changes**; do
not use it to judge an intentional optimisation (improvements trip it too). The canonical
env now carries **both** adopted flags (`VLLM_GFX906_Q8_MULTIVEC=1` +
`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`, label `probe-gdn`); a row at ~60 ms or 56.7–56.9 ms is
a deliberately reduced baseline (`--no-multivec`, `--no-gdn`) and its `env_delta` says so —
`--check` failing there is correct, not a regression.

### Reading the scoreboard
* `step_c1_ms` **up** → single-stream decode regressed (kernels, all-reduce, graph replay).
* `step_c8_ms` **up** toward 128 ms → the batch-8 cliff is back (graph/kernel path above 4 rows).
* `prefill_4096_tok_s` **down** → prefill kernels/autotune/chunking regressed.
* `ttft_512_ms` **up** → short-prefill path or admission changed.
* `kv_tokens`/`capture`/`tp`/`maxlen` changed → **config moved**, the row is not comparable;
  `capture=eager` or `allreduce=[PYNCCL…]` → wrong boot, stop and fix before measuring.
* `sha` changed → different serving tree (expected after a commit; record it).

---

## 5. Canonical command lines

```bash
cd /home/powerfulghost/dsh_inference_optimize
export no_proxy=localhost,127.0.0.1,::1 NO_PROXY=localhost,127.0.0.1,::1

# 0) CPU-only readiness gate (seconds, no GPU): plumbing + measurement-path self-test
python3 bench/quick_probe.py --self-test          # must end: self-test PASS (101/101)
python3 bench/l3_e2e.py --self-test               # must end: self-test PASS (16/16)

# 1) ONE boot of the shipped TP8 config (notes/29 B.2 (b)) + probe, ~4–5 min
#    Preconditions: board handed over, no page-cache drop, serving tree CLEAN:
git -C ${VLLM_GGUF_TREE:-gfx906-vllm} status --porcelain   # must print nothing
bash infra/gpu_alloc.sh acquire 8 quick-probe 45           # lease per notes/06 §board
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py
# -> appends the first line to results/scoreboard.csv; leaves the server UP on :8100
#    (a dirty serving tree makes the boot refuse with exit 6 and one ERROR line:
#     a SHA does not identify uncommitted code; --allow-dirty overrides and marks
#     the row dirty=1, never for a reference line)
#    release the lease when you stop the server, or state its id in the handoff if
#    you leave the server up for the next engine owner

# 2) the iteration loop: attach to the SAME live server, ~40 s, no boot
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --attach --port 8100

# 2b) calibration of a no-op change / after a restart (must match §4 refs)
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --attach --port 8100 --check

# plan / provenance only, never measures (safe anytime, CPU-only)
python3 bench/quick_probe.py --dry-run                       # what a boot would run
python3 bench/quick_probe.py --attach --dry-run --port 8100  # config+provenance of a live server

# A/B arm: same boot config + an env/flag delta, own label/port
MATRIX_GPU_WINDOW=1 VLLM_GFX906_MOE_PAD_INTER=1 \
  python3 bench/quick_probe.py --label armB --port 8101 \
  --extra-env 'VLLM_GFX906_FOO=1' --extra-flags='-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]'

# eager control (notes/29 B.2 (a)) instead of the shipped cudagraph config
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --eager --label eager --port 8102

# serve an unmerged worktree (server_restart puts it on PYTHONPATH and records its SHA)
VLLM_GGUF_TREE=$PWD/scratch/wt-hcfix MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py

# when done with the board: stop the probe server, verify the cards are idle
bash bench/server_restart.sh stop --label probe --port 8100
docker ps; rocm-smi --showuse --showmemuse
```

Notes:
* boot mode passes the **shipped config** explicitly: `MATRIX_ENV` +
  `VLLM_GFX906_Q8_MULTIVEC=1` (adopted 2026-12-14 from reval2 arm3: c8 60.0 → 57.1 ms,
  M8 pure step 63.0 → 59.7 ms, c1 bit-identical, TTFT/wall unchanged) +
  `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` (adopted 2026-12-15 from kfusion: c1 21.97 → 21.43 ms,
  c8 56.9 → 55.58 ms, agg 140.7 → 143.94 t/s, prefill/TTFT unchanged) +
  `--tensor-parallel-size 8` + cudagraph block
  `-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`
  (split grid; replaces the legacy `-cc.cudagraph_capture_sizes=[1,2,4,8]` — never set both)
  + `--max-model-len 262144 --gmu 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096`.
  `--no-gdn` / `--no-multivec` boot the pre-GDN / pre-MULTIVEC baselines (one-boot
  escape hatches; the row's `env_delta`/`env_sha`/label marks them). `--eager` switches to
  the notes/29 control (a). The server is left running on purpose — it is the input to the
  next 40 s iteration. Default server label is `probe-gdn` (both flags), `probe-mv`
  (`--no-gdn`) or `probe` (both escapes); override with `--label` so rows stay
  distinguishable in the CSV.
* attach mode auto-detects the server log by port from `logs/ab/*.log.meta.txt`; pass
  `--server-log <path>` if the server was launched some other way (otherwise the SHA can
  only be a local-tree guess and provenance is degraded).
* `--json` prints the full trace as one JSON line (machine-readable, same CSV append).
* `--no-strict` relaxes the provenance gate for debugging only; **canonical rows need
  all provenance fields** (a missing `GPU KV cache size` / capture / `Using []` means the
  run is not comparable — notes/29 §B.2).

---

## 6. Noise vs signal

Single rep, one boot. Before calling a delta real:
1. repeat the attach probe 2–3 times on the same server (~40 s each); within-boot spread on
   these cells is small — a change smaller than ~2 % is not worth a decision;
2. compare like-for-like provenance (same `sha`, `capture`, `tp`, `kv_tokens`, env) — a
   provisioning difference invalidates the comparison regardless of the numbers;
3. a regression is a **change of any of the 3 numbers** beyond repeat spread, or any
   provenance field that moved unexpectedly (that is config drift, not a measurement);
4. only then gate the change: if it is good, run the full matrix **once** for publication
   (`MATRIX_GPU_WINDOW=1 bash bench/run_matrix.sh --base-url http://127.0.0.1:8100
   --server-log logs/ab/server-probe-8100.log --max-model-len 262144 --tag <arm>`).

---

## 7. Cases where the probe is not enough — but still one boot

* **long-context / QSA / indexer change**: on the same boot and server, run a targeted cell
  set instead of a full matrix (notes/29 §B.3 command shape, `--cell S3,S4` only), then the
  probe for the cheap deltas. Cost: a few minutes of prefills, still one boot.
* **scheduler admission / concurrent-prefill**: probe c8 uses short prompts (prefills are
  serialized but cheap); a change to admission policy needs the M2/M4/M8 cells
  (`--cell M2,M4,M8`) on the same boot.
* **correctness / numerics**: L0/parity (`bench/parity.py`, golden dirs,
  `scratch/hc_m3_check.py` for the HC GEMV) — the probe only says "it serves".

Full matrix checklist (unchanged): smoke gate → S1–S4 → M2/M4/M8/P1 → report, 3 reps,
`--tag`, and the same provenance gate as here.

---

## 8. Exit codes (fail loudly, never half-measure)

| code | meaning |
|---:|---|
| 0 | ok; line appended |
| 2 | attach/health failure (server not answering, no model) |
| 3 | boot failure (container/startup/readiness timeout; last log lines printed) |
| 4 | measurement failure (cell pending/partial, too few clean ITLs, missing provenance) |
| 5 | `--check` outside tolerance (regression vs notes/29+99 refs) |
| 6 | board refusal (no `MATRIX_GPU_WINDOW=1` / foreign GPU container running / serving tree dirty) |

Failures are printed as one `quick_probe ok=0 mode=… ERROR=…` line (details on stderr) and
are **not** appended to the scoreboard as OK rows.

---

## 9. Board discipline (unchanged, from notes/34)

1. Only measure when the coordinator has handed you the board (`MATRIX_GPU_WINDOW=1` is the
   mechanical gate for that message) and `docker ps` shows no foreign engine.
2. One engine at a time. `quick_probe.py` boot mode `docker ps`-checks and refuses; never
   work around that check.
3. Never drop page cache; the GGUF must stay hot (~75 s boot vs ~250 s).
4. **The serving tree must be clean and committed, and the compiled `.so` must be
   fresh relative to the source**, before a canonical boot (`bin_stale=0,
   csrc_dirty_since_build=0`; the tool records the `.so` hash/mtime and the build-commit
   anchor and warns, because a SHA alone cannot identify a stale binary; Python-only
   `vllm/` commits are fine, C++/CUDA/build-file changes stale it). If an A/B deliberately
   controls on an old `.so`, every arm's row must show the same `binary_c`.
   (`git -C ${VLLM_GGUF_TREE:-gfx906-vllm} status --porcelain` empty). `quick_probe.py`
   refuses a dirty boot (exit 6) because SHA-only provenance would mislabel the code;
   `--allow-dirty` exists for debugging and marks the row `dirty=1`.
5. After finishing: stop your server (`server_restart.sh stop`), release the GPU lease,
   verify GPUs at 0 %, then message the coordinator that the board is free
   (notes/34 §交接协议). If you leave the server up for the next owner, say so and keep
   the lease/engine ownership explicit in the handoff.

---

## 10. Status / first calibration (pending)

2026-12-14 ~22:20: tooling done and gated **without an engine**:
* `python3 bench/quick_probe.py --self-test` → **PASS (101/101)** — mock SSE engine exercises
  the c1/c8/prefill cells, ITL/step extraction, line + CSV + trace production, CSV header
  and append, SHA/KV/capture/`Using []` provenance propagation, dead-server non-zero exit,
  board refusal/dry-run, the c8 54.5–56.5 ms band detector, env-delta provenance, all cudagraph
  capture spellings (legacy grid, split decode/prefill knobs, `-cc={…}` JSON shorthand,
  legacy+split mix = INVALID, effective-grid display under FULL_DECODE_ONLY), the new
  default split grid `[1,2,3,4,5,6,7,8]`, the clean/dirty serving-tree preflight, and the
  stale-binary detector (python-only commit ≠ stale; csrc/build-file commit = stale;
  build-commit anchor from `vllm/_version.py`; uncommitted csrc edit = stale), scoreboard
  schema migration (old header → current header, values preserved, no misalignment), and
  proves the real `results/scoreboard.csv` is untouched;
* attach-mode provenance parser validated against the **live shipped-config log** of the
  reval2 matrix server (`logs/ab/server-reval2-8100.log`): SHA `a7bd9ce49…`,
  `kv_tokens=586829`, `capture=[1,2,4,8]`, `allreduce=[]`, `tp=8/pp=1`, eager=0.

**Calibrated 2026-12-15:** the first real rows were taken on the adopted MULTIVEC=1 env
(step_c1 21.97/22.02, step_c8 56.87/56.78, agg 140.7/140.9, prefill 1663/1671,
ttft 497/493; `--check` PASS, rep spread ≤1.3 %). After the GDN adoption the canonical
reference is scoreboard row 4, label **`kfusion-gdn`** (env = both flags):
step_c1 **21.433**, step_c8 **55.58** (agg **143.94**), prefill **1666.5**, ttft **492.6**,
KV 584,612, capture `[1,2,4,8]`, `Using []`, SHA `41b5b24f87`, `env_sha=83b30def`,
`bin=b4fe2226cb37 bin_stale=0`. Future iterations default to this env and `--check`
against these windows; reproduce the older MU/T/MULTIVEC-only baselines with `--no-gdn`
`--no-multivec` and no `--check`. Any deviation outside the windows, or provenance drift
(`sha`/`env_sha`/`capture`/`kv_tokens`/`binary_c`), is a regression/config report to the
coordinator before anyone trusts a scoreboard row.

**Post-G3 rows (2026-12-15 01:00+):** the tree carries Python-only default-OFF commits
(hc-opt `hyperconnection.py`, gdn-outproj `gguf.py`/`envs.py`, qsa `utils.py`/`envs.py`)
plus docs on top of the `a154805d8d` build (`_C.abi3.so` `b4fe2226cb37…`). Because the
build-commit anchor comes from `vllm/_version.py` (`commit_id = 'ga154805d8'`), those rows
read `bin_stale=0, csrc_dirty_since_build=0` — the old any-`vllm/`-commit rule would have
false-alarmed `bin_stale=1`. A row that *does* show `bin_stale=1` with
`csrc_dirty_since_build=1` really is built from older C++ than the tree; rebuild before
publishing it as a reference. If the board hands over an
**already-running** server, `--attach --port 8100` is the correct (seconds-long) action and
`env_delta` labels whose config the row measured.

## 8. 证据等级规则（retro-1 复盘后新增）

一次踩坑换来的规则，代价是 5 小时：

**当症状只在引擎进程里出现时，只有"引擎内的 A/B"才算证据。**
独立进程里的 microbenchmark 只能证伪"库本身慢"，不能证伪"引擎调用路径慢"。
PyNccl 那次：standalone 测出 43 µs，于是被判定"不是瓶颈"并搁置了 5 小时；
实际引擎内是固定 13.3 s/次，一行 `VLLM_DISABLE_PYNCCL=1` 就解决。

同理，FLA autotune 编译风暴的指纹是**主机 CPU% + triton cache 增长**，而不是 GPU 时间；
当时盯着 GPU 占用率找了一晚。教训：

| 症状指纹 | 该先查什么 |
|---|---|
| GPU 空闲 + 主机 CPU 高 + triton/编译产物增长 | 主机侧编译（autotune/Inductor/JIT） |
| GPU 空闲 + 主机停在 synchronize + 无编译 | 通信器/事件/流（只在引擎内 A/B） |
| GPU 忙但吞吐低 | 内核配置/带宽/占用率（L1 microbench 有效） |
| 单次固定多秒、与数据量无关 | 固定超时/固定开销，不是带宽 |

## 9. 提交纪律
* 禁止 `git add -A` 一把梭：一次 1.9 GB core dump 被卷入提交，触发 GitHub 100 MB 限制并被迫重写历史。
* `gfx906-vllm/.git/hooks/pre-commit` 已安装 5 MiB 大小检查（`infra/git-hook-sizelimit.sh`）。
* 主机已设置 `kernel.core_pattern=|/bin/false`，不再产生 core dump；工作区 core 文件已清理（省 33 GB）。

## 11. MANDATORY GATE: batch-8 decode-output numerics (added 2026-12-15 03:10; first measurement on EVERY boot)

The c1/c8 step wins in `results/scoreboard.csv` are **timing only**: a boot can be clean on
prompt PPL (1.2319), clean on batch-1 decode (1.1679) and show a plausible c8 step while its
**rows 5-8 decode output is garbage** (per-stream decode PPL 2.5-93, loops like "leLe/kkkk/vrvrvr",
first divergence 1-3). That is exactly what happened on the build#2 `.so` (`b4fe2226cb37`,
00:27-03:06): a csrc "grouped Q8_0 multivec" arm (`f81b1bc04b`) inside
`ggml_mul_mat_vec_q8_grouped_dispatch` is shared by the **sharded** Q8_0 dispatch and for
`type==8, vecs 5..8` ignored the sharded `dst_stride`/row offset -> every sharded dense Q8_0 GEMV
at vecs 5..8 was corrupted, **env-independently** (`iso-legacy`, `iso-fix`, `iso-nogdn`,
`qsa-maxm`, `hc-mmq` all show the same corrupt rows; `MULTIVEC` only reused the broken branch).
The tiny-row `row>=128` guard and the GDN grouped Python path were red herrings; the fix is
`d8c175c0f0` (revert csrc arm + guard) + rebuild.

**Rule (hard):** every boot's **first measurement** is the batch-8 decode-output gate; if RED,
stop, `docker rm -f`, and trust no timing from that boot. Prompt-PPL / teacher-forced NLL /
batch-1 PPL are *not* a decode gate; `quick_probe` timing cannot see text corruption.

**Command / criteria** (`scratch/numerics_gate.py --dir <logdir> --tag <tag>`; exits 0 GREEN,
2 RED; writes `numerics_gate-<tag>.json`):
* A prompt PPL 1.15-1.32 (healthy 1.2319)
* B batch-1 decode PPL 1.05-1.30 (1.1679)
* C **every batch-8 decode PPL 1.00-1.35** (healthy control 1.07-1.31; corrupt 2.5-93)
* D **every batch-8 first-divergence 3-64** (healthy 4-51; corrupt 1-3)
* E coherence: 8 streams over 4 prompts - no char run >10, no 6-gram x20, no same word x6,
  unique-word ratio >=0.35, len >=60
* F optional `bench/ppl.py`: b1 1.30-1.38; every b8 1.25-1.42; max(b8) <= b1 + 0.05
* G optional `tokens-<tag>-c8.json`: 8 streams x >=64 ids

Validated: arm-2/arm-3 dumps GREEN; `iso-legacy`, `iso-fix`, `iso-nogdn`, `qsa-maxm`, `hc-mmq`
RED. The final-matrix orchestrator (`scratch/tp8final_matrix.sh`) runs this immediately after
boot provenance and **tears down + exits 2 on RED**; the same gate is mandatory for the
clean-control boot (`iso-fix2`) and for any future fusion/lever boot (`notes/46` §8, `notes/99`
§19.3/§21.6). Consequence for build#2 rows: c5-c8 ladder and M8 outputs are void, and their step
times are routing-affected garbage-token timings -> void as timings; c1-c4/M2/M4 and all
prompt/prefill/TTFT numbers are unaffected.
