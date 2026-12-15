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
| batch-8 decode numerics gate (`notes/38 §11`) | **~60–90 s, once per boot** | MANDATORY first measurement; `quick_probe` runs it automatically on boot (`--gate auto`); an attach reuses the boot marker (0 s) or runs it (~+60 s) |
| **`quick_probe.py` measurement set after boot** | **~15–40 s** | warmup + the 3 cells (16 s observed warm on the final config) |
| `quick_probe.py --attach` (server already up, boot marker valid) | **~15–40 s** | the iteration loop: this is what you run |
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
  tp=8 maxlen=262144 gate=GREEN boot_s=- probe_s=4.9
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
| `gate` | batch-8 decode numerics gate verdict for this row: `GREEN` (ran in this invocation), `GREEN(boot)` (attach reused the server's boot marker), `SKIPPED` (`--gate off`, debug only — timing must not be published) |

Full trace (per-request ITL arrays, raw samples, cmd, env/flags, boot seconds) is written to
`results/quick_probe/<utc>-<mode>-<sha>.json`. **No number is ever typed by hand** — the
line, the CSV row and the trace are all computed from the measured requests.

**Schema evolution:** columns are only ever added at the end of the CSV. If the on-disk
header is from an older tool version, the next `append_scoreboard` migrates the file once
(old rows preserved, new columns empty) under a sidecar `.lock`, then appends; the header
and every row always align. (2026-12-15 02:0x update: +`csrc_dirty_since_build`,
+`build_commit_iso`, +`bin_stale_commit`; 2026-12-15 04:3x update: +`gate`. The on-disk
16-row/36-col file is rewritten to **37 columns on the next append** (then 17 rows): old
rows keep their values with `gate=""`, the new row carries its gate verdict.)

### Reference values a no-op change must reproduce (`--check`)

| field | reference | source |
|---|---|---|
| `step_c1_ms` | **17.95 ms** ±2.5 % (17.50–18.40) | **`tp8k8qhipf` FINAL reference row** (scoreboard 2026-12-15T06:01:08Z; 25-var env, `.so ba42c70efdfc` (epoch `b6`), sha `92875c16ce`, env_sha `b5a6ec11`; CSV c1=17.947, printed 17.95; c1 noise ±0.05 ms). **Re-pinned at the round-8 close** (lead: `94af09e502` + bench REF/self-test, 131/131); this table documents the target band. Control `tp8k8qhipfo` 17.922 / `tp8k8fast2` 17.924 / `tp8k8fast` 17.896 / `tp8k7hc` 17.892 pass — c1 is not the discriminating cell. |
| `step_c8_ms` | **band 43.8–45.6 ms** → `agg_c8_tok_s` **175.4–182.6** | **44.911 ms / 178.13 t/s on `tp8k8qhipf`** (HC_FAST + QSA-HIP; control `tp8k8qhipfo` 45.009 passes; `tp8k8fast` 45.484 passes; **`tp8k8dall` 45.719 fails by design** (withheld C/A/B); **`tp8k8df` 50.609 / `tp8k8w1f` 50.041 / `tp8k8w1fo` 49.693 / `tp8k7hc` 49.889 / `tp8k7f` 50.247 / `tp8k6f` 51.670 fail c8 by design**; `iso-revert` 56.64 out). |
| `prefill_4096_tok_s` | **2437** ±2.0 % (2388.3–2485.7) | **`tp8k8qhipf` FINAL reference row** (prefill 2436.795; boot noise ±0.5 %; QSA-HIP ON → +60.3 t/s over `tp8k8qhipfo` 2376.481). **Deliberate ±2.0 %** (retro-3 §13.5: margin ≥ 3× cell noise): **QSA-off rows fail the prefill floor by design** — `tp8k8qhipfo` 2376.481, `tp8k8fast2` 2372.242, `tp8k8fast` 2372.29, `tp8k8df` 2373.181, `tp8k8dall` 2375.756; `tp8k8w1f` 2375.754, `tp8k8w1fo` 2260.75, `tp8k7hc` 2260.342, `tp8k6f` 2260.634, `tp8gdn` 2160.07, `tp8k6fo` 2158.77, `tp8moe` 2137.9, `tp8hc` 2118.7, `tp8repack` 2090.7, `tp8final` 2004.7 also below. **QSA-on pass:** `tp8k8qhipf` 2436.795 (rc=0); only QSA-on row in the band. |
| `ttft_512_ms` | **430.5 ms** ±2.5 % (419.7–441.3) | **`tp8k8qhipf` FINAL reference row** (control 491.3; `tp8k8qhipfo` 429.71 passes; `tp8k8fast2` 431.777 / `tp8k8fast` 432.882 / `tp8k8df` 432.071 / `tp8k8dall` 430.826 / `tp8k8w1f` 433.371 pass; `tp8gdn` 438.26 / `tp8k6fo` 438.81 / `tp8final` 462.0 fail by design). Re-pinned at round-8 close. |
| `kv_tokens` | ~584–587 k (config-dependent; record, don't assert) | notes/99 §15 / observed 586,829 |
| `capture` | **`[1,2,3,4,5,6,7,8]`** (new default: E split grid, 8 graphs) · `[1,2,4,8]` (legacy rows) · `split:dec[…]/pre…` (split with explicit prefill) | The boot default is now the **split decode grid** `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]` **instead of** the legacy `-cc.cudagraph_capture_sizes=[1,2,4,8]` (legacy also forces the *prefill* grid to [1,2,4,8] — the trap; changes graph count for b3/b5/b6/b7, c1/c8-reachable graphs are identical so `--check` and the reference bands are unchanged). Under `FULL_DECODE_ONLY` the effective capture set **is** the decode grid, so the column shows the plain grid; with an explicit prefill grid/max it shows `split:dec[…]/pre…`. **Never set both spellings** — the tree raises `ValueError` and the tool records `INVALID:mixed-legacy+split` (strict-provenance failure). `default` = parseable argv with no explicit grid |
| `allreduce` | `[]` | must be empty (PyNccl off); anything else is the 10-tok/s foot-gun |

`--check` compares the five numbers to the table (points: `--tol`, default 10 %; c8: the
51.0–53.5 ms band) and exits 5 on mismatch. Use it for **calibration / no-op changes**; do
not use it to judge an intentional optimisation (improvements trip it too). The canonical
env is the **FINAL bundle** (base + `VLLM_GFX906_Q8_MULTIVEC=1` +
`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` + the five e2e levers `GDN_OUTPROJ_GEMV`,
`HC_PREFILL_LAYOUT`, `QSA_PREFILL_NARROW`, `FLA_CHUNK_H_TILE=16x4`, `SMALL_M_GEMV_MAX_M=8`;
label `probe-final`); a row at 21–23 ms c1 / 54–57 ms c8 is a deliberately reduced baseline
(`--no-levers` = two-flag `iso-revert` control; `--no-gdn`/`--no-multivec` older still) and
its `env_delta` says so — `--check` failing there is correct, not a regression.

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
python3 bench/quick_probe.py --self-test          # must end: self-test PASS (119/119)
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

# 2b) calibration of a no-op change / after a restart (must match §4 tp8gdn refs)
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --attach --port 8100 --check

# baseline arms: two-flag iso-revert control (keeps MULTIVEC+GDN, drops the 5 levers)
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --no-levers --label iso-revert \
  --note "agent=<you> two-flag control"      # no --check on baselines

# gate escape hatches (debug only): --gate on forces a fresh gate; --gate off skips
# (row records gate=SKIPPED; never publish a SKIPPED row's c8 timing)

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
* boot mode passes the **FINAL shipped config** (notes/29 §Q, label `tp8final`) explicitly:
  `MATRIX_ENV` +
  `VLLM_GFX906_Q8_MULTIVEC=1` (adopted 2026-12-14 from reval2 arm3: c8 60.0 → 57.1 ms) +
  `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` (adopted 2026-12-15 from kfusion: c1 21.97 → 21.43 ms,
  c8 56.9 → 55.58 ms) +
  the five FINAL e2e levers `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1;VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1;VLLM_GFX906_QSA_PREFILL_NARROW=1;VLLM_GFX906_FLA_CHUNK_H_TILE=16x4;VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`
  (adopted 2026-12-15 03:1x from the final matrix: c1 21.43 → 17.87 ms, c8 55.58 → 52.20 ms,
  agg 153.27 t/s, prefill_4096 1666 → 2004.7 t/s, TTFT 492.6 → 462.0 ms) +
  `--tensor-parallel-size 8` + cudagraph block
  `-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`
  (split grid; replaces the legacy `-cc.cudagraph_capture_sizes=[1,2,4,8]` — never set both)
  + `--max-model-len 262144 --gmu 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096`.
  `--no-levers` drops the five FINAL levers (keeps MULTIVEC+GDN) = the two-flag
  `iso-revert` control (21.48 / 56.64 ms); `--no-gdn` / `--no-multivec` drop those flags
  from the remaining stack. All are one-boot escape hatches; the row's
  `env_delta`/`env_sha`/label marks them. `--eager` switches to the notes/29 control (a).
  The server is left running on purpose — it is the input to the next 40 s iteration.
  Default server label is `probe-final` (FINAL bundle), `probe-gdn` (`--no-levers`),
  `probe-mv` (`--no-gdn`) or `probe` (all escapes); override with `--label` so rows stay
  distinguishable in the CSV.
* **batch-8 numerics gate is automatic** (`--gate auto`, notes/38 §11): boot runs it as
  the FIRST measurement before any timing (RED → stop/teardown, exit 7, no row); attach
  reuses the GREEN boot marker `<server log>.gate.json` when `binary_c`/`env_sha`/`sha`
  match, else runs the gate (~+60 s) before timing. `gate=` on the row says which.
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
| 7 | batch-8 decode numerics gate RED (notes/38 §11): boot is torn down / attach leaves the server alone; **no timing from this boot is trusted, no row appended** |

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
* `python3 bench/quick_probe.py --self-test` → **PASS (119/119)** — mock SSE engine exercises
  the c1/c8/prefill cells, ITL/step extraction, line + CSV + trace production, CSV header
  and append, SHA/KV/capture/`Using []` provenance propagation, dead-server non-zero exit,
  board refusal/dry-run, the c8 54.5–56.5 ms band detector, env-delta provenance, all cudagraph
  capture spellings (legacy grid, split decode/prefill knobs, `-cc={…}` JSON shorthand,
  legacy+split mix = INVALID, effective-grid display under FULL_DECODE_ONLY), the new
  default split grid `[1,2,3,4,5,6,7,8]`, the clean/dirty serving-tree preflight, and the
  stale-binary detector (python-only commit ≠ stale; csrc/build-file commit = stale;
  build-commit anchor from `vllm/_version.py`; uncommitted csrc edit = stale), scoreboard
  schema migration (old header → current header, values preserved, no misalignment), the
  batch-8 gate helpers (marker reuse only on matching binary/env/sha; RED marker never
  reused; GREEN marker written next to the server log; verdict script RED on an ungated
  dir), the tp8final reference windows, the FINAL env/levers and label rules, and proves
  the real `results/scoreboard.csv` is untouched;
* attach-mode provenance parser validated against the **live shipped-config log** of the
  reval2 matrix server (`logs/ab/server-reval2-8100.log`): SHA `a7bd9ce49…`,
  `kv_tokens=586829`, `capture=[1,2,4,8]`, `allreduce=[]`, `tp=8/pp=1`, eager=0.

**Calibrated 2026-12-15 (history):** the first rows were taken on the MULTIVEC=1 env
(21.97 / 56.87 ms), then the GDN adoption moved the reference to `kfusion-gdn` (21.433 /
55.58 ms, build `b4fe2226cb37`). **Round-2 reference row = `tp8final`** (scoreboard
2026-12-15T04:12, FINAL bundle env + split grid, build `ff25938d2c7d`, `bin_stale=0`,
`build_commit=d8c175c0f`, sha `551bce3909b0`, `env_sha=a9cee315`, KV **589,491**,
capture `[1,2,3,4,5,6,7,8]`, `Using []`; the **round-5 canonical row was `tp8gdn`** — §12 round-5
supplement / `notes/29` §Q — and the **round-6 canonical is `tp8k6f`**; the `--check` pin is
`tp8k6f`'s numbers since the round-6 close-out (09:10; table below = round-5 snapshot, §12 round-6
block = current):

| field | `tp8final` | `iso-revert` control (same build, two-flag, `--no-levers`) |
|---|---|---|
| step_c1 | **17.867 ms** | 21.484 ms |
| step_c8 | **52.195 ms** (agg **153.27 t/s**) | 56.642 ms (141.24 t/s) |
| prefill_4096 | **2004.677 t/s** | 1668.265 t/s |
| TTFT@512 | **462.017 ms** | 491.314 ms |

`--check` pins the **`tp8k8qhipf`** FINAL windows (round-8 close; pin committed `94af09e502` + `bench/quick_probe.py` REF/self-test, self-test 131/131): c1 **17.95 ±2.5 % (17.50–18.40)**; c8 **band 43.8–45.6 ms** (agg **175.4–182.6**); prefill_4096 **2437 ±2.0 % (2388.3–2485.7)** — deliberate ±2.0 % so QSA-off rows (2372–2376.5) fail the floor; TTFT@512 **430.5 ±2.5 % (419.7–441.3)**. Point tolerance ±2.5 % = 5–8× per-cell boot noise. Pin history: `tp8final` ±10 % → `tp8gdn` 07:45 → `tp8k6f` 09:10 → `tp8k7hc` 11:0x → `tp8k8fast2` (intermediate, superseded) → **`tp8k8qhipf`** round-8 close. Use it for **no-op / rebuild-drift checks**; validation: `tp8k8qhipf` **rc=0**; `tp8k8qhipfo`/`tp8k8fast2`/`tp8k8fast` **rc=5 (prefill)** by design; `tp8k8df`/`tp8k8dall`/`tp8k8w1f`/`tp8k7hc` **rc=5 (c8)** by design.
50.8–53.0 ms**, agg 150.9–157.5, prefill 2160.066 ±2.5 %, TTFT 438.257 ±2.5 %). The `tp8final`
values in the table above are the round-2 reference and fail prefill/TTFT by design now. Reproduce older configs with
`--no-levers` (two-flag control), `--no-gdn`, `--no-multivec` and compare **without**
`--check`. **Important:** `kfusion-gdn` c8 55.58 was measured on build#2 (`.so`
`b4fe2226cb37`, 00:27–03:06) whose c5–c8 decode output was corrupted; notes/29 §Q declares
its c8 void and its c1–c4/M2/M4/prefill/TTFT valid. Every boot must pass the §11
batch-8 numerics gate before any timing is trusted; quick_probe enforces that
automatically. Any deviation outside the windows, or provenance drift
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
* D **fail if any batch-8 first-divergence < 3** (corruption signature 1-3); > 64 is a recorded **warning** only (late tie-flip; healthy boots have shown 66 on round-5 `tp8gdn` and 69 on MTP vs the old 64 cap; healthy 4-61) — retuned 2026-12-15 07:3x (`scratch/numerics_gate.py`; notes/33 s17.2)
* **`--check` pin = `tp8k8qhipf` FINAL since the round-8 close (lead: `94af09e502` + bench REF/self-test; 131/131):** c1 **17.95 ±2.5 % (17.50–18.40)**; c8 **band 43.8–45.6 ms** (agg **175.4–182.6**); prefill_4096 **2437 ±2.0 % (2388.3–2485.7)** — deliberate ±2.0 % so QSA-off rows (2372–2376.5) fail the floor; TTFT@512 **430.5 ±2.5 % (419.7–441.3)**. Validation: `tp8k8qhipf` **rc=0**; `tp8k8qhipfo`/`tp8k8fast2`/`tp8k8fast` **rc=5 (prefill)** by design; `tp8k8df`/`tp8k8w1f`/`tp8k8dall`/`tp8k7hc` **rc=5 (c8)** by design; self-test 131/131. Archived `docs/gfx906-notes/tools/` + README refreshed in `94af09e502`; verify the archived copy reads `tp8k8qhipf` bands.
* **E-coherence is probabilistic (round-8; rule §13.12):** E red with A/B/C/D/F/G green → same-boot gate retry once; retry GREEN → pass with note; two consecutive red → reject/diagnose; keep both gate dirs. Observed: **2 of the 6 clean b5/b6 boots** (`tp8k8df` 12:43:40 stream 5 space×12; `tp8k8fast` 13:20:38 stream 1 space×12; retry GREEN), **0 of 6 b4/b3 boots**; `tp8k8fast2`/`tp8k8dall` clean; **b6 pair `tp8k8qhipfo`/`tp8k8qhipf` GREEN first attempt, E coherent** — their auto-generated row notes wrongly said "E red → re-run once" (QM rewrites; do NOT count qhipfo/qhipf as E-red). Round-9: recalibrate E + N=20 stress (`notes/31`).
* **E-coherence is probabilistic (round-8; rule §13.12):** E red with A/B/C/D/F/G green → same-boot gate retry once; retry GREEN → pass with note (`E red (stream N: …), same-boot retry GREEN`); two consecutive red → reject/diagnose; keep both gate dirs. Observed: 2 b5 boots (`tp8k8df` 12:43:40 stream 5 space×12; `tp8k8fast` 13:20:38 stream 1 space×12) → 0 E-red on b4/b3, `tp8k8fast2` GREEN first attempt; a single 12-space run alone is the red signature, not a treatment effect. Round-9: recalibrate E + N=20 stress (`notes/31`).
* **Batch-8 PPL is NOT a fixed fingerprint (round-7 correction):** the gate's batch-8 set is stochastic at near-tie tokens — the same 21-var env, greedy, same prompts differ between `tp8k6f` and `tp8k7fo` (and across repeats). **Deterministic checks = `prompt_ppl 1.2318803027669676` + batch1 `[1.119467, 1.119467]`** (printed 1.1195). The batch-8 set is a health check (C: each 1.00–1.35, D: no <3, E coherence), **not** an identity check; **withdraw the round-6 attribution of the batch-8 set shift to QSA fulltail** — see §12/§13.11.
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

**`quick_probe.py` integration (2026-12-15 04:3x, tool default `--gate auto`):** the gate
is no longer a manual step for probe boots.
* **boot mode** runs the full §11 sequence right after provenance and before the warmup —
  `b8_token_dump.py` c1+c8 → `scratch/reval2_numerics.py --n-out 128 --reps 2` →
  `bench/ppl.py` b1 + 8×b8 → `scratch/numerics_gate.py` (criteria A–G; ~60–90 s) — in
  `logs/quick_probe/gate-<utc>-<label>/`. **RED → server stopped (`docker rm -f`), exit 7,
  no scoreboard row** (no timing is trusted).
* **attach mode**: if a GREEN boot marker `<server log>.gate.json` exists and its
  `binary_c`/`env_sha`/`sha` match the live server, the gate is skipped (0 s,
  `gate=GREEN(boot)`); otherwise it runs the gate before timing and writes the marker on
  GREEN (~+60 s, once per server). RED on attach leaves the server alone, exits 7, no row.
* The verdict is on the scoreboard line and CSV: `gate=GREEN`, `GREEN(boot)` or
  `SKIPPED` (`--gate off`, debug only — never publish a SKIPPED row's c8 timing);
  `--gate on` forces a fresh gate even when a marker exists. Trace `gate` holds the gate
  dir/JSON/output tail.
* Gate dirs: `logs/quick_probe/gate-<utc>-<label>/` (numerics, tokens, ppl logs,
  `numerics-gate.out`, `numerics_gate-quick.json`); marker: `logs/ab/server-<label>-<port>.log.gate.json`.

## 12. Round-3 addendum — the repack row (`tp8repack`) and the gate/`--check` bands (2026-12-15 05:1x)

`VLLM_GFX906_Q8_REPACK_MMQ=1` was adopted after one gate-first boot on the final config
(`tp8repack`, boot 05:05:30 → attach 05:09:45, teardown 05:12:23–27; `notes/29` §Q round-3
addendum). For the probe/gate defaults this means:

* **FINAL env in `notes/29` §Q now ends with `;VLLM_GFX906_Q8_REPACK_MMQ=1`** (`tp8repack` =
  `FINAL_ENV` + flag, `env_sha fc6b76ea`); `tp8final` (`env_sha a9cee315`) is the pre-repack row and
  `iso-revert` (`env_sha 9f208440`) the two-flag control. Anything that labels from `env_delta`
  shows the flag; `--no-levers` / `--no-gdn` / `--no-multivec` arms are unchanged.
* **The gate ran first and was GREEN** — same deterministic values as `tp8final`: prompt 1.231880,
  batch1 [1.1195, 1.1195] repeat-identical True, batch8 1.072–1.251 (median 1.1646), first-div
  range 4–61, 8/8 coherent; `tp8repack` is scoreboard row 17 (`gate=GREEN`, 37 columns after the
  first append; 17 rows / 37 cols now).
* **The `--check` bands pinned to `tp8final` still pass on the repack row** (all within ±10 % /
  the c8 band): c1 17.956 (ref 17.867), c8 52.382 (band 51.0–53.5), agg 152.724 (149.5–156.9),
  prefill_4096 2090.69 (2004.677 ±10 % → ≤2205), TTFT@512 447.912 (462.017 ±10 %). c1/c8 are
  unchanged within noise; the prefill/TTFT cells are the intended improvement (no band widening
  needed; `--check` remains a regression gate against the `tp8final` reference).
* **KV is the cost and is not silent:** `tp8repack` reports KV **539,812** (2.06× at 262,144) and
  `Model loading 20.95 GiB/rank` vs `tp8final` 589,491 (2.25×) / 20.31 GiB/rank — the two-plane
  copy is resident in VRAM alongside the canonical layout. A row with `kv_tokens` ≈ 540k and
  `env_delta` containing `VLLM_GFX906_Q8_REPACK_MMQ=1` is the repack config, not a KV regression
  bug; a row without the flag should still read ≈589k.

### Round-4 update (2026-12-15 06:4x): canonical label is now `tp8moe`; `.so 66b8fb13`

* **FINAL env in `notes/29` §Q is now 17 vars** = the 15 above + `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1` + `VLLM_GFX906_MOE_TWO_PHASE=1`. `tp8moe` = 17-var env + `.so 66b8fb133cef…` (env_sha `bf1e8d4a`); `tp8hc` = 16-var env (no two-phase flag) + `.so ff25938d…` (env_sha `a9c70667`); `tp8repack` = 15-var env + `.so ff25938d…` (`fc6b76ea`); `tp8final` (`a9cee315`) is the pre-repack reference; `iso-revert` (`9f208440`) the two-flag control.
* **Gate GREEN on both round-4 rows (first measurement):** `tp8hc` at 06:08:55 and `tp8moe` at 06:22:46 — same deterministic values (prompt 1.231880; batch1 [1.1195, 1.1195] repeat-identical; batch8 1.072–1.251; first-div 4–61; 8/8 coherent). Scoreboard now **19 rows / 37 cols**; `tp8hc` row 18, `tp8moe` row 19, both `gate=GREEN`. Bitwise-identical MoE/HC fast paths → GREEN expected.
* **`--check` bands pinned to `tp8final` still pass on the round-4 rows:** `tp8moe`: c1 17.915 (17.867 ±10 %), c8 51.633 (band 51.0–53.5), agg 154.94 (149.5–156.9), prefill_4096 2137.908 (2004.677 ±10 % → ≤2205.1), TTFT@512 438.727 (462.017 ±10 % → 415.8–508.2). `tp8hc`: c1 17.890, c8 52.476, agg 152.451, prefill 2118.711, TTFT@512 445.603 — all inside the same bands. No band changes needed (`--check` remains a regression gate against `tp8final`; the prefill/TTFT improvements are intended).
* **KV stays the recorded cost, not silent:** `tp8hc` and `tp8moe` report KV **536,707** (2.05× at 262,144) and `Model loading 20.95 GiB/rank`; `tp8repack` 539,812 (2.06×); `tp8final` 589,491 (2.25×) / 20.31 GiB/rank. A row with `kv_tokens` ≈ 537–540k and `env_delta` containing `VLLM_GFX906_Q8_REPACK_MMQ=1` is the repack-family config, not a KV regression bug.
* **`.so` changed for round 4:** `66b8fb133cef…` rebuilt from `a1b7c9e9da` on `8ff8970557` (csrc diff vs `d8c175c0f0` = `moe.cuh` only; `_rocm_C ff928eb5…` rehash); `git diff a1b7c9e9da..HEAD -- csrc vllm tests` empty. `tp8hc` was measured on the older `ff25938d` — the `tp8moe` vs `tp8hc` delta mixes the flag with rebuild codegen drift (c8 51.63 vs 52.48 is rebuild noise; see `notes/29` §Q round-4 addendum, `notes/33` §16).

### Round-5 update (2026-12-15 07:3x): canonical label is now `tp8gdn`; `.so 66b8fb13` unchanged

* **FINAL env is now 19 vars** = the 17 above + `VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32` + `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4` (both Python-only FLA overrides, default OFF; `wy_fast.py` + `gfx906_pin.py`, engine `07f9ce3d1c`; **no rebuild** — `_C` stays `66b8fb13`, no rebuild drift). `tp8gdn` row 20: c1 17.957 / c8 51.532 / agg 155.243 / prefill_4096 2160.066 / TTFT@512 438.257 / TTFT@4096 1896.239 / KV 539,812 / env_sha `17f12669` / gate=GREEN.
* **Gate GREEN on `tp8gdn`:** dedicated gate run 07:21:07 GREEN (first-div 4–61, 8/8 coherent, batch8 1.072–1.251, prompt 1.231880). The attach's auto-gate attempt-1 flagged **D-only** (one sample 66 vs the 64 cap; min 4; no 1–3; A/B/C/E/G green) → rc=7; retry re-ran the gate GREEN at 07:21:53; row appended `gate=GREEN`; lead waived the D-only flake. **Tooling fix:** `scratch/numerics_gate.py` D criterion is now "fail if any first-div < 3; >64 = recorded warning (late tie-flip)" — the stale `3-64` band above is replaced; corrupt `iso-fix`/`iso-nogdn` still RED (D-low + C/E).
* **`--check` bands (then pinned to `tp8final`; re-pinned to `tp8gdn` at 07:45, see supplement) pass on `tp8gdn`:** c1 17.957 (17.867 ±10 %), c8 51.532 (band 51.0–53.5), agg 155.243 (149.5–156.9), prefill_4096 2160.066 (2004.677 ±10 % → ≤2205.1), TTFT@512 438.257 (462.017 ±10 % → 415.8–508.2).
* **KV:** `tp8gdn` 539,812 (2.06×) — same repack-family band as `tp8repack` 539,812 / `tp8hc`/`tp8moe` 536,707 (±0.6 % boot spread), not a regression.
* **Row count:** scoreboard 20 rows / 37 cols (`tp8gdn` row 20). Parity: attach 2160.07 / 2190 = 0.986×; S2 1895.6 ms = 1.003× the 1902 yardstick (0.987× on the 4096/2190 = 1870.3 ms basis); see `notes/33` §17.1–17.2.

**Round-5 supplement (reval2, §12/§13 ownership; 2026-12-15 07:3x).** moerepack's block above covers the row/env/gate/KV/parity; the following are added here because lead's §12/§13 brief assigns them:
* **`--check` pin: re-pinned to `tp8gdn` at 07:45** (was `tp8final` as of 07:3x; `bench/quick_probe.py` REF + self-test updated; c1 17.957 ±2.5 %, c8 band 50.8–53.0, agg 150.9–157.5, prefill 2160.066 ±2.5 %, TTFT 438.257 ±2.5 %; self-test 120/120; verified on real rows: `tp8gdn`/`tp8moe`/`tp8hc` pass, `tp8repack`/`tp8final`/`iso-revert` fail by design → the pin is a tight no-op gate now, retro rule §13.3-3 satisfied). **Before the re-pin** `bench/quick_probe.py` (mtime 04:24) used `tp8final`-based windows: c1 ref 17.867 ±10 %, c8 band 51.0–53.5, agg 149.5–156.9, prefill ref 2004.677 ±10 %, TTFT ref 462.017 ±10 %; `tp8gdn` passed all (17.957 / 51.532 / 155.243 / 2160.066 / 438.257) and so did `tp8moe`/`tp8hc`/`tp8repack` — i.e. **the check still cannot detect prefill gains up to +10 % (+7.8 % already realized) and only catches a regression at −10 %**. **Open item for the tooling (quick-probe/QM/lead):** re-pin `--check` to the canonical `tp8gdn` row with the prefill window tightened to **±2–3 % (2160 ± 60)** per retro-2 §13.3-3, and move c1/c8/TTFT refs with the pin (e.g. c1 17.957 ±0.05 ms, c8 51.0–53.5, agg 149.5–156.9, TTFT 438.257 ±10 % or tighter). Recorded here so the pin move is not lost.
* **c8 51.532 vs 51.633 = noise**, not a lever effect (the GDN overrides touch prefill only; c1 17.957 vs 17.915 flat); TTFT@512 flat (438.26 vs 438.73). L1 paired A/B: `rec32` −8.27 ms/36L + `o64` −3.66 = **−12.06 ms/36L** combined, bitwise identical, additive; e2e transfer ≈ 100–160 % of the op delta (uncertain; do not claim >100 % as fact). Acceptance honesty (retro-3 §13.5): prefill margin +10.1 t/s = 0.6–0.9× attach noise → **S2/P1 are the acceptance arms**; see `notes/29` §Q round-5 addendum.
* **§13.4/§13.5** (retro-3 rules, verbatim) are appended below §13.3; `notes/40_retro_3` §5 is the source.

### Round-6 update (2026-12-15 09:1x): canonical label is now `tp8k6f`; `.so` epoch `b2` 45e121a9; `--check` re-pinned

* **FINAL env is now 21 vars** = the 19 above + `VLLM_GFX906_MOE_W2_LOOP=16` (T3 w2 expert-loop, csrc `moe.cuh`, commits `807ee3a83a` + M-gate `428a312ace`) + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1` (T2 QSA fulltail, Python-only, `f5582a8af1`). New binary epoch **`b2`**: `.so 45e121a97a8c4779…` (131,500,568 B, 08:47:51), `_rocm_C db821bb4…`, `_C_stable 8ac5b949…`, `_moe_C cc3d65da…`; tree `428a312ace`; env_sha `56563a5d`; boot HEAD `428a312ace`; KV 536,707 (2.05×). Control `tp8k6fo` (19-var, same `.so`) ≡ `tp8gdn` within ±0.1 % → **no rebuild drift**.
* **Gate GREEN on `tp8k6f` (09:03:50) and all 4 round-6 boots** (`k6off` 08:24:08 / `k6` 08:35:00 / `k6fo` 08:53:27 / `k6f` 09:03:50; dirs `logs/quick_probe/gate-20261215T0{02409,03501,05328,10350}Z-*`): prompt 1.2318803027669676 **identical** control↔treatment, batch1 [1.1195, 1.1195] identical, batch8 PPL sets healthy (k6f [1.077, 1.188, 1.052, 1.11, 1.059, 1.064, 1.054, 1.181]), first-div healthy (k6f [4×10, 22×4, 29, 29]), coherence 8/8. Scoreboard **25 rows / 37 cols**, `tp8k6f` row 25.
* **Same-binary e2e (control → treatment):** c1 17.971→17.942; c8 51.580→**51.670 (Δ+0.09 = noise, PASS)**; prefill_4096 2158.765→**2260.634 (+4.72 %)**; TTFT@512 438.809→433.310; TTFT@4096 1897.382→**1811.881**; **S2 1895.0→1813.25 ms (−81.75 ms, −4.31 %)**; **P1 66,035.5→63,230.2 ms (−2,805.3 ms, −4.25 %)** → **ACCEPTANCE PASS, both levers adopted**. Parity: **pp4096 2260.6/2190 = 1.032×** (58.4 ms faster than 1870.3 ms), S2 1.031×, P1 1.20×, pp512 1.38×.
* **c8-M=8 trap (why the control pair exists):** the un-gated w2 loop (`tp8k6` on b1) took c8 53.643 (+2.08 ms; `_gguf_moe_mmq_min_tokens()`=5 → M=8 takes the MMQ path, grid collapses ~100 programs, +34.4 µs/layer) while prefill was fine (warm 2267.8) — **fixed by `428a312ace` (M≥128 gate) → c8 restored 51.67**; lesson now §13.6. **JIT caveat:** first >512-row prefill pays ~757 ms Triton compile; gate prompts 512/384 don't warm it; `tp8k6` first attach 1544.7 t/s / 2651.66 ms is JIT-polluted, not a regression; harness now `warmup_4096` before attach (keep it; tag first-attach rows `jit`).
* **T2 L1 gate miss, adopted on the pre-registered S2 arm:** L1 −22.2 ms/12L vs ≥ −25 ms gate → miss; adopted because pre-registered `ΔS2 ≤ −55 ms` was met by **−81.75 ms = 30× cell noise**; recorded per retro-3 §13.5 as an L1 miss adopted on the S2 arm, not as an L1 pass.
* **`--check` re-pin (this is the round-6 pin move):** **`tp8k6f`** — c1 17.942 ±2.5 %, c8 band **50.8–53.0** ms (agg 150.9–157.5), prefill_4096 **2260.634 ±2.5 % (2204.1–2317.1)**, TTFT@512 **433.31 ±2.5 %**. Re-pinned in `bench/quick_probe.py` by lead at 09:10; the archived `docs/gfx906-notes/tools/quick_probe.py` + self-test are synced in the same docs close-out (follow-up if the archived copy still shows the `tp8gdn` pin). **Rows that now fail by design:** `tp8gdn` 2160.07, `tp8k6fo` 2158.77, `tp8moe` 2137.9, `tp8hc` 2118.7, `tp8repack` 2090.7, `tp8final` 2004.7 (prefill 2–7 % low); `tp8k6` warm passes prefill but fails c8 (53.64). The old `tp8gdn` window (2106–2214) would have failed `tp8k6f` (+4.66 %) — the pin move is required, not cosmetic.
* Ladder/churn not re-run on round-6 (decode unchanged within noise; c8 band checked). Detail: `notes/50` (round-6), `notes/49` §8.2, `notes/37` rev 5.25+; rows `logs/tp8k6f/*`, `logs/tp8k6fo/*`, `logs/tp8k6/*`, `logs/tp8k6off/*`, scoreboard rows `tp8k6off`/`tp8k6` (cold+warm)/`tp8k6fo`/`tp8k6f`.

### Round-7 update (2026-12-15 11:2x): canonical label is now `tp8k7hc`; `.so` epoch `b3` bf98202199a5; `--check` re-pinned (c8 band 49.2–50.9)

* **FINAL env is now 22 vars** = the 21 above + `VLLM_QWEN4EXP_HC_MIX_OUT=1` (HC only; w1 withheld, AR not measured). New binary epoch **`b3`**: `.so bf98202199a5c66e…` (131,716,624 B, 10:08:37), `_rocm_C aff1dccc…` (40,855,160 B, 10:06:27), `_C_stable 91d6dec6…`, `_moe_C dcf94f2b…`, `0.1.dev12670+g5e7343346.rocm714`; kernel commit `5e73433462` (HC out-param) on `4f16dd6f03`, docs-only `b34dc56dd8` at the canonical boot; env_sha `836f9f04`; boot HEAD `b34dc56dd8`; KV 537,151 (2.05×); b2 `45e121a9` backed up.
* **Same-binary pair on `b3` (control `tp8k7fo` 21-var → canonical `tp8k7hc` 22-var):** c1 17.908→**17.892** (−0.016, flat); c8 51.662→**49.889** (**−1.773 ms, −3.43 %**), agg 154.853→**160.356** (**+3.55 %**); prefill_4096 2257.435→2260.342 (+0.13 %, flat); TTFT@512 432.845→432.708; TTFT@4096 1814.449→1812.115; S2 1811.95→**1811.9** (flat); P1 63,149.25→**63,184.95** (+35.7 ms, +0.06 %, noise). Control ≡ `tp8k6f` ±0.5 % → **no rebuild drift on b3**; KV 536,707/537,151 within boot spread → HC_MIX_OUT zero-memory.
* **HC win (`5e73433462`, adopted):** out-param `qwen4exp_hc_down_vec_kernel` (`half* inj_out`); the 2×4-row chunks write in place → **no `torch.cat`** (96–97 mixes × 3 cats = 1.25 ms raw); bitwise, zero memory, prefill untouched. Rejected: q8 single 8-row (−2.86 ms L1, +0.69 GiB/rank → KV ~485k −9.7 %, non-bitwise); `notes/42` §13.
* **w1 withheld (`a96adcbbb3`, default-OFF, NOT in canonical env):** op-level A/B **−61.8 ms/48L** at M=4096 uniform (all 5 routings −18…−25 %, bitwise) but **e2e reversed**: `tp8k7f` → prefill +25.1 ms TTFT@4096, **S2 +29.05 ms**, P1 +836.6 ms; routing excluded; leading hypothesis = un-pipelined weight-tile loads losing two-phase register-prefetch latency hiding in forward context; needs w1-ON trace → **§13.9**; `notes/33` §20.
* **AR aborted (`tp8k7ar`, no row):** lazy-init (`e6369740d8`) fixed the load slowdown (witness 165.2 s normal, PLE line once) but **hung at capture** → AR not measured; **§13.10**; `notes/45` §11.8.
* **QSA HIP:** H1 negative, H2 conditional GO round-8 (scoping only, no engine change).
* **`--check` re-pin (round-7 move):** **`tp8k7hc`** — c1 17.892 ±2.5 %, c8 band **49.2–50.9** ms (agg 157.2–162.6), prefill_4096 **2260.342 ±2.5 % (2203.8–2317.0)**, TTFT@512 **432.708 ±2.5 %**. `bench/quick_probe.py` re-pinned 11:01. Validated: `tp8k7hc` rc=0; `tp8k7f` rc=0 (diagnostic inside windows by design); `tp8k7fo`/`tp8k6f` **fail the c8 band by design** (51.662/51.670); `tp8k6fo`/`tp8gdn`/… fail prefill. Archived `docs/gfx906-notes/tools/quick_probe.py` copy syncs in the same docs close-out.
* **Batch-8 PPL stochasticity:** same 21-var env greedy same prompt differs between `tp8k6f` and `tp8k7fo`; the round-6 "set shift = QSA fulltail" attribution is **withdrawn**; deterministic checks = prompt_ppl 1.2318803027669676 + batch1 [1.119467, 1.119467]; see §11/§13.11.
* Parity: pp4096 2260.3/2190 = **1.032×**, S2 **1.031×**, P1 **1.20×**, pp512 **1.38×**, **c8 agg 160.36/141.24 = 1.13×**. Scoreboard **28 rows / 37 cols**, last row `tp8k7hc`. Ladder/churn not re-run in round 7. Detail: `notes/51`, `notes/42` §13, `notes/33` §20, `notes/45` §11.8; rows/artifacts `logs/tp8k7hc/*`, `logs/tp8k7fo/*`, `logs/tp8k7f/*`, `logs/tp8k7ar/`.
### Round-8 FINAL (2026-12-15 14:2x): canonical label is `tp8k8qhipf`; `.so` epoch `b6` ba42c70efdfc; `--check` FINAL pin (c8 band 43.8–45.6; prefill 2437 ±2.0 %)

* **FINAL env = 25 vars** = 22-var `tp8k7hc` env + `VLLM_GFX906_MOE_W1_LOOP=192` (w1 128+64 two-phase split, gate `ncols_y >= 2048` ⇔ M≥2048) + `VLLM_QWEN4EXP_HC_MIX_FAST=1` (HC decode kernels) + `VLLM_GFX906_QSA_PREFILL_HIP=1` (QSA HIP prefill). Note `HC_MIX_OUT` is already in the 22-var env (24-var `tp8k8fast2` = 22 + W1 + HC_FAST; 25-var adds QSA_PREFILL_HIP).
* **Binary epochs:** **b5** `.so b87f2ebbde25…` (131,919,296 B, 12:35:18), `_rocm_C 08a1f5cf…`, `_C_stable c2db22e5…`, `_moe_C b3c5c9d7…`, `vllm-0.1.dev12702+gcc5d4abd2.rocm714`, anchor `cc5d4abd27`; **b6** `.so ba42c70efdfc…` (131,919,304 B, 13:45:44), `_rocm_C 32862d7634…` (41,578,432 B, 13:43:36), anchor `c2d3f60a7e` (= b5 + int64 QSA fix `130a16aefd`: `csrc/rocm/qsa_prefill_hip.cu` + `vllm/.../qsa.py`), `vllm-0.1.dev12714+gc2d3f60a7.rocm714`, builds `logs/k8_build_b5_r2.log` (12:35:21) / `logs/k8_build_b6.log`+`_driver.log` (13:45; duplicate build overlapped ~25 s → log garbled, `BUILD_EXIT=0` per driver/post-build; validated by b6 in-engine/geom probes + pair controls ≡ `tp8k8fast2` ±0.5 %). b4 `.so ca83e707ed76…` (131,757,272 B, 11:46); backups `scratch/_C.abi3.so.{66b8fb13,a721d9e7,45e121a9,bf982021,ca83e707,b87f2ebb,ba42c70e}.bak` + `_rocm_C` equivalents.
* **Tree / bin_stale truth:** `tp8k8fast2` boot tree `27442c24ce` = b5 anchor + b6 int64 `130a16aefd` + docs → `bin_stale=1`/`csrc_dirty=1` **tree-ahead artifact** (QSA flag off), `dirty=1` docs edit in flight committed 11 s after; `tp8k8df` clean (`0/0/0`); `tp8k8dall` dirty=1 docs only; `tp8k8fast`/`tp8k8w1f`/`tp8k8w1fo` `bin_stale=1`/`csrc_dirty=1` tree-ahead (flags off). **b6 pair:** `tp8k8qhipfo` boot tree `ec447350fe` (docs-only pre-amend; engine tree same as `7127bf453a`; diff = docs patch only), `tp8k8qhipf` boot tree `92875c16ce` (docs-only; `git diff 92875c16ce..HEAD -- csrc vllm tests` empty); both `bin_stale=0`/`csrc_dirty=0`/`dirty=0`, KV 537,151.
* **Canonical row `tp8k8qhipf`** (row 37/37, utc `2026-12-15T06:01:08Z`, gate GREEN 14:00:14 first attempt, env_sha `b5a6ec11`, bin `ba42c70efdfc`, tree `92875c16ce`, trace `results/quick_probe/20261215T060108529789-attach-92875c16ce39.json`, probe_s 12.57): **c1 17.947 (17.95) / c8 44.911 (44.91) / agg 178.130 / prefill_4096 2436.795 (2437) / TTFT@4096 1680.897 / TTFT@512 430.465 / S2 1683.15 (1679.81/1686.49) / P1 58,762.35 (58,717.8/58,806.92) / KV 537,151**; **HIP active ×8, fallback 0**, warm-up 4096 1707.1 ms, load 158.76 s.
* **QSA leg (control `tp8k8qhipfo` 24-var, row 36, utc 05:52:56Z, env_sha `5d544910`, gate GREEN 13:52:01 first attempt, c1 17.922 / c8 45.009 / agg 177.742 / prefill 2376.481 / TTFT@4096 1723.557 / t512 429.71 / S2 1727.25 / P1 60,510.1):** **ΔTTFT@4096 −42.66 ms; Δprefill +60.31 t/s (+2.54 %); ΔS2 −44.10 ms (−2.55 %); ΔP1 −1,747.75 ms (−2.89 %); Δc1 +0.025; Δc8 −0.098; Δt512 +0.75 (+0.18 %) → PASS.** b5→b6 flatness (qhipfo vs fast2): c1 0.00 %, c8 +0.65 % (spread 44.72–45.48–45.01 band), prefill +0.18 %, S2 −0.07 %, P1 +0.06 % → no b6 drift. QSA-HIP H2: 5.773–5.81 ms/layer vs Triton 10.082 = 1.73–1.75×, numerics 4.657e-5; `3771e5c6ab` + int64 `130a16aefd`; H1 negative (`notes/49` §10).
* **Other legs (adopted earlier in the round):** w1 b4 pair `tp8k8w1fo`→`tp8k8w1f`: prefill 2260.75→2375.754 (+5.09 %), S2 1811.8→1728.5 (−83.3 ms, −4.60 %), P1 63,207.8→60,489.5 (−2,718.3 ms, −4.30 %), c1 +0.03, c8 +0.35 noise; in-forward trace w1 loop 7.65 vs two-phase 6.85 ms/layer; fix `76172037d4`. HC_FAST b5 pair `tp8k8df`→`tp8k8fast`→`tp8k8fast2`: c8 50.609→44.717 (−5.892 ms, −11.64 %), agg +13.18 %, c1 +0.02, prefill −0.04 %, t512 −0.07 %, S2 −0.05 %, P1 +0.05 %; op A/B 117.74→58.58 µs/mix = −5.68 ms c8; rows 1–4 bitwise, rows=8 block_input 9.9e-5/injection 4.9e-4; KV identical; fix `ad93e09ac2`. `tp8k8fast` P1 rep0 66,858.7 outlier → fast2 clean. `tp8k8w1fo` first attach polluted (`logs/tp8k8w1fo_polluted/`; not a row).
* **Withheld / dead:** `tp8k8dall` (27-var C/A/B decode) c8 45.719 / agg 174.982 / −9.66 % c8, +10.7 % agg → **WITHHELD**; `tp8k8cmvf` (26-var) **HSA memory fault** — `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<Half,float,int>` grid [1536,6], T=6 not swept → EngineDeadError (§13.15); `tp8k8hc6` QSA 32-bit token-base crash (§13.13/§13.14) — dead boots, no rows. `tp8k8mtp` = MTP profile meta only (no scoreboard row; c1/c2 ~74.9/78.2; c8 negative; D-only upper-bound; canonical unchanged; `notes/41` §8, `notes/99`); `mtpwt` not run.
* **E-coherence (§13.12):** **2 of the 6 clean b5/b6 boots** E-red-once (`tp8k8df` 12:43:40 stream 5 space×12; `tp8k8fast` 13:20:38 stream 1 space×12; retry GREEN), **0 of 6 b4/b3**; `tp8k8fast2`/`tp8k8dall` clean; **b6 pair `tp8k8qhipfo`/`tp8k8qhipf` GREEN first attempt, E coherent** (single gate dir each: `gate-20261215T055202Z-tp8k8qhipfo`, `gate-20261215T060014Z-tp8k8qhipf`; auto-generated row notes wrongly said "E red → re-run once" — QM rewrites; do not count them as E-red). `tp8k8qhipf` gate D [4×4, 22,22,24,24,27×6, 66,66] with a recorded **late-tie-flip warning 66,66** (>64 warning only; §11/§13.5); prompt_ppl 1.2318803027669676 + batch1 [1.1195, 1.1195] bitwise on both. Round-9: recalibrate E + N=20 stress (`notes/31`).
* **`--check` FINAL pin (round-8 close; lead: `94af09e502` + bench REF/self-test, 131/131):** **`tp8k8qhipf`** — c1 **17.95 ±2.5 % (17.50–18.40)**; c8 **band 43.8–45.6 ms** (agg **175.4–182.6**); prefill_4096 **2437 ±2.0 % (2388.3–2485.7)** — deliberate ±2.0 % so QSA-off rows (2372–2376.5) fail the floor by design; TTFT@512 **430.5 ±2.5 % (419.7–441.3)**. Validation: `tp8k8qhipf` **rc=0**; `tp8k8qhipfo`/`tp8k8fast2`/`tp8k8fast` **rc=5 (prefill)** by design; `tp8k8df`/`tp8k8dall`/`tp8k8w1f`/`tp8k7hc` **rc=5 (c8)** by design; self-test 131/131. Archived `docs/gfx906-notes/tools/` + README refreshed in `94af09e502`; verify archived copy reads `tp8k8qhipf` bands. (Intermediate target `tp8k8fast2` 17.920 ±2.5 % / prefill 2372.242 ±2.5 % superseded.)
* **Parity FINAL (`tp8k8qhipf`):** prefill **2436.8/2190 = 1.113×**; S2 **2433.5/2190 = 1.111×**; P1 **2230.6/1728 = 1.291×**; c1 **21.645/17.947 = 1.206×** (55.71/46.2); c8 agg **178.13/141.5 = 1.259×**; pp512 **1189.4/857 = 1.388×**; TTFT@4096 **1902/1680.9 = 1.132×** older 1902 base / **1870.3/1680.9 = 1.113×** like-for-like; TTFT@512 ≈ 1.39–1.40×. **vs fixed-base control `iso-revert`:** c1 21.484→17.947 (1.20×), c8 56.642→44.911, agg 141.24→178.13 (1.26×), prefill 1668.3→2436.8 (1.46×), TTFT@4096 2455.2→1680.9. Scoreboard **37 rows / 37 cols** (36 `tp8k8qhipfo`, 37 `tp8k8qhipf`). Ladder/churn not re-run in round 8.
* **§13.12–§13.16 verified present; no §13.17 needed** — round-8's witness-grep lesson (`measure.out` env grep missing `HC_MIX_FAST`/`QSA_PREFILL_HIP` → `meta` `env_delta`+`env_sha` authoritative) is covered by §13.16 + `notes/42` §14.5. Batch-8 PPL stochasticity (§13.11) unchanged: deterministic = prompt_ppl 1.2318803027669676 + batch1 [1.119467, 1.119467]. Detail: `notes/42` §14, `notes/33` §20.2/§20.3, `notes/46` §11.5, `notes/49` §10, `notes/51` §6/§7.

---

## 13. retro-2 后新增的两条规则（2026-12-15 06:58，立即生效）

### 13.1 L1 的 "current" 臂必须是引擎自己的 op —— 不能用拷贝/独立版内核

**教训（round-4 MoE two-phase，代价：验收线定错 + 一次 waiver）**：MoE 两阶段 probe 的
"current" 臂是一份拷贝的 `moe_q8_0` kernel，在 probe 里跑 w1 **8.57–8.75 ms/layer**；引擎
二进制里同一个 kernel 实际只跑 **7.59 ms**（拷贝版慢 ~13%）。于是 L1 报 w1 −19.4% / w2
−4.5%、投影 **−76 ms**（band −60…−80），而引擎内真实值是 **w1 −6.7% / w2 −2.0% / chain
−4.75% = −28.4 ms/48L**（`notes/33` §16.1 的 in-engine op A/B）。预注册验收线
`prefill_4096 ≥ 2140 或 S2 ≤ 1905` 是从 −76 ms 投影推出来的；实测 2137.91 / 1914.15 **差
之毫厘未达标**，一个真实的 +0.9% 提升差点被自己的 gate 拒掉（06:35 由 lead 说明理由后
豁免采纳）。

**规则**：
1. L1 的 "current" 臂**必须**是引擎二进制自己的 op（`torch.ops._C...` 或引擎实际调用的那个
   module / 同一 `.so` 内的 kernel），**不得**用拷贝的 kernel、独立编译的 hipcc 版、或
   "等价" 重写作为基线。拷贝版与引擎版在编译器 flag / occupancy / 寄存器分配上可能差
   ~10-15%，足以把 delta 放大 2-3 倍。
2. 若因故只能用拷贝版，只能报"相对方向"，**不得**用它的绝对值去推 e2e 投影或验收线。
3. L1 的"two-phase/second arm"如果与引擎共用同一 `.so` 的 op，可直接 `env=0/1` 在同一
   二进制里 A/B（`notes/33` §16.1 的 `prefill_tile_probe` 做法），这是首选形态。

### 13.2 验收阈值必须按 cell 噪声标定，不能按 L1 投影标定

**教训**：attach `prefill_4096` 的 boot-to-boot 噪声 ±10–15 ms（±0.5%）；c8 ±0.2–0.3 ms；
S2 TTFT@4096 ±2 ms。round-4 的 MoE gate（2140）落在 attach cell 的噪声带内，导致"差 2.1
t/s"无法在统计上区分；HC gate（2110 / 1935）则恰好满足。MTP 的 D 带 `[3,64]` 是非 MTP
标定的（健康 MTP boot 的 late 69s 被误判 RED）。

**规则**：
1. 预注册（boot 前写进 message）的接受阈值 **≥ 3× 该 cell 的实测噪声**；噪声取同配置
   相邻 boot 的实测差（可用 `--check` 窗口 / 历史行）。
2. 阈值**不得**由 L1 投影推导；若必须给一个数，用 **op-level 实测 delta** 封顶
   （`notes/33` §16.1 的 −28.4 ms/48L），再按 e2e 转移率 50–60% 打折。
3. 若实测离 gate 差 **< 1× 噪声**：处置规则必须在 boot 前写清楚（默认 = 不采纳；例外 =
   先看跨 cell 一致性 + op-level 确认，且由 lead 书面豁免并记录理由）。waiver 是记录的
   例外，不是习惯。
4. 每轮 gate 的"miss/waive"必须同时写进 `notes/99` §19.2 的 corrections 表。

### 13.3 补充（retro-2 审阅后，2026-12-15 07:00）

（retro-2 的审计修正了 13.1–13.2 的若干数字与措辞；以下为补充/收紧项。）
1. **只改 prefill 的 lever**：预注册 "c1/c8 零假设 + 噪声带"（同 boot 重复：c1 ±0.05 ms、c8 ±0.2 ms、prefill_4096 ±0.3%、S2 ±3 ms、P1 ±80 ms）；带外才允许称变化。`tp8moe` 的 c8 51.63 vs 52.48 是 rebuild 噪声，不得写成 lever 效果。
2. **waiver 必须在测量前写明条件**（"门基于 X；若 in-engine op A/B 显示 Y 则按 Z 改判"），不得结果出来后补；同 binary 的 in-engine op A/B 可以替代 L1 投影，但不能替代 flag-OFF e2e 对照（`notes/34` 补丁 3）。
3. **`--check` pin 每轮随 canonical row 重钉，prefill 窗口收紧到 ±2–3%**：**已执行五次**——round-5 收尾（07:45）`tp8gdn`；round-6 收尾（09:10）`tp8k6f`；round-7 收尾（11:0x）`tp8k7hc`；round-8 中间目标 `tp8k8fast2`（17.920 ±2.5 % / 2372.242 ±2.5 %，已被 QSA 取代）；**round-8 收尾 FINAL 重钉 `tp8k8qhipf`**（c1 **17.95 ±2.5 % = 17.50–18.40**、c8 带 **43.8–45.6** = agg 175.4–182.6、prefill **2437 ±2.0 % = 2388.3–2485.7**（故意 ±2.0 %：QSA-off row 2372–2376.5 不过地板）、TTFT@512 **430.5 ±2.5 % = 419.7–441.3**；pin `94af09e502` + bench REF/self-test，131/131）。按设计 fail 的 row：`tp8k8qhipfo`/`tp8k8fast2`/`tp8k8fast`/`tp8k8df`/`tp8k8dall`/`tp8k8w1f`/`tp8k8w1fo`/`tp8k7hc`/…（QSA-off 或旧 lever，rc=5）；`tp8k8qhipf` 唯一 rc=0；self-test 131/131。pin 编辑 = lead（`bench/quick_probe.py` + `docs/gfx906-notes/tools/` + README）；本表记录目标窗口。
4. **gate-first 是字面的**：boot 内任何 timing cell（含 S2/P1）之前必须先跑 batch-8 gate；只在 attach 跑 gate 而 S2/P1 在 gate 之前（`tp8hc`：S2 06:06:08 → P1 06:06:29–06:08:44 → gate 06:08:55）**不算** gate-first，该 boot 的 S2/P1 只能标 `gate=GREEN(post)`。round-4 的 `tp8hc` 正是此情形（值本身与预期一致，保留但标注）；`tp8moe` 是干净顺序（gate 06:22:46 → attach 06:23:45 → S2/P1）。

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

### 13.6 M-dependent kernel 可能是 decode 层回归——必须同时 gate on M 和查 c8（2026-12-15 09:0x，round-6）

**教训（T3 MoE w2 expert-loop，`tp8k6` 首轮；代价：一次 boot pair + 一次 rebuild + 一次 control re-boot）**：w2 loop 只对 prefill 有用（M=4096 时 −30.2 %），但 `_gguf_moe_mmq_min_tokens()` = 5 → **c8 decode（M=8）也走 MMQ `ggml_moe_a8` 路径**，un-gated loop 在 M=8 时 grid 从 ~1480 塌到 ~100 programs，变成 latency-bound，c8 **+2.08 ms（53.64，agg 149.1）**；同一 boot 的 prefill 反而很好（warm 2267.8 t/s）——只看 prefill 会把它当成 win 采纳。修复 `428a312ace`：`n_tokens >= 128`（等价 `ncols_y >= 1280`）才走 loop，M=8 保持旧 two-phase byte-for-byte（88.3 vs 88.0 µs，bitwise）→ c8 恢复 51.67。

**规则**：
1. 任何按 M/rows 分派的 kernel，**采纳前必须在同一 binary 内同时测 prefill M（≥4096）和 decode M（=8，以及 M=1/2）** 的 op-level A/B；只测 prefill 的 L1 不算数。
2. 若 kernel 通过 `min_tokens`/`rows` 阈值进入 decode 路径，**c8/c1 是必须的验收 cell**：c8 带（§4）与 c1 零假设一起看；c8 回归 >0.2 ms 即 fail。
3. e2e 必须用**同 binary 的 flag-OFF control**（round-6 的 `tp8k6fo`）分离 rebuild 漂移；round-6 的 control 证明 `.so b2` 无漂移，c8 +0.09 ms 是噪声，c8 回归已由 M-gate 消除。
4. 首轮失败行（`tp8k6` 53.643）与 gate 目录原样保留，row note 写清归因（M=8 路径），不要删行。


### 13.7 Commit-before-build：csrc 改动先提交再 rebuild（2026-12-15 09:22，round-6）

**教训（round-6 b1 `tp8k6off`/`tp8k6` 行 `bin_stale=1, csrc_dirty_since_build=1`）**：b1 的 `.so a721d9e7` 是从
工作区构建的（`moe.cuh` mtime 08:03:09，link 08:09:23），提交 `807ee3a83a` 落在 link 之后 2 分钟；quick_probe 的
build anchor 取构建时 HEAD（`v0.1.dev12648+g30f077142` → `30f0771429`），于是 `anchor..HEAD` 里的 csrc 提交
（`moe.cuh`）让行上出现 `bin_stale=1`。内容其实一致（0 csrc newer than `.so`；`30f0771429..807ee3a83a` diff =
`moe.cuh` only；op A/B 证明新 kernel 在 binary 里），但每轮都要写一段解释、且容易被读成"二进制与源码不匹配"。
b2 先提交 `428a312ace`（08:41:47）再 link（08:47:51）→ `bin_stale=0`、anchor = `428a312ace`，行完全干净。

**规则**：
1. csrc/构建相关改动**先 commit，再 rebuild**：build anchor 即该 commit，行上 `bin_stale=0 / csrc_dirty_since_build=0`。
2. 必须从脏树构建（紧急修复）时：rebuild 前先 commit；来不及则在构建后立刻 commit，并在 row note 写明
   "anchor `X` = build-time HEAD；built csrc committed as `Y`（diff = csrc only）"。
3. 行上出现 `bin_stale=1` 时先查 `stale_paths` 与 build anchor：若只是"commit 落在 link 之后"的 anchor artifact，
   用 0-csrc-newer + `diff anchor..commit` + op-level 证据说明并在 row note 记录；不要默默忽略。
4. `git diff <build_anchor>..HEAD -- csrc vllm tests` 必须为空（docs-only）才能说"行即 HEAD"；否则写明实际运行的代码。

### 13.8 新 Triton shape 先 warm-up 再测 attach 格（2026-12-15 09:22，round-6）

**教训（round-6 `tp8k6` 首轮 attach `prefill_4k` = 1544.7 t/s / 2651.66 ms，比对照 1894.42 ms 多 ~757 ms）**：新
Triton kernel（QSA `_qsa_ft_prefill_kernel`）在**进程内第一次 >512 行 prefill** 时 JIT 编译；gate 的 prompt 是
512/384 行（≤512）→ 不触发 fulltail → 不预热；attach 的 `prefill_4k` 格成了第一次 >512 行 prefill → 把 ~757 ms
编译算进了 TTFT。S2（warmup=1）与 P1 干净；warm re-attach 得 2267.8 t/s / 1806.14 ms（`tp8k6` 08:39:51 行）。

**规则**：
1. 新 kernel / 新 shape 的首次调用可能 JIT 编译：**attach 的 `prefill_4k` 格之前必须跑一次 ≥4096 token 的
   warm-up prefill**（`tp8k6_measure.sh` 已加 `warmup_4096`，在 gate 之后 attach 之前）；S2 的 discarded warmup
   会吸收它，attach 不会。
2. attach 格异常（只有 prefill 格高几百 ms、c1/c8 正常）优先怀疑 JIT 编译：用 `jit_monitor` 日志或 warm re-attach
   验证后再判回归；warm re-attach 是合法的确认测量（原行保留并标 JIT-polluted）。
3. 冷 JIT 成本是真实的服务代价（~0.76 s/进程）→ 记入 99 §19.2 与 49 §8.2；round-7 把 >512 行 prefill 加进
   `qwen_triton_warmup`（tooling follow-up）。
4. gate 的 prompt 规模（≤512 行）**不算**对 >512 行 shape 的预热；warm-up 形状要覆盖被测 shape 的 M 档。

### 13.9 一个 op-level 的 win 可能在 e2e 里反号——采纳前必须在 forward 里确认（2026-12-15 10:xx，round-7）

**教训（T-A MoE w1 expert-loop，`tp8k7f`）：** op-level A/B 在真实 w1 形状上 **−61.8 ms/48L**（M=4096 uniform：7109→5820.8 µs/layer，−18.1 %；5 种 routing 全部 −18…−25 %，bitwise，b3 上复现），但 e2e **反号**：`tp8k7f` 相对同 binary control `tp8k7fo` → prefill 2257.4→2226.7 t/s（TTFT@4096 **+25.1 ms**）、**S2 +29.05 ms**、P1 +836.6 ms；routing shape 被数据排除，call/layout 一致；未验证（需 w1-ON trace）：in-forward w1 实际 7.6–11.3 ms/layer，或其余 prefill 慢 ~7 %。主假设：loop 的 per-expert-run 未 pipeline 的 26.1 KB weight-tile load（load→sync→compute，20 K-chunks，无 prefetch）在 forward 上下文（TP8 in-flight all-reduce、8 ranks）里丢掉了 two-phase baseline 的 register-prefetch 延迟隐藏。

**规则**：
1. **op-level A/B 只是门槛，不是采纳证据**：任何「只改 prefill」的 kernel/loop，采纳前必须有 **in-forward 证据**（trace 里该 kernel 的实际 ms/layer，或 same-binary e2e ΔS2/ΔP1 一致为正收益）。
2. e2e 反号时先排除 routing/shape、call/layout、binary 洁净度，再定位 in-forward 效应；不要靠调 routing 或加大 tile 去「追回」——先 trace 再 redesign（round-8：trace `moe_q8_0_w1_loop`，再决定 K-chunk prefetch / 128+64 two-phase no-padding tile）。
3. 被拒的 flag 保持 default-OFF、不进 canonical env；行保留（`tp8k7f` 为诊断行），不要把负结果删掉。

### 13.10 延迟初始化的修法可能在下一阶段挂住——修法要在它搬进去的每个阶段验证（2026-12-15 10:xx，round-7）

**教训（T-D AR push/lazy，`tp8k7ar`）：** lazy-init（`e6369740d8`，首次使用时才建 8-rank IPC buffers）**修好了 load 回归**：load witness 正常 **165.2 s**（vs 178 s eager；PLE line 10:57:30 只出现一次）——但 boot **在 capture 阶段挂住**（shm_broadcast stall 10:58:29），`tp8k7ar` 从未 serving，AR **没有测到**。修法把初始化从 load 阶段搬到了 capture 阶段：旧阶段的问题解决了，新阶段（inference mode / per-rank first-use race / capture）出了问题。

**规则**：
1. **deferred/延迟初始化改动必须在它搬进去的每个阶段各验证一次**（load → KV init → warmup/profile → capture → first step），每阶段都要有 witness 和健康预算；不能只看「load 回归消失了」。
2. witness = **per-phase log lines + 健康预算**（load 时间、capture 完成时间、first-token）；hang 时保留日志/目录（`logs/tp8k7ar/`、`logs/ab/server-tp8k7ar-8100.log*`）。
3. 下一版修法：explicit lockstep `force_ready()`（全 rank 在 load 之后、KV/capture 之前，带 barrier）+ 替换 object collective（per-rank broadcast 或 filesystem handle exchange）；push 保持 default-OFF（`notes/45` §11.8）。

### 13.11 batch-8 PPL 不是固定指纹——确定性检查只认 prompt_ppl + batch1（2026-12-15 11:0x，round-7）

**教训：** `tp8k6f` 与 `tp8k7fo` 是**同一 21-var env**、同一 greedy 采样、同一 prompt 集，batch-8 PPL 却不同（k6f [1.077, 1.188, 1.052, 1.11, 1.059, 1.064, 1.054, 1.181]；k7hc [1.118, 1.092, 1.096, 1.169, 1.086, 1.087, 1.138, 1.158, 1.147, 1.23, 1.199, 1.108, 1.129, 1.178, 1.094, 1.148]）——near-tie token 的数值路径敏感性使 batch-8 集合不是指纹。round-6 把该集合变化归因于 QSA fulltail（3e-5 数值差）的说法**撤回**。

**规则**：
1. 确定性检查 = **`prompt_ppl 1.2318803027669676`** + **batch1 `[1.119467, 1.119467]`**（打印 1.1195）；这两个在 control/treatment 间必须逐位相同。
2. batch-8 **集合**只是健康检查（C: each 1.00–1.35；D: 无 <3；E: coherence 8/8），**不得**当作固定指纹或用来做归因；跨 boot 的集合差 ≠ 数值回归。
3. 真正的数值回归看：prompt_ppl、batch1、C 是否越界、D 是否出现 1–3、E 是否崩；以及 corrupt 时 batch8 PPL 会到 2.5–93 量级。

### 13.12 E-coherence 是概率性的：E red → 同 boot 重跑一次 gate；GREEN → 带注记通过；连续两次 red → 拒绝/诊断（2026-12-15 12:43，round-8b）

**现象（`tp8k8df`，b5 control，首次 attach gate 12:43:40）：** A `prompt_ppl 1.2318803027669676` / B batch1 `[1.119467, 1.119467]` / C batch8 PPL 1.078–1.213（健康）/ D `[4×14, 99, 99]`（无 <3）/ G 8×128 token dump 全过，**仅 E coherence FAIL：`1/8 bad: [5] char run ' ' x12; 6-gram '      ' repeated 28x`**；**同 boot 重跑 gate（12:44:25）→ GREEN（all coherent）**；两次确定性锚点逐位相同；该 boot 的 c1 17.90 / prefill 2373.2 / S2 1729.3 / P1 60,444 与 b4 `tp8k8w1f`（17.98 / 2376 / 1728.5 / 60,489.5）一致 → 不是 build/权重回归。这是 gate 历史中**第一次 E red**（至 12:48 唯一一条 `FAIL E coherence`）。

**机制：** E 检查 4 个 prompt × 8 streams 的贪心生成**文本**（`coherence[]`：char run ≤ 10、6-gram 重复 ≤ 6、same-word run ≤ 2、unique-word ratio ≥ 0.62、len ≥ 262；见 `tools/numerics_gate.py`，阈值标定于 16 条健康 stream vs 24 条 corrupted stream）；batch-8 的 arrival 顺序/批内归约顺序会改变 near-tie token 的贪心选择（同 §13.11），个别 stream 可能落入重复循环（空格 run / 6-gram 重复）；同一 prompt、同一 boot 重跑即可恢复 coherent。真正的数值 corruption 会同时打穿 C（batch8 PPL 2.5–93）、D（<3 或 1–3 签名）或 prompt_ppl/batch1；这里 C/D/锚点全健康 → E red 是**解码级概率事件**，不是 corruption。

**规则：**
1. **E red 且 A/B/C/D/F/G 全过 → 同一 boot 重跑 batch-8 gate 一次**；重跑 GREEN → **带注记通过**，row note / notes 写 `E red (stream N: …), same-boot retry GREEN`，两次 gate dir 都保留（`logs/quick_probe/gate-<ts>-<label>/`）。
2. **C / D / prompt_ppl / batch1 是硬指标**：任一越界即 RED，**不得**用"E 重跑"规则掩盖。
3. **E red 两次（同 boot 重跑仍 red，或跨 boot 可复现）、或伴随 C/D/PPL 异常、或换 prompt 集仍 red → 拒绝/按 corruption 诊断**（disentangle：如 `tp8k8cmvf` / `tp8k8qhipf`）。
4. row 取 GREEN 那次 attach；red 那次 `ok=0` 不落 row，只在 row note + gate dir 记录。
5. 报告要求：agent 报 E red 时必须同时给出 C 值、D 值、确定性锚点与同 boot 重跑结果，不能只报"E red"。

**实例：** `tp8k8df`（b5 control）：12:43:40 red（`logs/quick_probe/gate-20261215T044340Z-tp8k8df/`）→ 12:44:25 green（`...044425Z-tp8k8df/`）；row note 见 `results/scoreboard.csv`；round 记录见 `notes/33 §20.3`。同规则适用于 `tp8k8dall`、HC pair（`tp8k8hc6`/`tp8k8fast`）及后续 b5+ boots。


**补充（13:2x，round-8b）**：第 2 例 `tp8k8fast`（24-var HC）首 attach E-red `[1] char run ' ' x12`（**仅空格
run，无 n-gram 重复**）→ 同 boot retry GREEN；`tp8k8fast2` 首 gate E all coherent（无 red）。两例都是「空格
run ×12」；fast 例没有 n-gram 重复，可能是缩进/格式 → E 可能过敏感（阈值 char run > 10；健康标定 char run ≤ 4）。
**频率**：6 个干净 b5/b6 boot 里 2 个首 attach E-red（`tp8k8df`、`tp8k8fast`；`tp8k8fast2`/`tp8k8dall`/`tp8k8qhipfo`/`tp8k8qhipf` 首次即 clean），b4/b3 的 6 个 boot
（w1fo/w1f/k7hc/k7fo/k7f/k6f）0 次 → **round-9 查**：b4 vs b5 固定 prompt 的 N=20 batch-8 coherence 压力
（比分布；tokens 因 arrival jitter 每次不同），并重标定 E（要求 n-gram/word-run 重复或更长 run；或 E 降级为
warning + retry loop）。规则不变：同 boot 重试一次；GREEN 带注记通过；连续两次 red → 拒绝。

### 13.13 间接导入的扩展上用 `hasattr` 做开关 = 假阴性陷阱（2026-12-15 13:0x，round-8b，QSA-HIP）

`vllm._rocm_C` 只在少数 RDNA/gfx906 代码路径被 import；engine worker 进程从不主动 import 它，所以
`hasattr(getattr(torch.ops, "_rocm_C", None), "qsa_prefill_hip")` 在 worker 里是 **False**（二进制里明明有该 op）。
结果：`VLLM_GFX906_QSA_PREFILL_HIP=1` 的 treatment boot 静默退回 `FULLTAIL` Triton，prefill 逐位相同
（1724.08 vs 1725.95 ms），leg 读成"没有效果"；而 in-engine op A/B 因为测试脚本自己显式 import 了 `_rocm_C`
（`present=True`），**根本抓不到**这个陷阱。同 boot 的第二个潜在拦路条件：engine 会
`canonicalize_singleton_dim_strides`（`k_cache.stride(2)=256 != stride(1)=512`）且 q/output/metadata 是 view，
旧 gate 的 contiguity/stride(2) 条件也会拒绝。修法（`64729cd7fa`、`f46c5e5c94`、`a93f11fa4c`）：
(1) 在 gate 里按需 `import vllm._rocm_C`（仅当 flag=1 且 shape gate 命中；sys.modules 缓存，老二进制 import 失败/无 op
→ 返回 None → 照旧回退）；(2) gate 只保留 kernel 真正需要的条件，参数在调用处归一化（未使用的 singleton KV stride 用
`as_strided` 零拷贝、只在非连续 view 时 `.contiguous()`、输出用 `out.copy_`）；(3) **把 gate 决定写成一次性日志见证**：
选中 `logger.info("QSA prefill: HIP kernel active (...)")`，回退 `logger.warning("... fulltail Triton fallback (<原因>)")`。
**规则：判断一个 arm 是否生效前先 grep boot 日志里的 gate 见证行；凡"默认 OFF + 静默回退"的 gate，都要有
witness 日志 + 一个 worker-like（不显式 import 扩展）的 fresh-process 探针。**

### 13.14 限制/溢出检查与 op A/B 必须在引擎最大几何上验证（2026-12-15 13:0x，round-8b，QSA-HIP）

QSA-HIP 的 L1 / in-engine A/B 用的是 585-block 合成 KV（block stride 229,376 → token base 最多 1.7e8–1.7e9 元素，
int32 内），wrapper 里还有一条"32-bit token bases"的 `TORCH_CHECK`；但引擎真实的 **pooled QSA KV cache** 是
~537k tokens = **1199 blocks × 448**、block stride **2,924,544** halves（7.0 GB）→ token base 到 **3.50e9 元素**
（> int32）。`tp8k8hc6` 的 warm-up 4096 prefill 上该 `TORCH_CHECK` 直接把 8 个 rank 打崩
（`RuntimeError: qsa_prefill_hip: KV cache too large for the 32-bit token bases` → API 500 → engine shutdown；
gate 的 `Connection refused` 只是 shutdown 的症状，不是 harness 竞争）。修法（`130a16aefd`）：
kernel token base 改 `long`（`(long)bt[page]*stride_k_block + (long)off*stride_k_token`，`__shfl(long)` 广播，
PV 的 `b0/b1` 也 `long`）——与 Triton fulltail 的 `physical_page.to(tl.int64)` 对齐；wrapper 的检查改为 int64
sanity（`stride(0/1) <= INT_MAX`、`max_base >= 0`、`max_base + 1024 < 2^40`，报错带 shape/strides/page_size/
max_base）；kernel 其余不变（105 VGPR(+1)、0 spill、6528 B LDS、occupancy 2）。**规则：L1/op A/B 的输入必须复现
引擎真实的 shape/strides/block 数（indices/block_table 映射到高物理块，使 base 越过 int32 边界），并在 commit
前跑通；凡是"元素/字节偏移上限、整数宽度"的检查，都要在引擎最大几何上被真正执行一次；合成的"小缓存"只能证明
算法，不证明集成可行。** 另：engine 调用点按位置传 `out` 并**忽略返回值**，HIP 分支若返回新张量而不写 `out`
会静默产出过期数据（`8f93355758` 修：`out.copy_(op_result); return out`；in-engine A/B 的 `H==direct_hip_op`/
fp32-ref self-check 正是为抓这类契约错误；只看计时的 A/B 会漏掉）。

### 13.15 op harness 必须扫 dispatch 的全部 T + mixed-batch 压力；一次 memory fault 即失格（2026-12-15 13:1x，round-8b，GDN C）

**实例：`tp8k8cmvf`（b5 + 26-var：`GDN_DEC_V2_T8=1;GDN_GROUPED_MV=1;QSA_QKV_MV=1`）的 batch-8 decode gate。** 2/8 streams 完成后、6 请求仍 running 时 HSA 报 `Memory Fault Error … kernel: void (anonymous namespace)::fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<c10::Half, float, int>`，`grid=[1536, 6, 1]`、`workgroup=[256,1,1]`，fault 在 GPU index 1/3/5；`VllmWorker-3 died (exit code: None)` → `EngineDeadError`（`logs/ab/server-tp8k8cmvf-8100.log` ~line 6781；gate C 只回 2/16、D [4,4]、E 8/8 "too short" — 那是崩溃的**症状**，不是数值问题）。**根因 OPEN（kernel-fusion audit `notes/46 §12`，修正 `c969232dcd`；"persistent graph-pool 复用" 已被安全探针 `probe_graph_pool.py` 证伪**——同一 pool 里后续 capture 不会覆盖 capture 分配的 tensor，captured fill 在 replay 时恢复）。候选：(1) **profiling throwaway pool**——`profile_cudagraph_memory` 把 2 个最大的 FULL graph（T=8、T=7）capture 进一个临时 pool，随后丢弃并释放该 pool，再做真实 KV alloc/capture → 在 profiling capture 里惰性创建的 per-T `t8_cu_seqlens`/`t8_num_accepted` 表会在真实 graph 里悬空（T=8 健康 → tables[8] 大概早已 eager；T=7 未测）；(2) **T<8 专属的引擎输入异常**（partial batch 的 state_indices/na/cu/strides/out）L1 未建模。保留的事实：fault kernel `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<c10::Half, float, int>`，HSA `grid=[1536,6,1]` = `grid.x*block.x=6*256` × `grid.y=6` = `t8_grid(kv_heads=6, tokens=6)`（T=6 launch；普通 decode 的 `tokens` = 活跃请求数 8→7→6），GPU idx 1/3/5，6 running；**A/B 边界审计无误、不涉案**（fault 行命名 mtp_v2）；同 flags 的 `tp8k8dall` 曾有一次健康 gate；**一次干净 boot 不是安全证明**。修法（kernel 不动；capture guard）：all-9 表在第一个**非 capture** 的 decode call 里 eager 建好；若 T8 的首次调用在 capture 内 → 该次跳过 T8，下一次非 capture 调用再建表；T8 gate 要求 `tables_ready`（绝不用 graph-pool/throwaway 表；若始终没有 eager 调用 → 走 generic）；窄门 `GDN_DEC_V2_T8=1` → 仅 tokens==8（`=2` → 2..8 实验）；`GDN_DEC_V2_T8_DEBUG=1` 按 T 限额 dump（`cap=`、state_slots/ptrs、cu/na/si、strides；D2H 失败 → `DEBUG_D2H_FAILED` 并跳过 launch = 安全诊断）；L1 repro `scratch/k8_glue/{repro_c_t8.py,repro_c_t8b.py,probe_graph_pool.py}`；**b7 = b6 + fix**；**决定性实验 = b7 debug boot `=2;DEBUG=1` + staggered 8→7→6→5**；round-9 重采纳：capture+staggered 压力 + 单 flag 二分；`=1`（仅 T=8）下 C 的 e2e 收益小于 T=2..8 op 数字（A −0.75、B −0.36 bitwise 可独立成立）。
**规则：**
1. **从 dispatch 代码枚举全部会被接受的 T/shape**：`tokens in 2..8` 必须扫 2,3,4,5,6,7,8（不能只扫代表值 1/2/4/8），每个 T 用**引擎实际几何**（head 数/TP 分片/strides）。
2. **mixed/部分批次压力**：decode 路径要跑重复 mixed-batch 压力（请求陆续完成 → batch 8→7→6→…、rows 5–7、不同 T 混合），≥100–1000 步；静态 batch 不足。
3. **一次 memory fault / HSA error / worker death 即失格**（即使其它 boot 干净、即使 E-coherence 可重试）：该 flag/config 立即失去采纳资格，直到根因修复 + 压力复测 + 单 flag 二分；**E-coherence red 可重试（§13.12），GPU fault 绝不可重试**。
4. 报 fault 必须带：faulting kernel 名、grid/workgroup、GPU index、当时 batch/tokens/请求状态（HSA 行 + engine log `Running:`）；不是只报 "engine died"。
5. **E-coherence 频率要盯**：round-8b 的 6 个干净 b5/b6 boot 里 2 个首 attach E-red（`tp8k8df` [5] ' '×12+6-gram×28；`tp8k8fast` [1] ' '×12），`tp8k8fast2`/`tp8k8dall`/`tp8k8qhipfo`/`tp8k8qhipf` 首次即 clean；6 个 b4/b3 boot（w1fo/w1f/k7hc/k7fo/k7f/k6f）0 次；锚点逐位相同、C/D 健康、b5 默认路径 = b4 源码 + flag-gated kernel → 多半是机会/过敏感（fast 的 12 空格 run 无 n-gram 重复，可能是缩进）；**round-9 查：b4 vs b5 固定 prompt 的 N=20 batch-8 coherence 压力（比分布），并重标定 E**（要求 n-gram/word-run 重复或更长 run；或 E 降级为 warning + retry loop）。
6. 记录：`tp8k8cmvf` 无 row（fault）；`tp8k8dall` = decode-leg evidence + fault caveat（withheld）；`tp8k8df` = b5 23-var interim canonical；`tp8k8fast`/`tp8k8fast2` = HC 24-var（b5 canonical `tp8k8fast2`）；`tp8k8qhipfo`/`tp8k8qhipf` = b6 QSA pair（canonical 25-var `tp8k8qhipf`）；`tp8k8hc6` = QSA-HIP 32-bit（§13.14）。
7. **惰性静态 device tensor 不得在 capture/profiling pool 内创建**：per-T 表要在第一个**非 capture** 的 decode 调用里 eager 建好，并加 capture guard（T8 gate 要求 `tables_ready`；首个 T8 在 capture 内则本次跳过、下次非 capture 再建）；**eager op A/B 抓不到 capture/replay/profiling-pool 生命周期**——引擎级 capture + staggered-batch（8→7→6）+ 单 flag 二分 + debug dump 是必需的；"persistent graph-pool 复用" 已被证伪（`probe_graph_pool.py`），不要把它当结论；一次 memory fault 即失格（§13.15 规则 3 不因根因是生命周期而放宽）。

### 13.16 环境见证必须打印全量排序 `VLLM_*` + hash 并与 `env_sha` 对账；测量期间不要改 tracked 文件（2026-12-15 13:2x，round-8b）

**两件事**：(1) `tp8k8fast` 的 witness grep 列表漏了 `HC_MIX_FAST`（只 grep 了旧关键词）→ hc-opt 看到 "无 HC_MIX_FAST" 误报 flag 没设；实际 env 是对的（env_sha 5d544910 + 24 vars）。**规则：env 验证只认 `quick_probe` 的 `env_sha` + 全量 `env_delta`/全量排序 `VLLM_*`，永远不要用部分关键词 grep 推断 env**；`scratch/k7_moe/tp8k7_measure.sh` 的 witness 已改为打印 **FULL sorted VLLM_*（N vars + sha256[:8]）**，与 quick_probe 的 env_sha 对账。(2) `tp8k8dall` 的 attach 行 `dirty=1` 不是 csrc 问题，是测量进行中我改了 tracked 的 `docs/gfx906-notes/38_cheap_validation.md`（notes/38 §13.12 编辑中的窗口）→ 行上出现 `dirty=1` 需要额外解释；**规则：被测量的 boot 期间不要编辑 tracked 文件（docs 先 commit 再 boot，或等测完再写）；row note 必须写明 dirty 来源（docs-only vs csrc）**。相关：`tp8k8cmvf` 的 `dirty=1` 是 prefill-attn 未提交的 `csrc/rocm/qsa_prefill_hip.cu`（未编译，flag off）——csrc dirty 必须在 row note 里区分"未编译、flag 未启用"。

### 13.17 跨 graph 存活的缓冲区在非 capture 调用上创建；机制必须先探测再定根因；同一时刻只允许一个 build driver（2026-12-15 13:1x–14:1x，round-8b/9）

**A. capture 生命周期（GDN C T=6 fault，notes/46 §12）：persistent-pool 复用被 probe 证伪 → 根因 OPEN。** 现象：`tp8k8cmvf`（b5 + 26-var）batch-8 gate 在 8→7→6 时 HSA fault，faulting kernel = `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel`，HSA `grid=[1536,6,1]` = `grid.x*block.x=6*256` × `y=6` = `t8_grid(kv_heads=6, tokens=6)`；同 flags 的 `tp8k8dall` 只跑 T=8（lockstep）→ 干净；A/B 边界审计无问题（fault 行点名 mtp_v2）。初始假设：C 的 T=2..8 launcher 按 T 懒创建 `cu_seqlens`/`num_accepted`，若首次调用落在 capture 内则表进 graph pool、被后续 capture 复用 → T=2..7 dangling、T=8 最后 capture 幸免。**安全探针证伪**（`scratch/k8_glue/probe_graph_pool.py`，2 devs 4 s）：capture 内分配的 `arange`/`ones` 在后续同 pool capture 后 **CLOBBERED=False**（后续分配落在相邻地址、不重叠），且 capture 结束时值为 0（fill 在 replay 才执行）、`g0.replay()` 后恢复 `[0..6]`/`[1..6]` → capture 内建表 + 被 capture 的 fill 在 replay 是安全的；persistent graph-pool 复用机制不成立。**修订：根因 OPEN**，候选 = (1) **profiling throwaway pool**：`profile_cudagraph_memory` 把 `_global_graph_pool`/`manager.pool` 换成 throwaway pool，在其中 capture **最大的 2 个 FULL 图（T=8、T=7；`_capture_descs[FULL]` 按 num_tokens 降序）**，随后丢弃并释放该 pool、再分配真实 KV cache；若某 T 的表是在**该 profiling capture 内**创建（profiling warmup 没走到 T8 分支）→ 表随 throwaway pool 被释放 → 真实图里是 dangling 指针（先打 T=8/T=7；T=8 健康 → tables[8] 多半是 eager 建好的，T=7 未测）；或 (2) **T<8 引擎输入异常**（state_indices/na/cu/strides/out 在 partial batch 下的值/布局）未被 L1 建模。**决定性验证 = b7 debug boot**：`GDN_DEC_V2_T8=2` + `GDN_DEC_V2_T8_DEBUG=1` + staggered 8→7→6→5（`stagger_probe.py`：8 个并发请求不同 max_tokens；lockstep gate 永远测不到 T<8）。**规则：**
1. **跨 graph replay 存活的设备缓冲区只在非 capture 的调用上创建**：`cudaStreamIsCapturing(stream)` 守卫；首次 T8 调用若在 capture 内 → 本次跳过 T8（走 generic），下个非 capture 调用（真实 capture 的 eager warmup）再建表；T8 gate 要求 `tables_ready`；若始终没有非 capture 调用则 T8 永久 off。绝不让 static buffer 落入 graph pool / throwaway pool。
2. **机制未证实前不要写"根因"**：先写**安全探针**（不触发 fault，例如 capture 内分配→后续 capture→宿主读回）；probe 证伪就撤回并写 OPEN + candidates；round-8b 的 "certified" 措辞已撤回（46 §12 14:04 correction、33/38 同步）。
3. **debug 环境变量 + debug boot 是决定性工具**：`*=DEBUG=1` 在 launch 前 D2H 打印关键输入（cu/na/si/strides/shapes/`cap=`/state_slots）并 flush；**D2H 失败时打印 `DEBUG_D2H_FAILED` 并跳过 launch**（debug-only）→ 把"会 fault 的复现"变成安全诊断；按 T 限流（T=6 多打、其余少量）。
4. **L1 复现必须建模 alloc/capture 时序**：`repro_c_t8.py`（eager warmup → 表在 default allocator，T=2..8 全部 bitwise 干净）只证明 launcher 算术；`repro_c_t8b.py`（capture-only，表在 capture 内建）用来测生命周期；两者与 probe 一起留档。
5. **"一次干净 boot"不能证明安全**（§13.15）：dAll T=8 健康 ≠ T<8 安全；按 capture 顺序/最后 T 幸免解释"为什么某 boot 干净"。
6. 修法同时加**窄 gate**（`=1` 只开 T=8，`=2` 才开 2..8）+ 每次 kernel/flag 改动配 debug 通道；一次 memory fault 即失格，即使 probe 未证实根因。

**B. 并发 build 碰撞：一个 build 同时只能有一个 driver。** 13:39:39 QM 启动 b6 build（`build_b5.sh … logs/k8_build_b6.log
scratch/k8_glue/b6_post_build.txt`）；我在 13:40 用 `run_in_background` 也启动了同一 driver（**后台任务实际 13:44:55 才开始**，
跨过了 QM 13:41 的"board free, BUILD NOW"消息）→ 两个容器同时跑 `pip install -e .`（13:44:55–13:45:25）。**实际损害**：
`logs/k8_build_b6.log` 被我的 driver 截断（QM 的 fd 从此在旧 offset 续写 → 4 KB 尾 + 0 填充；`version_line` 丢失，
`grep_error_lines` 不可用）；`b5_pre_build.txt` 被覆盖（同值）；我的容器 `wonderful_hawking` 于 13:45:25 被 `docker rm -f`
杀掉；QM 的容器 `pedantic_burnell` 未受影响。**没有 .o 竞争**：该 build 在每容器 `/tmp/tmp*.build-temp` 里编译，不共享
`gfx906-vllm/build/`；且我的 ninja 在 link/install 前被杀，`_C` 13:45:44 link、`_rocm_C` 13:43:36 link 都晚于 kill。
**规则：**
1. **启动任何 build 前先查**：`docker ps`（有无 build/boot 容器）+ `pgrep -f "build_vllm_gfx906|build_b5.sh"` + 对应 driver
   log 是否 active；`build_b5.sh` 加 guard：发现已有 build driver 在跑（或 build 容器 up）→ abort。绝不依赖
   `run_in_background` 的启动时刻（会延迟数分钟），也不要在收到"开始 build"消息前预先挂后台。
2. **build 期间不跑第二个 driver/不写同名 log/post 文件**；log 名/post 文件由发起者唯一决定（避免两个 driver 写同一路径）。
3. crash 后核对：4 个 `.so` 的 sha/size/mtime 是否都晚于 kill/开始时刻、`csrc_newer_than_C=0`、`BUILD_EXIT`、post 记录；
   若 log 被截断，用 `tr -d '\0'`/post 文件/`.so` 指纹交叉验证；有异常就干净重编（`_C` sha 变化是 full rebuild 非确定性，
   不代表源码变了）。
