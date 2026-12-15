# Validation harness (archived copies)

These are archived copies of the live tools used for every measurement in `notes/99`; they run from
the working directory `/home/powerfulghost/dsh_inference_optimize/` where the live copies are
`bench/quick_probe.py`, `bench/ppl.py` and `scratch/numerics_gate.py` (paths in the notes refer to
those live locations).

- `quick_probe.py` — the cheap-validation probe (`notes/38`): boot / attach / `--check` / `--self-test`.
  Its `--check` reference windows are **pinned to the `tp8k8qhipf` row** (re-pinned 2026-12-15 14:05:
  c1 17.95 ±2.5 %, c8 band 43.8–45.6 ms (agg 175.4–182.6), prefill 2437 ±2.0 %, TTFT 430.5 ±2.5 %);
  the ±2.0 % prefill tolerance is deliberate — the QSA-off rows (control `tp8k8qhipfo` 2376.5, b5
  `tp8k8fast2`/`tp8k8fast` 2372.x) fail the prefill floor (2388) by design, while the c8 band admits
  the same-decode-config rows (`tp8k8fast2` 44.72 / `tp8k8fast` 45.48 / `tp8k8qhipfo` 45.01) and the
  older 23-var controls (`tp8k8df` 50.61, `tp8k8w1f` 50.04) plus the withheld C/A/B row
  (`tp8k8dall` 45.72) fail the c8 band by design. The earlier `tp8k7hc` (11:02), `tp8k6f` (09:10)
  and `tp8gdn` (07:45) pins are superseded. Only the canonical row `tp8k8qhipf` passes; the
  control `tp8k8qhipfo` is distinguished from it by the prefill floor (QSA off), not by c8.
- `numerics_gate.py` — the batch-8 numerics gate A–G (`notes/38` §11). D band since round 5:
  fail only if any first-divergence `< 3`; `> 64` is a recorded late-tie-flip warning.
- `ppl.py` — the ppl gate helper used by the gate (`F`).

Archived 2026-12-15 07:47 at the round-5 close-out, refreshed 09:10 at the round-6 close-out
(`quick_probe.py` = tp8k6f pin), 11:02 at the round-7 close-out (`tp8k7hc` pin; HEAD `b34dc56dd8`
+ the round-7 docs commits) and 14:05 at the round-8 close-out (`tp8k8qhipf` pin; canonical b6
25-var `b5a6ec11`, row `2026-12-15T06:01:08Z`; HEAD `92875c16ce` + the round-8 docs commits).
