# Validation harness (archived copies)

These are archived copies of the live tools used for every measurement in `notes/99`; they run from
the working directory `/home/powerfulghost/dsh_inference_optimize/` where the live copies are
`bench/quick_probe.py`, `bench/ppl.py` and `scratch/numerics_gate.py` (paths in the notes refer to
those live locations).

- `quick_probe.py` — the cheap-validation probe (`notes/38`): boot / attach / `--check` / `--self-test`.
  Its `--check` reference windows are **pinned to the `tp8k7hc` row** (re-pinned 2026-12-15 11:02:
  c1 17.892 ±2.5 %, c8 band 49.2–50.9 ms, prefill 2260.342 ±2.5 %, TTFT 432.708 ±2.5 %); the
  earlier `tp8k6f` (09:10) and `tp8gdn` (07:45) pins are superseded — `tp8k7fo`/`tp8k6f` now fail
  the c8 band, `tp8gdn`/`tp8k6fo` fail prefill, all by design; `tp8k7f` (diagnostic row) passes.
- `numerics_gate.py` — the batch-8 numerics gate A–G (`notes/38` §11). D band since round 5:
  fail only if any first-divergence `< 3`; `> 64` is a recorded late-tie-flip warning.
- `ppl.py` — the ppl gate helper used by the gate (`F`).

Archived 2026-12-15 07:47 at the round-5 close-out, refreshed 09:10 at the round-6 close-out
(`quick_probe.py` = tp8k6f pin) and 11:02 at the round-7 close-out (`tp8k7hc` pin; HEAD `b34dc56dd8`
+ the round-7 docs commits).
