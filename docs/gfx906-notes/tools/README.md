# Validation harness (archived copies)

These are archived copies of the live tools used for every measurement in `notes/99`; they run from
the working directory `/home/powerfulghost/dsh_inference_optimize/` where the live copies are
`bench/quick_probe.py`, `bench/ppl.py` and `scratch/numerics_gate.py` (paths in the notes refer to
those live locations).

- `quick_probe.py` — the cheap-validation probe (`notes/38`): boot / attach / `--check` / `--self-test`.
  Its `--check` reference windows are **pinned to the `tp8k6f` row** (re-pinned 2026-12-15 09:10:
  c1 17.942 ±2.5 %, c8 band 50.8–53.0 ms, prefill 2260.634 ±2.5 %, TTFT 433.310 ±2.5 %); the
  earlier `tp8gdn` pin (07:45) is superseded — `tp8gdn`/`tp8k6fo` now fail prefill by design.
- `numerics_gate.py` — the batch-8 numerics gate A–G (`notes/38` §11). D band since round 5:
  fail only if any first-divergence `< 3`; `> 64` is a recorded late-tie-flip warning.
- `ppl.py` — the ppl gate helper used by the gate (`F`).

Archived 2026-12-15 07:47 at the round-5 close-out, refreshed 09:10 at the round-6 close-out
(`quick_probe.py` = tp8k6f pin; HEAD `428a312ace` + the round-6 docs commits).
