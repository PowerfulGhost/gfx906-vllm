# Validation harness (archived copies)

These are archived copies of the live tools used for every measurement in `notes/99`; they run from
the working directory `/home/powerfulghost/dsh_inference_optimize/` where the live copies are
`bench/quick_probe.py`, `bench/ppl.py` and `scratch/numerics_gate.py` (paths in the notes refer to
those live locations).

- `quick_probe.py` — the cheap-validation probe (`notes/38`): boot / attach / `--check` / `--self-test`.
  Its `--check` reference windows are **pinned to the `tp8gdn` row** (re-pinned 2026-12-15 07:45:
  c1 17.957 ±2.5 %, c8 band 50.8–53.0 ms, prefill 2160.066 ±2.5 %, TTFT 438.257 ±2.5 %).
- `numerics_gate.py` — the batch-8 numerics gate A–G (`notes/38` §11). D band since round 5:
  fail only if any first-divergence `< 3`; `> 64` is a recorded late-tie-flip warning.
- `ppl.py` — the ppl gate helper used by the gate (`F`).

Archived 2026-12-15 07:47 at the round-5 close-out (HEAD `b6cb5a2c11` + this commit).
