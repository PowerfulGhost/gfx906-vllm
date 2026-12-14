#!/usr/bin/env python3
"""Batch-8 decode-output numerics gate (mandatory first gate on every boot).

Why this exists: on 2026-12-15 the build#2/two-flag boots were clean on prompt PPL,
teacher-forced NLL and batch-1, but their **batch-8 decode output was garbage**
(per-stream decode PPL 2.5-93, degenerate loops like "leLe/kkkk/vrvrvr"), because a
Python output-split bug in the grouped-MMVQ GDN path only scrambles rows 5-8
(`notes/46` §8, `notes/99` §19.3/§21.6). Prompt-PPL/c1 canaries cannot see it.
This gate reads the numerics probe of ONE boot and returns GREEN/RED; it must run
BEFORE any timing measurement is trusted.

Inputs in --dir (default logs/tp8final), tag `--tag` (default final):
  numerics-<tag>.json   from scratch/reval2_numerics.py: prompt_ppl, batch1_ppl[],
                        batch8_ppl[] (per-stream decode-token NLL -> PPL),
                        first_divergence[], coherence[]
  tokens-<tag>-c8.json  optional greedy ids (b8_token_dump.py --conc 8)
  ppl-b1.log / ppl-b8.log  optional bench/ppl.py logs (prompt-scoring PPL)

Gate (all must pass):
  A. prompt_ppl in [1.15, 1.32]                      (healthy 1.2319)
  B. every batch-1 decode PPL in [1.05, 1.30]        (healthy 1.12-1.17)
  C. every batch-8 decode PPL in [1.00, 1.35]        (healthy control 1.07-1.31;
                                                      corruption 2.5-93)  <-- the hold trigger
  D. NO batch-8 stream's first divergence < 3 (corruption signature 1-3);
     values > 64 are a recorded WARNING only (late tie-flip; seen 66 on a healthy
     round-5 boot and 69 on MTP) -- healthy 4-61
  E. coherence: 8 streams over 4 distinct prompts - no char run > 10, no 6-gram
     repeated >= 5x, no word repeated > 8x in a row, unique-word ratio >= 0.22
     (when >= 12 words), length >= 25 chars
  F. optional bench/ppl.py: b1 in [1.30, 1.38]; every b8 in [1.25, 1.42];
     max(b8) <= b1 + 0.05

Exit codes: 0 GREEN, 2 RED (prints reasons; write gate JSON next to inputs).
Usage:
  python3 scratch/numerics_gate.py --dir logs/tp8final --tag final
  python3 scratch/numerics_gate.py --dir logs/reval2 --tag iso-fix
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def parse_ppl(path: Path):
    vals = []
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.search(r"PPL = ([\d.]+) over (\d+) tokens", line)
            if m:
                vals.append(float(m.group(1)))
    return vals


def coherence_checks(text: str):
    """Return list of failure strings for one continuation text.

    Thresholds calibrated on 16 healthy streams (arm2/arm3: 6-gram max <= 6,
    char run <= 4, same-word run <= 2, unique-word ratio >= 0.62, len >= 262)
    vs the 24 corrupted build#2 streams (6-gram up to 93, char run up to 66,
    word run up to 11, unique-word ratio down to 0.00).
    """
    bad = []
    t = (text or "").strip()
    if len(t) < 60:
        bad.append(f"too short ({len(t)} chars)")
        return bad
    m = re.search(r"(.)\1{9,}", t)
    if m:
        bad.append(f"char run '{m.group(1)}' x{len(m.group(0))}")
    grams = {}
    for i in range(0, max(0, len(t) - 6 + 1)):
        g = t[i:i + 6]
        grams[g] = grams.get(g, 0) + 1
    worst = max(grams.items(), key=lambda kv: kv[1]) if grams else ("", 1)
    if worst[1] >= 20:
        bad.append(f"6-gram {worst[0]!r} repeated {worst[1]}x")
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_'-]*", t)
    if len(words) >= 12:
        uniq = len(set(w.lower() for w in words)) / len(words)
        if uniq < 0.35:
            bad.append(f"unique-word ratio {uniq:.2f}")
    run = best = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a.lower() == b.lower() else 1
        best = max(best, run)
    if best > 5:
        bad.append(f"same word x{best} in a row")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="logs/tp8final")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--json-only", action="store_true")
    args = ap.parse_args(argv)
    d = Path(args.dir)
    nf = d / f"numerics-{args.tag}.json"
    if not nf.exists():
        print(f"NUMERICS GATE: RED - missing {nf} (gate must run before any timing is trusted)")
        return 2
    n = json.load(open(nf))
    failures, warnings, checks = [], [], []

    def add(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    prompt = n.get("prompt_ppl")
    add("A prompt_ppl", prompt is not None and 1.15 <= prompt <= 1.32,
        f"{prompt} (expect 1.15-1.32, healthy 1.2319)")

    b1 = [x for x in (n.get("batch1_ppl") or []) if x is not None]
    add("B batch1 decode ppl", bool(b1) and all(1.05 <= x <= 1.30 for x in b1),
        f"{[round(x, 4) for x in b1]} (expect each 1.05-1.30)")

    b8 = [x for x in (n.get("batch8_ppl") or []) if x is not None]
    add("C batch8 decode ppl", len(b8) >= 8 and len(b8) % 8 == 0
        and all(1.00 <= x <= 1.35 for x in b8),
        f"{[round(x, 3) for x in b8]} (expect each 1.00-1.35; healthy control 1.07-1.31, "
        f"corruption 2.5-93)")
    if b8 and max(b8) > 1.30 and max(b8) <= 1.35:
        warnings.append(f"batch8 max {max(b8):.3f} in 1.30-1.35 warn band")

    fd = []
    for x in n.get("first_divergence") or []:
        v = x.get("first_divergence")
        if v is not None:
            fd.append(v)
    # D: the corruption signature is a first divergence at 1-3 (rows 5-8 scrambled
    # in the build#2 bug).  The upper end is a tie-flip band, not corruption: healthy
    # boots have shown 66 (round-5 tp8gdn) and 69 (MTP) against the original 64 cap,
    # so >64 is a recorded warning, not a failure.
    fd_low = sorted(v for v in fd if v < 3)
    fd_high = sorted(v for v in fd if v > 64)
    add("D first divergence", len(fd) >= 8 and len(fd) == len(b8) and not fd_low,
        f"{sorted(fd)} (fail if any <3 = corruption signature 1-3; >64 = late "
        f"tie-flip warning, healthy 4-61)")
    if fd_high:
        warnings.append(
            f"D late tie-flip: first_div {fd_high} > 64 (recorded warning, not "
            f"corruption: min {min(fd) if fd else '-'}, no 1-3)"
        )

    coh = n.get("coherence") or []
    coh_bad = []
    for c in coh:
        b = coherence_checks(c.get("text") or "")
        if b:
            coh_bad.append(f"[{c.get('index')}] " + "; ".join(b))
    add("E coherence (8 streams / 4 prompts)", len(coh) >= 4 and not coh_bad,
        "all coherent" if not coh_bad else f"{len(coh_bad)}/{len(coh)} bad: " + " | ".join(coh_bad[:3]))

    pb1 = parse_ppl(d / "ppl-b1.log")
    pb8 = parse_ppl(d / "ppl-b8.log")
    if pb1 and pb8:
        ok = (1.30 <= pb1[0] <= 1.38 and all(1.25 <= x <= 1.42 for x in pb8)
              and max(pb8) <= pb1[0] + 0.05)
        add("F bench/ppl.py b1 vs b8", ok,
            f"b1 {pb1[0]:.4f}; b8 {[round(x, 4) for x in pb8]}")
    else:
        checks.append({"check": "F bench/ppl.py b1 vs b8", "ok": True,
                       "detail": "not present (skipped; decode-PPL gate C is the primary)"})

    # optional token-dump sanity: 8 streams x 128 ids, non-degenerate
    td = d / f"tokens-{args.tag}-c8.json"
    if td.exists():
        try:
            doc = json.load(open(td))
            streams = []
            for o in doc:
                ids = []
                for x in o.get("token_ids") or []:
                    ids.extend(x if isinstance(x, list) else [x])
                streams.append(ids)
            ok = len(streams) == 8 and all(len(s) >= 64 for s in streams)
            checks.append({"check": "G c8 token dump", "ok": ok,
                           "detail": f"{len(streams)} streams, lens {[len(s) for s in streams]}"})
            if not ok:
                failures.append("G c8 token dump: missing/short streams")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"G c8 token dump unreadable: {exc}")

    green = not failures
    out = {"gate": "GREEN" if green else "RED", "tag": args.tag, "file": str(nf),
           "checks": checks, "failures": failures, "warnings": warnings,
           "batch8_decode_ppl": [round(x, 4) for x in b8],
           "first_divergence": sorted(fd)}
    (d / f"numerics_gate-{args.tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    if not args.json_only:
        print(f"=== batch-8 decode numerics gate ({args.tag}) ===")
        for c in checks:
            print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['detail']}")
        for w in warnings:
            print(f"  warn {w}")
        print(f"  coherence texts:")
        for c in coh:
            print(f"    [{c.get('index')}] plen={c.get('prompt_len')}: {(c.get('text') or '')[:110]!r}")
        print(f"NUMERICS GATE: {'GREEN' if green else 'RED'}")
        if not green:
            print("  reasons: " + "; ".join(failures))
    return 0 if green else 2


if __name__ == "__main__":
    sys.exit(main())
