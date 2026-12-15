#!/usr/bin/env python3
"""quick_probe.py -- the cheap, canonical validation unit for an engine change.

Why this exists
---------------
A full L3 matrix (S1-S4 + P1 + M2/M4/M8, 3 reps) costs ~50 min, nearly all of it
engine boots and long-context prefills.  The *boot* is the expensive unit, not a
measurement: after a boot, one more 512/128 cell costs ~3 s at concurrency 1 and
~25 s at concurrency 8.  So iterative changes get validated with this probe
(1 boot + 3 measurements, ~40 s after the engine is healthy) and the full matrix
is reserved for milestones.  See notes/38_cheap_validation.md.

What it measures (the canonical probe set -- do not edit casually)
------------------------------------------------------------------
  dec_c1      512-in / 128-out, concurrency 1   -> pure decode step c1, TTFT@512
  prefill_4k  4096-in / 1-out,  concurrency 1   -> prefill tok/s @ 4096 (TTFT only)
  dec_c8      512-in / 128-out, concurrency 8   -> pure decode step c8, agg tok/s c8
plus one 512/8 warmup request (discarded, as in the matrix' `--warmup 1`).

`pure decode step` is the notes/29 A.4 definition: per request, take the median
ITL after the last >200 ms interleaved-prefill stall, then take the median over
all requests' tails.  Aggregate at c8 = 8 * 1000 / step_c8 (pure decode
aggregate, NOT the cell wall aggregate -- that one is prefill/admission-bound).

Output (one line on stdout; diagnostics on stderr)
--------------------------------------------------
  quick_probe ok=1 mode=boot sha=<serving git sha> sha_src=meta \
      step_c1_ms=21.94 step_c8_ms=57.10 agg_c8_tok_s=140.1 \
      prefill_4096_tok_s=1668 ttft_512_ms=494.0 kv_tokens=586829 \
      capture=[1,2,4,8] allreduce=[] boot_s=75.2 probe_s=41.3 ... utc=...

Every successful run also appends that row to results/scoreboard.csv (header on
first write, flock-protected) and writes the full trace
(raw ITL arrays, provenance, config, cmd) to results/quick_probe/<utc>.json.

Usage
-----
  # boot the shipped TP8 config (notes/29 Appendix B (b)), measure, keep it up
  MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py

  # next iteration against the SAME live server: no boot, ~40 s
  MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --attach --port 8100

  # what a fresh boot would run (no GPU touched)
  python3 bench/quick_probe.py --dry-run

  # CPU-only plumbing gate (mock engine; never touches the real scoreboard)
  python3 bench/quick_probe.py --self-test

  # calibration: compare against the kfusion-gdn reference windows (exit 5 if off)
  python3 bench/quick_probe.py --attach --check

Exit codes: 0 ok; 2 attach/health failure; 3 boot failure; 4 measurement or
provenance failure; 5 --check outside tolerance; 6 board/window/dirty-tree refusal.

Boot mode also requires the serving tree to be **clean** (`git -C
${VLLM_GGUF_TREE:-gfx906-vllm} status --porcelain` empty): a dirty tree plus a SHA
does not identify the code that was measured. `--allow-dirty` overrides, and the
scoreboard row is then marked `dirty=1`.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
import common as C  # noqa: E402
import l3_e2e as L3  # noqa: E402

TOOL_VERSION = "quick_probe/1.0"
DEFAULT_PORT = 8100
DEFAULT_LABEL = "probe"
SCOREBOARD = ROOT / "results" / "scoreboard.csv"
RUNS_DIR = ROOT / "results" / "quick_probe"
LOG_DIR = ROOT / "logs" / "ab"

# --- frozen shipped config: notes/29_e2e_matrix.md Appendix B -----------------
# (a) eager control: --eager on the same env/flags; (b) shipped: cudagraph block.
MATRIX_ENV = (
    "VLLM_DISABLE_PYNCCL=1;"
    "VLLM_GFX906_MOE_PAD_INTER=1;"
    "VLLM_GFX906_QSA_KV_REPLICATE=1;"
    "VLLM_GFX906_QSA_FUSED_PREPARE=0;"
    "VLLM_GFX906_UNMAP_CHECKPOINT=1;"
    "HSA_TOOLS_LIB=0;"
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400"
)
# Adopted 2026-12-14 from reval2 arm3: c8 60.0 -> 57.1 ms step (133.4 -> 140.1 t/s
# aggregate), M8 pure step 63.0 -> 59.7 ms, c1 bit-identical, TTFT/wall unchanged.
MULTIVEC_ENV = "VLLM_GFX906_Q8_MULTIVEC=1"
# Adopted 2026-12-15 (kfusion): GDN grouped MMVQ, reference row `kfusion-gdn`
# == old shipped + MULTIVEC=1 + this flag (c1 21.97 -> 21.43 ms, c8 56.9 -> 55.58 ms,
# agg 140.7 -> 143.94 t/s, prefill/TTFT unchanged).
GDN_ENV = "VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1"
# Adopted 2026-12-15 03:1x from the final TP8 matrix (notes/29 §Q, label
# `tp8final`): the five e2e levers on top of the two-flag base.  c1 21.43 ->
# 17.87 ms, c8 55.58 -> 52.20 ms (agg 153.27), prefill_4096 1666 -> 2004.7 t/s,
# TTFT512 492.6 -> 462.0 ms.  `--no-levers` drops these five (keeps MULTIVEC +
# GDN_GROUPED) == the two-flag `iso-revert` control at 21.48 / 56.64 ms.
FINAL_LEVERS_ENV = (
    "VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1;"
    "VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1;"
    "VLLM_GFX906_QSA_PREFILL_NARROW=1;"
    "VLLM_GFX906_FLA_CHUNK_H_TILE=16x4;"
    "VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8"
)


def matrix_env(no_multivec: bool = False, no_gdn: bool = False,
               no_levers: bool = False) -> str:
    """The shipped env block (FINAL bundle: base + MULTIVEC + GDN + 5 levers).

    Escapes for baselines, all recorded on the row via env_delta/env_sha/label:
      --no-levers   drop the five FINAL levers -> two-flag base (`iso-revert`)
      --no-gdn      drop GDN_GROUPED (on the stack that remains)
      --no-multivec drop MULTIVEC (on the stack that remains)
    """
    env = MATRIX_ENV
    if not no_multivec:
        env += ";" + MULTIVEC_ENV
    if not no_gdn:
        env += ";" + GDN_ENV
    if not no_levers:
        env += ";" + FINAL_LEVERS_ENV
    return env


def label_from_env(env_delta: str) -> str:
    """Row label inferred from the server's actual env_delta."""
    envd = env_delta or ""
    if ("VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1" in envd
            and "VLLM_GFX906_FLA_CHUNK_H_TILE=" in envd):
        return "probe-final"
    if "GDN_GROUPED_MMVQ=1" in envd:
        return "probe-gdn"
    if "MULTIVEC=1" in envd:
        return "probe-mv"
    return "probe"


def default_label(no_multivec: bool = False, no_gdn: bool = False,
                  no_levers: bool = False) -> str:
    """probe-final (full bundle) / probe-gdn (two-flag) / probe-mv / probe."""
    if not no_levers and not no_gdn and not no_multivec:
        return "probe-final"
    if not no_gdn:
        return "probe-gdn"
    if not no_multivec:
        return "probe-mv"
    return "probe"
# Adopted 2026-12-15 (E split grid; c1/c8-reachable graphs are identical to the
# legacy [1,2,4,8] grid, but the split spelling also stops the legacy knob from
# forcing the PREFILL grid to [1,2,4,8]).  NEVER combine this with
# -cc.cudagraph_capture_sizes (tree raises ValueError).
CG_FLAGS = ("-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY "
            "-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]")
TP_FLAGS = "--tensor-parallel-size 8"
FROZEN = dict(max_model_len=262144, gmu=0.90, max_num_seqs=8,
              max_num_batched_tokens=4096)

# --- canonical probe set (name, n_in, conc, n_out) ---------------------------
PROBE = [
    ("dec_c1", 512, 1, 128),
    ("prefill_4k", 4096, 1, 1),
    ("dec_c8", 512, 8, 128),
]
WARMUP = (512, 1, 8)
STALL_MS = 200.0          # notes/29 A.4 "interleaved-prefill stall" threshold
MIN_TAIL_ITL = 8          # fewer clean ITLs than this => not a usable decode step
CELL_TIMEOUT_S = {"dec_c1": 120, "prefill_4k": 180, "dec_c8": 300}

# Reference numbers a NO-OP change must reproduce (used only with --check).
# Sources: notes/99_FINAL_REPORT.md section 15.1/15.2 (post-cliff-fix mission targets).
REF = {
    # Reference = scoreboard row `tp8k8qhipf` (2026-12-15T06:01:08Z / 14:01 +08, the round-8
    # canonical config: 25-var env = 22-var tp8k7hc env + VLLM_GFX906_MOE_W1_LOOP=192 +
    # VLLM_QWEN4EXP_HC_MIX_FAST=1 + VLLM_GFX906_QSA_PREFILL_HIP=1, env_sha b5a6ec11;
    # .so b6: _C ba42c70efd / _rocm_C 32862d7634 (anchor c2d3f60a7e = b5 + int64 QSA-HIP fix
    # 130a16aefd), tree 92875c16ce (docs-only after), KV 537,151; c8 44.91 / agg 178.1 /
    # prefill_4096 2437 t/s / TTFT@4096 1680.8 ms / t512 430.5 ms / S2 1683.15 / P1 ~58.9 s).
    # Re-pinned at the round-8 close-out (2026-12-15) with +-2.5 % point tolerances,
    # prefill +-2.0 % (so the QSA-off rows fail the prefill floor by design) and the c8 band
    # 43.8-45.6 ms (canonical c8 44.91; same-decode-config rows tp8k8fast2 44.72 /
    # tp8k8fast 45.48 / tp8k8qhipfo 45.01 in band; control tp8k8df 50.61, tp8k8w1f 50.04,
    # tp8k8dall 45.72 fail by design).
    # Rows that FAIL by design: `tp8k8qhipfo` (b6 24-var control, QSA off: prefill 2376.5 <
    # 2388); `tp8k8fast2`/`tp8k8fast`/`tp8k8w1f`/`tp8k8w1fo`/`tp8k8df` (prefill 2372-2376,
    # no QSA; df/w1f/w1fo also c8 50+); `tp8k8dall` (c8 45.719 > 45.6, C/A/B withheld);
    # the older `tp8k7*`/`tp8k6*` rows.  The prefill floor (2388) separates the 25-var
    # QSA-on canonical from the 24-var QSA-off control; c8/agg separate the decode config
    # (HC fast on) from the 23-var control (tp8k8df 50.61).
    # c8 is a band: timing is trusted only after the batch-8 decode numerics gate
    # is GREEN (notes/38 §11, §13.12).
    "step_c1_ms": dict(ref=17.95, tol=0.025,
                       source="tp8k8qhipf canonical row (scoreboard 2026-12-15T06:01:08Z; c1 noise +-0.05 ms; tp8k8qhipfo 17.922, tp8k8fast2 17.924)"),
    "step_c8_ms": dict(lo=43.8, hi=45.6,
                       source="tp8k8qhipf reference (c8 44.91 ms; tp8k8fast2 44.72 / tp8k8fast 45.48 / tp8k8qhipfo 45.01 in band; tp8k8df 50.61 / tp8k8w1f 50.04 / tp8k8dall 45.72 fail by design; noise +-0.4 ms)"),
    "agg_c8_tok_s": dict(lo=8000.0 / 45.6, hi=8000.0 / 43.8,
                         source="derived from the step_c8 band: 175.4-182.6 tok/s (178.1 at 44.91)"),
    "prefill_4096_tok_s": dict(ref=2437.0, tol=0.020,
                               source="tp8k8qhipf canonical row (prefill 2437; boot noise +-0.5 %; QSA-off rows 2372-2376.5 fail by design; tp8k8qhipfo control 2376.48 is QSA-off)"),
    "ttft_512_ms": dict(ref=430.5, tol=0.025,
                        source="tp8k8qhipf canonical row (430.5 ms; tp8k8qhipfo 429.7; noise +-0.5 %)"),
}

CSV_COLS = [
    "utc", "mode", "ok", "sha", "sha_src", "env_sha", "env_delta",
    "flags_delta", "dirty", "binary_c", "binary_mtime", "bin_stale",
    "csrc_dirty_since_build", "build_commit_iso", "bin_stale_commit",
    "step_c1_ms", "step_c8_ms",
    "agg_c8_tok_s", "prefill_4096_tok_s", "ttft_512_ms", "ttft_4096_ms",
    "kv_tokens", "capture", "allreduce", "tp", "pp", "max_model_len",
    "max_num_seqs", "max_num_batched_tokens", "eager", "port", "label",
    "boot_s", "probe_s", "note", "tool", "gate",
]


class ProbeError(RuntimeError):
    """A step of the probe failed; .code is the process exit code."""

    def __init__(self, msg: str, code: int = 4):
        super().__init__(msg)
        self.code = code


def log(msg: str) -> None:
    print(f"[quick_probe] {msg}", file=sys.stderr, flush=True)


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def local_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def fmt(v, spec: str = ".2f") -> str:
    return "-" if v is None else format(float(v), spec)


def _tri(v) -> str:
    """None -> '?', bool -> '0'/'1' (compact line/CSV provenance)."""
    return "?" if v is None else ("1" if v else "0")


# =================================================================== tree
def serving_tree() -> Path:
    """The tree server_restart.sh will put on PYTHONPATH for a boot."""
    return Path(os.environ.get("VLLM_GGUF_TREE") or C.VLLM_DIR)


def tree_dirty_state() -> tuple[bool | None, str]:
    """(dirty, detail) of the serving tree. None = cannot determine."""
    tree = serving_tree()
    if not (tree / ".git").exists():
        return None, f"no git tree at {tree}"
    try:
        p = subprocess.run(["git", "-C", str(tree), "status", "--porcelain"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001
        return None, f"git status failed: {exc}"
    if p.returncode != 0:
        return None, f"git status failed rc={p.returncode}"
    lines = [ln for ln in (p.stdout or "").splitlines() if ln.strip()]
    if lines:
        return True, f"{len(lines)} uncommitted path(s): " + "; ".join(lines[:3])
    return False, "clean"


def _file_sha12(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


_BUILD_BASENAMES = {"setup.py", "cmakelists.txt", "makefile"}
_BUILD_SUFFIXES = (".cu", ".cuh", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".cmake")
_CSRC_PREFIX = "csrc/"


def _build_relevant(path: str) -> bool:
    """True when changing this path requires recompiling vllm/_C.abi3.so."""
    p = str(path).replace("\\", "/").strip().strip('"')
    low = p.lower()
    base = low.rsplit("/", 1)[-1]
    return (low.startswith(_CSRC_PREFIX) or base in _BUILD_BASENAMES
            or low.startswith("cmake/") or low.startswith("cmakelists.txt")
            or low.endswith(_BUILD_SUFFIXES))


def _build_anchor(tree: Path) -> tuple[str | None, str | None]:
    """(build_commit_sha, source) recorded by the build itself.

    `vllm/_version.py` is generated at build time by vcs-versioning and carries
    `commit_id = 'g<sha>'`; the installed dist-info under venv/ has the same
    `+g<sha>` in its Version.  This is the exact source commit the current
    `.so` was built from -- far better than guessing from wall-clock times
    (the build commit is typically committed minutes before the .so mtime).
    """
    vf = tree / "vllm" / "_version.py"
    if vf.exists():
        try:
            m = re.search(r"commit_id\s*=\s*['\"]g?([0-9a-f]{7,40})['\"]",
                          vf.read_text(errors="replace"))
            if m:
                return m.group(1), "vllm/_version.py"
        except OSError:
            pass
    try:
        for d in sorted((C.ROOT / "venv").glob(
                "lib/python*/site-packages/vllm-*.dist-info")):
            try:
                md = (d / "METADATA").read_text(errors="replace")
            except OSError:
                continue
            m = re.search(r"^Version:.*\+g([0-9a-f]{7,40})", md, re.M)
            if m:
                return m.group(1), "venv dist-info"
    except OSError:
        pass
    return None, None


def _git_log_commits(tree: Path, rev_range: str | None = None,
                     since_ts: float | None = None,
                     limit: int = 400) -> list:
    """[(commit_ts, short_sha, path)] for commits in the given range."""
    cmd = ["git", "-C", str(tree), "log", "-n", str(limit), "--no-merges",
           "--format=@@%ct %h", "--name-only"]
    if rev_range:
        cmd.append(rev_range)
    if since_ts is not None:
        cmd.append(f"--since=@{int(since_ts)}")
    try:
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    if pr.returncode != 0:
        return []
    out, ts, sha = [], None, None
    for line in (pr.stdout or "").splitlines():
        if line.startswith("@@"):
            parts = line[2:].split()
            ts = int(parts[0]) if parts and parts[0].isdigit() else None
            sha = parts[1] if len(parts) > 1 else None
            continue
        path = line.strip()
        if ts is not None and path:
            out.append((ts, sha, path))
    return out


def _iso(ts: int | None) -> str | None:
    return (datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
            if ts else None)


def binary_state(tree: Path | None = None) -> dict:
    """Identity + freshness of the compiled extension the server will import.

    `bin_stale` = a change to something that REQUIRES A REBUILD landed after the
    `.so` was built: a commit or uncommitted edit under `csrc/`, a C/C++/CUDA
    source/header (`.cu .cuh .cpp .cc .cxx .h .hpp`), or build files (`setup.py`,
    `CMakeLists.txt`, `cmake/`, `*.cmake`).  Python-only commits under `vllm/`
    (and docs/tests/notes) do NOT stale the binary: the post-G3 tree carries
    default-OFF Python commits (hc-opt `hyperconnection.py`, gdn-outproj
    `gguf.py`/`envs.py`, qsa `utils.py`/`envs.py`) on the same `b4fe2226cb37`
    binary as `kfusion-gdn` -> `bin_stale=0, csrc_dirty_since_build=0`.

    "Since build" is anchored on the commit the build itself recorded
    (`vllm/_version.py` `commit_id`, or the venv dist-info `+g<sha>`), so the
    build commit itself (committed minutes before the `.so` mtime) is NOT
    stale.  If no build anchor is available, fall back to the wall-clock window
    `so_mtime - 600 s`.  `csrc_dirty_since_build` narrows the test to `csrc/`.
    Last-commit timestamps (`build_commit_iso`, `csrc_commit_iso`,
    `code_commit_iso`) are kept as human provenance.
    """
    tree = Path(tree or serving_tree())
    out = {"binary_c": None, "binary_mtime": None, "bin_stale": None,
           "csrc_dirty_since_build": None, "bin_stale_commit": None,
           "stale_paths": [], "build_commit": None, "build_source": None,
           "build_commit_ts": None, "build_commit_iso": None,
           "csrc_commit_ts": None, "csrc_commit_iso": None,
           "code_commit_ts": None, "code_commit_iso": None, "binaries": {}}
    so = tree / "vllm" / "_C.abi3.so"
    if so.exists():
        st = so.stat()
        try:
            out["binary_c"] = _file_sha12(so)
        except OSError:
            out["binary_c"] = None
        out["binary_mtime"] = datetime.fromtimestamp(
            st.st_mtime).astimezone().isoformat(timespec="seconds")
        out["binaries"]["_C.abi3.so"] = {
            "sha12": out["binary_c"], "mtime": out["binary_mtime"],
            "size": st.st_size}
        rocm = tree / "vllm" / "_rocm_C.abi3.so"
        if rocm.exists():
            rst = rocm.stat()
            try:
                out["binaries"]["_rocm_C.abi3.so"] = {
                    "sha12": _file_sha12(rocm),
                    "mtime": datetime.fromtimestamp(rst.st_mtime)
                    .astimezone().isoformat(timespec="seconds"),
                    "size": rst.st_size}
            except OSError:
                pass
    if not (tree / ".git").exists():
        return out

    def _last_ts(pathspec: list[str]) -> int | None:
        try:
            pr = subprocess.run(
                ["git", "-C", str(tree), "log", "-1", "--format=%ct",
                 "--", *pathspec],
                capture_output=True, text=True, timeout=20)
            if pr.returncode == 0 and pr.stdout.strip().isdigit():
                return int(pr.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    def _resolves(sha: str) -> bool:
        try:
            pr = subprocess.run(
                ["git", "-C", str(tree), "rev-parse", "--verify", "--quiet",
                 f"{sha}^{{commit}}"],
                capture_output=True, text=True, timeout=20)
            return pr.returncode == 0 and bool(pr.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            return False

    out["code_commit_ts"] = _last_ts(["csrc", "vllm"])
    out["code_commit_iso"] = _iso(out["code_commit_ts"])
    out["csrc_commit_ts"] = _last_ts(["csrc"])
    out["csrc_commit_iso"] = _iso(out["csrc_commit_ts"])

    # uncommitted build-relevant edits also mean the .so cannot match the tree
    worktree = []
    try:
        st = subprocess.run(["git", "-C", str(tree), "status", "--porcelain"],
                            capture_output=True, text=True, timeout=20)
        for line in (st.stdout or "").splitlines():
            path = line[3:].strip()
            if " -> " in path:
                path = path.split(" -> ")[-1].strip()
            if path and _build_relevant(path):
                worktree.append(path)
    except (OSError, subprocess.SubprocessError):
        pass

    if not so.exists():
        return out

    anchor_sha, anchor_src = _build_anchor(tree)
    hits: list = []
    mode = "wall-clock"
    if anchor_sha and _resolves(anchor_sha):
        mode = "build-commit"
        out["build_commit"] = anchor_sha[:10]
        out["build_source"] = anchor_src
        out["build_commit_ts"] = _last_ts_commit(tree, anchor_sha)
        hits = [(ts, sha, path)
                for ts, sha, path in _git_log_commits(
                    tree, rev_range=f"{anchor_sha}..HEAD")
                if _build_relevant(path)]
    else:
        cutoff = so.stat().st_mtime - 600.0
        out["build_source"] = "wall-clock(so_mtime-600s)"
        hits = [(ts, sha, path)
                for ts, sha, path in _git_log_commits(tree, since_ts=cutoff)
                if _build_relevant(path)]

    out["bin_stale"] = bool(hits or worktree)
    out["csrc_dirty_since_build"] = bool(
        [h for h in hits if h[2].lower().startswith(_CSRC_PREFIX)]
        or [w for w in worktree if w.lower().startswith(_CSRC_PREFIX)])
    out["stale_paths"] = sorted({h[2] for h in hits}
                                | {w for w in worktree})[:20]
    if hits:
        newest = max(hits, key=lambda h: h[0])
        out["bin_stale_commit"] = newest[1]
        if mode == "wall-clock":
            # no build anchor: the newest build-relevant commit is the trigger
            out["build_commit_ts"] = newest[0]
    elif worktree:
        out["bin_stale_commit"] = "worktree"
    out["build_commit_iso"] = _iso(out["build_commit_ts"])
    return out


def _last_ts_commit(tree: Path, sha: str) -> int | None:
    try:
        pr = subprocess.run(["git", "-C", str(tree), "log", "-1", "--format=%ct",
                             sha], capture_output=True, text=True, timeout=20)
        if pr.returncode == 0 and pr.stdout.strip().isdigit():
            return int(pr.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def check_tree_clean(args) -> None:
    """A dirty serving tree makes the SHA-only provenance a lie: refuse the boot."""
    dirty, detail = tree_dirty_state()
    if dirty is None:
        log(f"WARNING: cannot determine serving-tree state ({detail}); "
            f"provenance will record dirty=?")
        return
    if dirty and not args.allow_dirty:
        print("quick_probe ok=0 mode=boot ERROR=refused: serving tree has "
              f"uncommitted changes ({detail}); commit/--stash before a canonical "
              "boot, or pass --allow-dirty to mark the row dirty=1", flush=True)
        log(f"REFUSED: {serving_tree()} is dirty ({detail}); a dirty tree + SHA "
            f"does not identify the code that was measured")
        raise SystemExit(6)
    if dirty:
        log(f"WARNING: --allow-dirty: serving tree is dirty ({detail}); the row "
            f"will be marked dirty=1 and is NOT a committed-SHA reference")


# =================================================================== provenance
def _read_tail(path: Path, nbytes: int = 4 * 1024 * 1024) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def parse_meta(log_path: Path | None) -> dict:
    if log_path is None:
        return {}
    p = Path(str(log_path) + ".meta.txt")
    if not p.exists():
        return {}
    out = {}
    try:
        for line in p.read_text(errors="replace").splitlines():
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    except OSError:
        return {}
    return out


def parse_allreduce(log_path: Path | None) -> str | None:
    """The notes/29 ref line: `Using [] all-reduce backends ... group 'tp:0'`.

    Empty list => RCCL process group (correct for this box); a non-empty list
    (e.g. PYNCLL) is the 10-tok/s foot-gun.  Returned verbatim, brackets kept.
    """
    if log_path is None:
        return None
    text = ""
    kvf = Path(str(log_path) + ".kv.txt")
    if kvf.exists():
        text = _read_tail(kvf, 64 * 1024)
    if "all-reduce backends" not in text:
        text = _read_tail(log_path)
    matches = re.findall(
        r"Using \[(.*?)\] all-reduce backends .*?for group 'tp:0'", text)
    if not matches:
        matches = re.findall(r"Using \[(.*?)\] all-reduce backends", text)
    return f"[{matches[-1]}]" if matches else None


# cudagraph capture knobs (vllm/config/compilation.py + vllm/config/vllm.py).
# The legacy grid also sets the PREFILL grid (vllm/config/vllm.py ~2979), which is
# the trap; the split knobs are the recommended spelling:
#   -cc.prefill_cudagraph_capture_token_sizes=[...] / -cc.max_prefill_cudagraph_capture_tokens=N
#   -cc.decode_cudagraph_capture_request_sizes=[...] / -cc.max_decode_cudagraph_capture_requests=N
# Mixing legacy and split knobs is a ValueError in the tree (vllm/config/vllm.py
# ~3046-3062), so it is recorded as INVALID and fails the strict provenance gate.
_CC_LEGACY = ("cudagraph_capture_sizes", "max_cudagraph_capture_size")
_CC_SPLIT = (
    "prefill_cudagraph_capture_token_sizes",
    "max_prefill_cudagraph_capture_tokens",
    "decode_cudagraph_capture_request_sizes",
    "max_decode_cudagraph_capture_requests",
)


def _cc_knobs(flags: str) -> dict:
    """Extract -cc.<field>=<value> and the -cc={"field": ...} JSON shorthand."""
    knobs: dict = {}
    for m in re.finditer(r"-cc=(\{.*?\})(?=\s+-|\s*$)", flags):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            for k, v in obj.items():
                knobs.setdefault(str(k), json.dumps(v) if not isinstance(v, str)
                                 else v)
    for m in re.finditer(r"-cc\.([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", flags):
        knobs[m.group(1)] = m.group(2).strip("'\"")
    return knobs


def _as_int_list(v):
    if v is None:
        return None
    try:
        out = json.loads(v)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(out, list):
        return None
    try:
        return [int(x) for x in out]
    except (TypeError, ValueError):
        return None


def _as_int(v):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _grid(sizes) -> str:
    return "[" + ",".join(str(x) for x in sizes) + "]"


def parse_capture(meta: dict) -> str:
    """Provenance of the cudagraph capture config, from the server's argv.

    Returns one of:
      eager                      -- --enforce-eager (notes/29 config (a))
      [1,2,4,8]                  -- legacy -cc.cudagraph_capture_sizes (also sets
                                    the prefill grid; kept for old rows)
      legacy<=N                  -- legacy -cc.max_cudagraph_capture_size only
      split:dec[...]/pre[...]    -- split knobs (recommended). Each side is
                                    dec[grid] | dec<=N | dec?, pre[...] | preN | pre?
                                    e.g. split:dec[1,2,4,8]/pre4096
      default                    -- no explicit capture grid in argv (engine/
                                    platform default); parseable but implicit
      INVALID:mixed-legacy+split -- both spellings set (tree raises ValueError)
      unknown                    -- genuinely unparseable / no meta at all
    """
    if meta.get("enforce_eager") == "1":
        return "eager"
    flags = meta.get("flags_delta", "")
    knobs = _cc_knobs(flags)
    legacy = [k for k in _CC_LEGACY if k in knobs]
    split = [k for k in _CC_SPLIT if k in knobs]
    if legacy and split:
        return "INVALID:mixed-legacy+split"
    if legacy:
        sizes = _as_int_list(knobs.get("cudagraph_capture_sizes"))
        if sizes is not None:
            return _grid(sizes)
        mx = _as_int(knobs.get("max_cudagraph_capture_size"))
        return f"legacy<={mx}" if mx is not None else "unknown"
    if split:
        dec_sizes = _as_int_list(knobs.get("decode_cudagraph_capture_request_sizes"))
        if dec_sizes is not None:
            dec = "dec" + _grid(dec_sizes)
        else:
            mx = _as_int(knobs.get("max_decode_cudagraph_capture_requests"))
            dec = f"dec<={mx}" if mx is not None else "dec?"
        pre_sizes = _as_int_list(knobs.get("prefill_cudagraph_capture_token_sizes"))
        if pre_sizes is not None:
            pre = "pre" + _grid(pre_sizes)
        else:
            mx = _as_int(knobs.get("max_prefill_cudagraph_capture_tokens"))
            pre = f"pre{mx}" if mx is not None else "pre?"
        if dec == "dec?" and pre == "pre?":
            return "unknown"
        mode = str(knobs.get("cudagraph_mode", "")).upper()
        if (dec_sizes is not None
                and knobs.get("max_prefill_cudagraph_capture_tokens") is None
                and knobs.get("prefill_cudagraph_capture_token_sizes") is None
                and "FULL_DECODE_ONLY" in mode):
            # FULL_DECODE_ONLY captures no prefill graph, so the effective
            # capture set IS the decode request grid (8 graphs for [1..8]).
            return _grid(dec_sizes)
        return f"split:{dec}/{pre}"
    if "enforce_eager" in meta:
        # parseable argv, but no explicit capture grid: platform/engine default
        return "default"
    return "unknown"


def find_server_log(port: int) -> Path | None:
    """Best-effort: newest logs/ab/*.log.meta.txt whose port matches."""
    best = None
    for meta in LOG_DIR.glob("*.log.meta.txt"):
        kv = parse_meta(Path(str(meta)[: -len(".meta.txt")]))
        if str(kv.get("port", "")).strip() != str(port):
            continue
        created = kv.get("created", "")
        if best is None or created > best[0]:
            best = (created, Path(str(meta)[: -len(".meta.txt")]))
    return best[1] if best else None


def resolve_log(args, booted: bool, port: int) -> Path | None:
    if args.server_log:
        return Path(args.server_log)
    if booted:
        return Path(args.log)
    found = find_server_log(port)
    if found is not None:
        log(f"attached: server log auto-detected as {found}")
        return found
    guess = LOG_DIR / f"server-{args.label}-{port}.log"
    if guess.exists():
        return guess
    log("WARNING: no server log found for provenance; "
        "pass --server-log to record sha/capture/allreduce")
    return None


def resolve_sha(meta: dict) -> tuple[str, str]:
    if meta.get("git_commit"):
        return meta["git_commit"], "meta"
    gi = C.git_info(C.VLLM_DIR)
    sha = gi.get("commit")
    if not sha:
        return "unknown", "unknown"
    suffix = "dirty" if gi.get("dirty") else "clean"
    return sha, f"local-tree-{suffix}"


def attached_config(meta: dict, base: str) -> dict:
    flags = meta.get("flags_delta", "")
    tp = re.search(r"--tensor-parallel-size[ =](\d+)", flags)
    pp = re.search(r"--pipeline-parallel-size[ =](\d+)", flags)
    cfg = {
        # absence of the flag means the engine default, 1
        "tp": int(tp.group(1)) if tp else 1,
        "pp": int(pp.group(1)) if pp else 1,
        "max_model_len": None,
        "max_num_seqs": None,
        "max_num_batched_tokens": None,
        "eager": None,
    }
    for key in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        if meta.get(key):
            try:
                cfg[key] = int(meta[key])
            except ValueError:
                pass
    if meta.get("enforce_eager") in ("0", "1"):
        cfg["eager"] = int(meta["enforce_eager"])
    if cfg["max_model_len"] is None:
        cfg["max_model_len"] = L3.fetch_models_limit(base)
    if cfg["eager"] is None:
        cfg["eager"] = 1 if "enforce-eager" in flags else 0
    return cfg


def gather_provenance(base: str, log_path: Path | None, booted: bool) -> dict:
    """Everything the scoreboard needs to be comparable across boots."""
    meta = parse_meta(log_path)
    sha, sha_src = resolve_sha(meta)
    cfg = attached_config(meta, base)

    kv, kv_src = None, None
    if log_path is not None:
        for cand in (Path(str(log_path) + ".kv.txt"), Path(log_path)):
            v = L3.fetch_kv_tokens_from_log(cand)
            if v is not None:
                kv, kv_src = v, cand.name
                break
    kv_live = None
    try:
        kv_live = L3.fetch_kv_tokens_from_metrics(base)
    except Exception:  # noqa: BLE001
        kv_live = None
    if kv is None and kv_live is not None:
        kv, kv_src = kv_live, "/metrics"
    if kv is not None and kv_live is not None and kv != kv_live:
        log(f"WARNING: log KV {kv} != /metrics KV {kv_live}; using /metrics")
        kv, kv_src = kv_live, "/metrics"

    tree_dirty, tree_detail = tree_dirty_state()
    bin_state = binary_state()
    if bin_state.get("bin_stale"):
        log(f"WARNING: vllm/_C.abi3.so (mtime {bin_state['binary_mtime']}) "
            f"predates a commit/edits to build-relevant sources "
            f"({', '.join(bin_state.get('stale_paths') or [])[:160]}); the "
            f"measured binary may not match the measured source "
            f"(bin_stale=1, csrc_dirty_since_build="
            f"{_tri(bin_state.get('csrc_dirty_since_build'))})")
    return {
        "sha": sha, "sha_src": sha_src,
        "tree_dirty": tree_dirty, "tree_detail": tree_detail,
        "binary_c": bin_state.get("binary_c"),
        "binary_mtime": bin_state.get("binary_mtime"),
        "bin_stale": bin_state.get("bin_stale"),
        "csrc_dirty_since_build": bin_state.get("csrc_dirty_since_build"),
        "bin_stale_commit": bin_state.get("bin_stale_commit"),
        "stale_paths": bin_state.get("stale_paths"),
        "build_commit_iso": bin_state.get("build_commit_iso"),
        "csrc_commit_iso": bin_state.get("csrc_commit_iso"),
        "binaries": bin_state.get("binaries"),
        "kv_tokens": kv, "kv_source": kv_src,
        "capture": parse_capture(meta),
        "allreduce": parse_allreduce(log_path),
        "env_delta": meta.get("env_delta", ""),
        "flags_delta": meta.get("flags_delta", ""),
        "env_sha": __import__("hashlib").sha256(
            (meta.get("env_delta", "") + "|" + meta.get("flags_delta", "")
             + "|" + str(cfg.get("eager"))).encode()).hexdigest()[:8]
        if meta else None,
        "config": cfg,
        "log": str(log_path) if log_path else None,
        "meta": meta,
        "booted": booted,
    }


def strict_provenance_ok(prov: dict) -> list[str]:
    missing = []
    if prov["kv_tokens"] is None:
        missing.append("GPU KV cache size")
    if prov["allreduce"] is None:
        missing.append("Using [] all-reduce backends (tp:0)")
    cap = prov.get("capture")
    if cap is None or cap == "unknown" or str(cap).startswith("INVALID"):
        missing.append("cudagraph capture sizes")
    if prov["sha"] == "unknown":
        missing.append("serving git sha")
    return missing


# =================================================================== measurement
def _prompt_cache(n_in: int) -> list[int]:
    key = f"p{n_in}"
    cache = getattr(_prompt_cache, "_cache", None)
    if cache is None:
        cache = {}
        _prompt_cache._cache = cache
    if key not in cache:
        cache[key] = L3.load_prompt(n_in)["token_ids"]
    return cache[key]


def run_cell(base: str, model: str | None, n_in: int, conc: int, n_out: int,
             cell_timeout: float) -> dict:
    ids = _prompt_cache(n_in)
    log(f"cell n_in={n_in} conc={conc} n_out={n_out} (timeout {cell_timeout:.0f}s)")
    return L3.run_cell_raw(base, ids, n_in, conc, n_out, model=model,
                           timeout=cell_timeout, cell_timeout=cell_timeout,
                           stall_timeout=min(600.0, cell_timeout))


def pure_step_tail(itl_ms: list[float], stall_ms: float = STALL_MS) -> list[float]:
    """notes/29 A.4: ITLs after the last interleaved-prefill stall."""
    last = max((i for i, v in enumerate(itl_ms) if v > stall_ms), default=-1)
    return itl_ms[last + 1:]


def analyze_cell(name: str, n_in: int, conc: int, res: dict,
                 require_itl: bool = True) -> dict:
    """Turn one harness cell result into the canonical numbers + raw tails.

    Prefill-only cells (n_out=1) are TTFT measurements: require_itl=False.
    """
    if res.get("status") != "ok":
        raise ProbeError(
            f"cell {name} status={res.get('status')} "
            f"error={res.get('error') or 'unknown'} "
            f"(ok={res.get('ok')}/{conc}, wall={res.get('wall_s') or 0:.1f}s)")
    tails: list[float] = []
    per_req: list[float] = []
    per_req_n: list[int] = []
    ttfts: list[float] = []
    for s in res.get("samples") or []:
        if not s.get("ok"):
            continue
        itl = s.get("itl_ms") or []
        tail = pure_step_tail(itl)
        per_req_n.append(len(tail))
        if s.get("ttft_ms") is not None:
            ttfts.append(float(s["ttft_ms"]))
        if len(tail) >= MIN_TAIL_ITL:
            per_req.append(statistics.median(tail))
            tails.extend(tail)
    if require_itl and len(tails) < MIN_TAIL_ITL * conc:
        raise ProbeError(
            f"cell {name}: only {len(tails)} clean ITLs after the last "
            f"{STALL_MS:.0f}ms stall (n_out too short / request aborted)")
    if not require_itl and not ttfts:
        raise ProbeError(f"cell {name}: no TTFT measured")
    step_ms = statistics.median(tails) if tails else None
    out = {
        "cell": name, "n_in": n_in, "conc": conc, "n_out": res.get("n_out_total"),
        "status": res.get("status"),
        "step_ms": step_ms,
        "step_per_req_med_ms": (statistics.median(per_req) if per_req else None),
        "per_stream_tok_s": 1000.0 / step_ms if step_ms else None,
        "agg_tok_s": conc * 1000.0 / step_ms if step_ms else None,
        "ttft_ms": (statistics.median(ttfts) if ttfts else None),
        "prefill_tok_s": (n_in / (statistics.median(ttfts) / 1000.0)
                          if ttfts and statistics.median(ttfts) > 0 else None),
        "wall_s": res.get("wall_s"),
        "harness_out_tok_s": (res.get("out_tok_s") or {}).get("median"),
        "harness_agg_out_tok_s": res.get("agg_out_tok_s"),
        "n_tail_itl": len(tails),
        "n_tail_per_req": per_req_n,
        "samples": res.get("samples"),
    }
    log(f"cell {name}: step={fmt(out['step_ms'])}ms "
        f"agg={fmt(out['agg_tok_s'], '.1f')}t/s "
        f"ttft={fmt(out['ttft_ms'])}ms "
        f"prefill={fmt(out['prefill_tok_s'])}t/s tail_itl={len(tails)}")
    return out


def served_model_name(base: str) -> str | None:
    try:
        d = L3.http_json(base + "/v1/models", timeout=10)
        return (d.get("data") or [{}])[0].get("id")
    except Exception:  # noqa: BLE001
        return None


def run_probe(base: str, model: str | None, warmup: bool = True) -> dict:
    t0 = time.perf_counter()
    cells: dict[str, dict] = {}
    if warmup:
        ids = _prompt_cache(WARMUP[0])
        log(f"warmup n_in={WARMUP[0]} conc={WARMUP[1]} n_out={WARMUP[2]}")
        w = L3.run_cell_raw(base, ids, WARMUP[0], WARMUP[1], WARMUP[2],
                            model=model, timeout=90, cell_timeout=90,
                            stall_timeout=90)
        if w.get("status") != "ok":
            raise ProbeError(f"warmup request failed: {w.get('error')}")
    for name, n_in, conc, n_out in PROBE:
        timeout = CELL_TIMEOUT_S[name]
        cells[name] = analyze_cell(
            name, n_in, conc,
            run_cell(base, model, n_in, conc, n_out, timeout),
            require_itl=(n_out > 1))
    probe_s = time.perf_counter() - t0
    c1, p4, c8 = cells["dec_c1"], cells["prefill_4k"], cells["dec_c8"]
    fields = {
        "step_c1_ms": c1["step_ms"],
        "step_c8_ms": c8["step_ms"],
        "agg_c8_tok_s": 8 * 1000.0 / c8["step_ms"],
        "prefill_4096_tok_s": p4["prefill_tok_s"],
        "ttft_512_ms": c1["ttft_ms"],
        "ttft_4096_ms": p4["ttft_ms"],
    }
    return {"cells": cells, "fields": fields, "probe_s": probe_s}


# =================================================================== numerics gate
# notes/38 §11 (added 2026-12-15 03:10): the batch-8 decode-output numerics gate
# is the MANDATORY FIRST measurement on every boot.  quick_probe timing cannot
# see text corruption (build#2: clean prompt PPL, clean batch-1, plausible c8
# step, garbage rows 5-8), so a boot's timings are untrusted until this is GREEN.
# The gate itself is the existing scratch/ pipeline (b8_token_dump -> reval2_numerics
# -> bench/ppl.py b1+b8 -> numerics_gate); quick_probe runs it and records the
# verdict (`gate=` in the line, CSV and trace).  RED on boot => stop/teardown,
# exit 7, no row.  On attach, a GREEN boot marker next to the server log is
# reused when binary/env/sha match, else the gate runs before timing.
GATE_TAG = "quick"
GATE_DIRS = C.LOGS / "quick_probe"
GATE_TIMEOUT_S = 300.0


def _safe_tag(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(x)).strip("-")[:40] or "quick"


def gate_marker_path(log_path) -> Path | None:
    if not log_path:
        return None
    return Path(str(log_path) + ".gate.json")


def gate_marker_ok(marker, prov: dict) -> bool:
    """A boot-time GREEN marker can be reused only for the same binary/env/sha."""
    if not isinstance(marker, dict) or marker.get("gate") != "GREEN":
        return False
    for k in ("binary_c", "env_sha", "sha"):
        mv, pv = marker.get(k), prov.get(k)
        if mv and pv and str(mv) != str(pv):
            return False
    return True


def _gate_run(cmd: list[str], timeout: float = GATE_TIMEOUT_S) -> tuple[int, str]:
    try:
        pr = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                            timeout=timeout)
        return pr.returncode, (pr.stdout or "") + (pr.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, f"{type(exc).__name__}: {exc}"


def run_numerics_gate(base: str, model: str, label: str,
                      tag: str = GATE_TAG) -> dict:
    """Run the notes/38 §11 batch-8 decode-output gate against a live server.

    Mirrors scratch/tp8final_matrix.sh block 0:
      tokens-<tag>-c{1,8}.json  (scratch/b8_token_dump.py)
      numerics-<tag>.json       (scratch/reval2_numerics.py --n-out 128 --reps 2)
      ppl-b1.log / ppl-b8.log   (bench/ppl.py --engine openai; b1 + 8 parallel b8)
      numerics_gate-<tag>.json  (scratch/numerics_gate.py, criteria A-G)
    Returns {"status": GREEN|RED, "source": "run", "tag", "gate_dir",
             "gate_json", "reasons", "output_tail", "steps"}.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    gate_dir = GATE_DIRS / f"gate-{stamp}-{_safe_tag(label)}"
    gate_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    res: dict = {"tag": tag, "source": "run", "gate_dir": str(gate_dir),
                 "gate_json": None, "reasons": [], "steps": {}, "rc": None}
    log(f"batch-8 decode numerics gate (notes/38 §11) = FIRST measurement; "
        f"dir {gate_dir}")
    # 1) greedy token dumps: c1 + c8 (criterion G)
    for conc in (1, 8):
        out = gate_dir / f"tokens-{tag}-c{conc}.json"
        rc, txt = _gate_run([py, str(ROOT / "scratch" / "b8_token_dump.py"),
                             "--url", base + "/v1/completions",
                             "--model", model, "--conc", str(conc),
                             "--out", str(out)])
        res["steps"][f"tokens_c{conc}"] = rc
        if rc != 0:
            log(f"  gate step tokens c{conc} rc={rc}: {txt.strip()[-200:]}")
    # 2) numerics probe: prompt PPL, b1/b8 decode PPL, divergence, coherence
    rc, txt = _gate_run([py, str(ROOT / "scratch" / "reval2_numerics.py"),
                         "--base-url", base, "--tag", tag, "--n-out", "128",
                         "--reps", "2"])
    res["steps"]["numerics"] = rc
    src = C.ROOT / "logs" / "reval2" / f"numerics-{tag}.json"
    dst = gate_dir / f"numerics-{tag}.json"
    if src.exists():
        try:
            dst.write_bytes(src.read_bytes())
        except OSError:
            pass
    if rc != 0 or not dst.exists():
        log(f"  gate step reval2_numerics rc={rc}: {txt.strip()[-300:]}")
    # 3) prompt-scoring PPL: b1 + 8 concurrent b8 (criterion F)
    def _ppl(suffix: str, logname: str):
        cmd = [py, str(BENCH / "ppl.py"), "--engine", "openai",
               "--base-url", base, "--model-name", model,
               "--tag", f"qp-{suffix}"]
        rc2, txt2 = _gate_run(cmd)
        (gate_dir / logname).write_text(txt2)
        return rc2, txt2

    rc, txt = _ppl("b1", "ppl-b1.log")
    res["steps"]["ppl_b1"] = rc
    if rc != 0:
        log(f"  gate step ppl b1 rc={rc}: {txt.strip()[-200:]}")
    from concurrent.futures import ThreadPoolExecutor
    b8_lines: list[str] = []
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_ppl, f"b8-{i}", f"ppl-b8-{i}.log")
                    for i in range(8)]
            rcs = []
            for f in futs:
                r, t = f.result()
                rcs.append(r)
                b8_lines += [ln for ln in t.splitlines() if "PPL =" in ln]
        res["steps"]["ppl_b8_ok"] = sum(1 for r in rcs if r == 0)
    except Exception as exc:  # noqa: BLE001 - gate must report, not crash
        res["steps"]["ppl_b8_error"] = f"{type(exc).__name__}: {exc}"
    (gate_dir / "ppl-b8.log").write_text("\n".join(b8_lines) + "\n")
    # 4) verdict: criteria A-G
    rc, txt = _gate_run([py, str(ROOT / "scratch" / "numerics_gate.py"),
                         "--dir", str(gate_dir), "--tag", tag], timeout=120)
    res["rc"] = rc
    (gate_dir / "numerics-gate.out").write_text(txt)
    gj = gate_dir / f"numerics_gate-{tag}.json"
    if gj.exists():
        try:
            g = json.loads(gj.read_text())
            res["gate_json"] = str(gj)
            res["reasons"] = g.get("failures") or []
        except (OSError, json.JSONDecodeError):
            pass
    res["status"] = "GREEN" if rc == 0 else "RED"
    res["output_tail"] = "\n".join(txt.strip().splitlines()[-12:])
    if rc == 0:
        log(f"batch-8 numerics gate: GREEN ({gate_dir})")
    else:
        log(f"batch-8 numerics gate: RED rc={rc} "
            f"reasons={res['reasons'] or res['output_tail'][-300:]}")
    return res


def write_gate_marker(log_path, prov: dict, gate_res: dict) -> None:
    """Record a GREEN boot marker next to the server log for fast attaches."""
    mp = gate_marker_path(log_path)
    if mp is None or not gate_res or gate_res.get("status") != "GREEN":
        return
    try:
        C.write_json(mp, {
            "gate": "GREEN", "utc": utc_iso(), "tag": gate_res.get("tag"),
            "gate_dir": gate_res.get("gate_dir"),
            "gate_json": gate_res.get("gate_json"),
            "binary_c": prov.get("binary_c"), "env_sha": prov.get("env_sha"),
            "sha": prov.get("sha"),
            "note": "boot-time batch-8 decode numerics gate (notes/38 §11); "
                    "reused by quick_probe --attach while binary/env/sha match",
        })
    except OSError as exc:
        log(f"WARNING: could not write gate marker: {exc}")


# =================================================================== scoreboard
def build_line(mode: str, ok: bool, prov: dict, fields: dict,
               boot_s: float | None, probe_s: float | None,
               gate: str = "?") -> str:
    cfg = prov.get("config") or {}
    return (
        f"quick_probe ok={1 if ok else 0} mode={mode} utc={local_iso()} "
        f"sha={prov.get('sha') or 'unknown'} sha_src={prov.get('sha_src') or '?'} "
        f"env_sha={prov.get('env_sha') or '?'} "
        f"dirty={_tri(prov.get('tree_dirty'))} "
        f"bin={prov.get('binary_c') or '?'} "
        f"bin_stale={_tri(prov.get('bin_stale'))} "
        f"csrc_dirty_since_build={_tri(prov.get('csrc_dirty_since_build'))} "
        f"step_c1_ms={fmt(fields.get('step_c1_ms'))} "
        f"step_c8_ms={fmt(fields.get('step_c8_ms'))} "
        f"agg_c8_tok_s={fmt(fields.get('agg_c8_tok_s'), '.1f')} "
        f"prefill_4096_tok_s={fmt(fields.get('prefill_4096_tok_s'), '.0f')} "
        f"ttft_512_ms={fmt(fields.get('ttft_512_ms'), '.1f')} "
        f"kv_tokens={prov.get('kv_tokens') if prov.get('kv_tokens') is not None else '-'} "
        f"capture={prov.get('capture') or 'unknown'} "
        f"allreduce={prov.get('allreduce') or 'unknown'} "
        f"tp={cfg.get('tp') if cfg.get('tp') is not None else '-'} "
        f"maxlen={cfg.get('max_model_len') if cfg.get('max_model_len') is not None else '-'} "
        f"gate={gate} boot_s={fmt(boot_s, '.1f')} probe_s={fmt(probe_s, '.1f')}"
    )


def build_row(mode: str, ok: bool, prov: dict, fields: dict,
              boot_s: float | None, probe_s: float | None, port: int,
              label: str, note: str, gate: str = "?") -> dict:
    cfg = prov.get("config") or {}
    row = {
        "utc": utc_iso(), "mode": mode, "ok": 1 if ok else 0,
        "sha": prov.get("sha") or "", "sha_src": prov.get("sha_src") or "",
        "env_sha": prov.get("env_sha") or "",
        "env_delta": prov.get("env_delta") or "",
        "flags_delta": prov.get("flags_delta") or "",
        "dirty": _tri(prov.get("tree_dirty")),
        "binary_c": prov.get("binary_c") or "",
        "binary_mtime": prov.get("binary_mtime") or "",
        "bin_stale": _tri(prov.get("bin_stale")),
        "csrc_dirty_since_build": _tri(prov.get("csrc_dirty_since_build")),
        "build_commit_iso": prov.get("build_commit_iso") or "",
        "bin_stale_commit": prov.get("bin_stale_commit") or "",
        "step_c1_ms": fields.get("step_c1_ms"),
        "step_c8_ms": fields.get("step_c8_ms"),
        "agg_c8_tok_s": fields.get("agg_c8_tok_s"),
        "prefill_4096_tok_s": fields.get("prefill_4096_tok_s"),
        "ttft_512_ms": fields.get("ttft_512_ms"),
        "ttft_4096_ms": fields.get("ttft_4096_ms"),
        "kv_tokens": prov.get("kv_tokens"),
        "capture": prov.get("capture") or "",
        "allreduce": prov.get("allreduce") or "",
        "tp": cfg.get("tp"), "pp": cfg.get("pp"),
        "max_model_len": cfg.get("max_model_len"),
        "max_num_seqs": cfg.get("max_num_seqs"),
        "max_num_batched_tokens": cfg.get("max_num_batched_tokens"),
        "eager": cfg.get("eager"),
        "port": port, "label": label,
        "boot_s": round(boot_s, 2) if boot_s is not None else "",
        "probe_s": round(probe_s, 2) if probe_s is not None else "",
        "note": note, "tool": TOOL_VERSION, "gate": gate,
    }
    for k in ("step_c1_ms", "step_c8_ms", "agg_c8_tok_s", "prefill_4096_tok_s",
              "ttft_512_ms", "ttft_4096_ms"):
        if isinstance(row[k], float):
            row[k] = round(row[k], 3)
    return row


def append_scoreboard(path: Path, row: dict) -> None:
    """Append a row; if the on-disk header is an older schema, migrate it.

    Columns are only ever added at the end of CSV_COLS.  An existing scoreboard
    written by an older tool version is rewritten once (same order, old rows
    padded with "" for the new columns) so the appended row can never be
    misaligned with the header.  Locked with a sidecar .lock because migration
    replaces the file atomically (an flock on the replaced inode would not
    protect concurrent appenders).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    with open(lock, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            old_rows: list[dict] = []
            header: list[str] | None = None
            if path.exists() and path.stat().st_size > 0:
                with open(path, newline="") as f:
                    raw = list(csv.reader(f))
                if raw:
                    header = raw[0]
                    for r in raw[1:]:
                        d = dict(zip(header, r))
                        old_rows.append({k: d.get(k, "") for k in CSV_COLS})
            if header is not None and header != CSV_COLS:
                tmp = path.with_suffix(path.suffix + ".tmp")
                with open(tmp, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=CSV_COLS)
                    w.writeheader()
                    for d in old_rows:
                        w.writerow(d)
                    w.writerow(row)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
                log(f"scoreboard schema migrated in place ({len(old_rows)} old "
                    f"row(s) preserved; +{len(CSV_COLS) - len(header)} column(s))")
                return
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_COLS)
                if header is None:
                    w.writeheader()
                w.writerow(row)
                f.flush()
                os.fsync(f.fileno())
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def save_run(doc: dict, mode: str, out_dir: Path = RUNS_DIR) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    sha = (doc.get("provenance") or {}).get("sha") or "unknown"
    path = out_dir / f"{stamp}-{mode}-{str(sha)[:12]}.json"
    C.write_json(path, doc)
    return path


# =================================================================== server ops
def base_url(args) -> str:
    if args.base_url:
        return args.base_url.rstrip("/")
    return f"http://127.0.0.1:{args.port}"


def ensure_healthy(base: str, timeout: float = 10.0) -> None:
    ok, symptom = L3.server_healthy(base, timeout=timeout)
    if ok:
        return
    raise ProbeError(f"server not healthy at {base}: {symptom}", code=2)


def preboot_checks(label: str, port: int) -> None:
    if os.environ.get("MATRIX_GPU_WINDOW") != "1":
        print("quick_probe ok=0 mode=boot ERROR=refused: no GPU window "
              "(MATRIX_GPU_WINDOW != 1; the board must be handed to you)",
              flush=True)
        log("REFUSED: set MATRIX_GPU_WINDOW=1 only when the board is yours "
            "(notes/34_gpu_queue.md)")
        raise SystemExit(6)
    expected = f"qwen38-ab-{label}-{port}"
    p = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}\t{{.Image}}"],
        capture_output=True, text=True, timeout=30)
    foreign = []
    for line in (p.stdout or "").splitlines():
        parts = line.split("\t")
        name = parts[0] if parts else ""
        if not name or name == expected:
            continue
        foreign.append(name)
    if foreign:
        print(f"quick_probe ok=0 mode=boot ERROR=refused: foreign GPU "
              f"container(s) running: {', '.join(foreign)}", flush=True)
        log("REFUSED: one engine at a time; `docker rm -f` the other container "
            "or wait for the board")
        raise SystemExit(6)
    if not (C.MODELS_Q8 / "Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf").exists():
        log(f"WARNING: model file missing under {C.MODELS_Q8}")


def boot_server(args) -> float:
    env = matrix_env(args.no_multivec, args.no_gdn, args.no_levers) + (
        (";" + args.extra_env) if args.extra_env else "")
    flags = " ".join(x for x in (TP_FLAGS, "" if args.eager else CG_FLAGS,
                                 args.extra_flags or "") if x)
    cmd = ["bash", str(BENCH / "server_restart.sh"), "restart",
           "--label", args.label, "--port", str(args.port),
           "--gpus", args.gpus, "--log", str(args.log),
           "--env", env, "--flags", flags,
           "--max-model-len", str(FROZEN["max_model_len"]),
           "--gmu", str(FROZEN["gmu"]),
           "--max-num-seqs", str(FROZEN["max_num_seqs"]),
           "--max-num-batched-tokens", str(FROZEN["max_num_batched_tokens"]),
           "--ready-timeout", str(args.ready_timeout)]
    if args.eager:
        cmd.append("--eager")
    log("boot: " + " ".join(cmd))
    log("booting and waiting for /v1/models: ~75 s if the GGUF is page-cache "
        "hot (up to ~250 s cold); progress in " + str(args.log))
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.ready_timeout + 240)
    except subprocess.TimeoutExpired as exc:
        raise ProbeError(f"boot timed out after {args.ready_timeout + 240}s: "
                         f"{exc}") from exc
    boot_s = time.perf_counter() - t0
    tail = "\n".join((p.stderr or "").strip().splitlines()[-12:])
    if tail:
        log("server_restart output (tail):\n" + tail)
    if p.returncode != 0:
        text = _read_tail(Path(args.log), 20000)
        detail = "\n".join(text.strip().splitlines()[-25:])
        if not detail:
            detail = "\n".join((p.stderr or "").strip().splitlines()[-25:])
        raise ProbeError(f"boot failed rc={p.returncode}; last log lines:\n"
                         + detail, code=3)
    return boot_s


# =================================================================== check
def check_reference(fields: dict, tol: float) -> int:
    """Compare the 5 canonical numbers with the reference windows; 5 if off."""
    bad = []
    log(f"reference check (per-key tolerance, fallback {tol * 100:.1f}%; c8 as a band):")
    for key, spec in REF.items():
        got = fields.get(key)
        if got is None:
            bad.append(f"{key}: missing")
            log(f"  {key:20s} MISSING")
            continue
        if "lo" in spec:
            lo, hi = spec["lo"], spec["hi"]
            good = lo <= got <= hi
            edge = lo if got < lo else hi
            delta = (got - edge) / edge
            log(f"  {key:20s} got={got:10.3f} band=[{lo:.3f},{hi:.3f}] "
                f"delta_vs_edge={delta * 100:+6.2f}% "
                f"{'ok' if good else '<-- OUT OF BAND'}  ({spec['source']})")
        else:
            ref = spec["ref"]
            delta = (got - ref) / ref
            use_tol = spec.get("tol", tol)
            good = abs(delta) <= use_tol
            log(f"  {key:20s} got={got:10.3f} ref={ref:10.3f} "
                f"delta={delta * 100:+6.2f}% (tol +-{use_tol * 100:.1f}%) "
                f"{'ok' if good else '<-- OUT OF TOLERANCE'}  ({spec['source']})")
        if not good:
            bad.append(key)
    if bad:
        log(f"MISMATCH: {', '.join(bad)} outside the reference windows; "
            f"something regressed (or the config/env moved -- check the "
            f"provenance columns before believing a number)")
        return 5
    log("reference check: PASS (within noise of notes/29+99)")
    return 0


# =================================================================== dry run
def dry_run(args) -> int:
    mode = "attach" if args.attach else "boot"
    base = base_url(args)
    print(f"[quick_probe] dry-run mode={mode} base={base} port={args.port}")
    print(f"[quick_probe] canonical probe set (after 1 warmup request):")
    for name, n_in, conc, n_out in PROBE:
        print(f"[quick_probe]   {name:10s} n_in={n_in:5d} conc={conc} "
              f"n_out={n_out:4d} timeout={CELL_TIMEOUT_S[name]}s")
    if args.attach:
        logp = resolve_log(args, booted=False, port=args.port)
        prov = gather_provenance(base, logp, booted=False) if logp else {
            "sha": "unknown", "sha_src": "unknown", "kv_tokens": None,
            "capture": "unknown", "allreduce": None, "config": {}, "log": None}
        print(f"[quick_probe] --attach: no boot; would measure the live server")
        print(f"[quick_probe]   sha={prov['sha']} ({prov['sha_src']}) "
              f"kv={prov['kv_tokens']} capture={prov['capture']} "
              f"allreduce={prov['allreduce']} cfg={prov['config']}")
        print(f"[quick_probe]   batch-8 numerics gate: --gate {args.gate} "
              f"(auto: reuse boot marker if binary/env/sha match, else run §11 gate)")
        print(f"[quick_probe]   scoreboard: {args.scoreboard}")
        return 0
    env = matrix_env(args.no_multivec, args.no_gdn, args.no_levers) + (
        (";" + args.extra_env) if args.extra_env else "")
    flags = " ".join(x for x in (TP_FLAGS, "" if args.eager else CG_FLAGS,
                                 args.extra_flags or "") if x)
    cmd = ["bash", str(BENCH / "server_restart.sh"), "restart",
           "--label", args.label, "--port", str(args.port),
           "--gpus", args.gpus, "--log", str(args.log),
           "--env", f'"{env}"', "--flags", f'"{flags}"',
           "--max-model-len", str(FROZEN["max_model_len"]),
           "--gmu", str(FROZEN["gmu"]),
           "--max-num-seqs", str(FROZEN["max_num_seqs"]),
           "--max-num-batched-tokens", str(FROZEN["max_num_batched_tokens"]),
           "--ready-timeout", str(args.ready_timeout)]
    if args.eager:
        cmd.append("--eager")
    print(f"[quick_probe] boot config: eager={int(args.eager)}")
    print(f"[quick_probe]   env:   {env}")
    print(f"[quick_probe]   flags: {flags}")
    print("[quick_probe] would run: " + " ".join(cmd))
    print(f"[quick_probe] batch-8 numerics gate: --gate {args.gate} -> runs as "
          f"FIRST measurement before timing; RED = stop/teardown/exit 7 (§11)")
    print("[quick_probe] (needs MATRIX_GPU_WINDOW=1; refuses if another "
          "qwen38 container is running)")
    print(f"[quick_probe] then: --attach would skip the boot "
          f"(a follow-up probe costs ~40 s, no boot)")
    print(f"[quick_probe] scoreboard: {args.scoreboard}")
    return 0


# =================================================================== self test
class _MockEngine:
    """A tiny OpenAI-compatible SSE server with real streaming semantics.

    prefill: first token arrives after n_in / prefill_tps seconds.
    decode:  per-token interval depends on the number of concurrently active
             streams (simulates the batch-8 step difference), so the c1 and c8
             numbers exercise different paths.
    """

    def __init__(self, prefill_tps: float = 2000.0, decode_ms: float = 4.0,
                 decode_ms_batch: float = 12.0, kv_tokens: int = 586829,
                 model: str = "qwen38-flash-next"):
        self.prefill_tps = prefill_tps
        self.decode_ms = decode_ms / 1000.0
        self.decode_ms_batch = decode_ms_batch / 1000.0
        self.kv_tokens = kv_tokens
        self.model = model
        self.active = 0
        self.lock = threading.Lock()
        self.httpd = None
        self.thread = None
        self.port = None

    def _handler(self):
        engine = self

        from http.server import BaseHTTPRequestHandler

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def _send(self, code, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send(200, json.dumps({"object": "list", "data": [
                        {"id": engine.model,
                         "max_model_len": 262144}]}).encode(),
                        "application/json")
                elif self.path == "/metrics":
                    body = ("# HELP vllm:cache_config_info Information\n"
                            "# TYPE vllm:cache_config_info gauge\n"
                            "vllm:cache_config_info{engine=\"0\","
                            f"kv_cache_size_tokens=\"{engine.kv_tokens}\","
                            "block_size=\"448\"} 1.0\n")
                    self._send(200, body.encode(), "text/plain")
                else:
                    self._send(200, b'{"status":"ok"}', "application/json")

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                prompt = body.get("prompt") or []
                n_in = len(prompt)
                n_out = int(body.get("max_tokens", 1))
                with engine.lock:
                    engine.active += 1
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    time.sleep(n_in / engine.prefill_tps)
                    for i in range(n_out):
                        last = i == n_out - 1
                        obj = {"choices": [{"text": f"t{i} ", "index": 0,
                                            "token_ids": [1000 + i],
                                            "finish_reason":
                                                "stop" if last else None}]}
                        if last:
                            obj["usage"] = {"completion_tokens": n_out,
                                            "prompt_tokens": n_in}
                        self.wfile.write(b"data: " +
                                         json.dumps(obj).encode() + b"\n\n")
                        self.wfile.flush()
                        if not last:
                            with engine.lock:
                                slow = engine.active > 1
                            time.sleep(engine.decode_ms_batch if slow
                                       else engine.decode_ms)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                finally:
                    with engine.lock:
                        engine.active -= 1

        return H

    def start(self) -> str:
        from http.server import ThreadingHTTPServer
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True, name="mock-engine")
        self.thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()


def _write_mock_provenance(tmpdir: Path, port: int, sha: str) -> Path:
    logp = tmpdir / f"server-mock-{port}.log"
    logp.write_text(
        "(EngineCore pid=216) INFO 12-14 14:02:39 [kv_cache_utils.py:1215] "
        "GPU KV cache size: 586,829 tokens, Maximum concurrency for "
        "262,144 tokens per request: 2.24x\n"
        "(Worker pid=331) INFO 12-14 14:00:34 [cuda_communicator.py:409] "
        "Using [] all-reduce backends (in dispatch order) for group 'tp:0' out "
        "of potential backends: ['PYNCCL'].\n")
    (Path(str(logp) + ".meta.txt")).write_text(
        f"label=mock\nport={port}\nmodel=/mock/model.gguf\n"
        f"max_model_len=262144\ngpu_memory_utilization=0.90\n"
        f"max_num_seqs=8\nmax_num_batched_tokens=4096\n"
        f"enforce_eager=0\nprefix_caching=0\nenv_delta=mock\n"
        f"flags_delta=--tensor-parallel-size 8 -cc.mode=none "
        f"-cc.cudagraph_mode=FULL_DECODE_ONLY "
        f"-cc.cudagraph_capture_sizes=[1,2,4,8]\n"
        f"image=gfx906-py:v2\nimage_id=mock\ngit_commit={sha}\n"
        f"created=2026-12-14T22:00:00+08:00\n")
    return logp


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def self_test() -> int:
    """CPU-only plumbing gate: mock engine, no GPU, real scoreboard untouched."""
    checks: list[tuple[str, bool]] = []

    def ck(name: str, good: bool) -> None:
        checks.append((name, bool(good)))
        print(f"[quick_probe]   {'ok  ' if good else 'FAIL'} {name}")

    real_sb = SCOREBOARD
    real_sb_before = real_sb.stat().st_mtime_ns if real_sb.exists() else None
    tool = str(Path(__file__).resolve())
    mock = _MockEngine()
    base = mock.start()
    tmpdir = Path(tempfile.mkdtemp(prefix="quick-probe-selftest-"))
    sha = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
    fixture_log = _write_mock_provenance(tmpdir, mock.port, sha)
    sb = tmpdir / "scoreboard.csv"
    run_dir = tmpdir / "runs"
    print(f"[quick_probe] self-test mock engine on {base}")

    def probe(*extra: str) -> subprocess.CompletedProcess:
        cmd = [sys.executable, tool, "--attach", "--base-url", base,
               "--server-log", str(fixture_log), "--scoreboard", str(sb),
               "--run-dir", str(run_dir), "--port", str(mock.port),
               "--gate", "off"]
        cmd += list(extra)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    try:
        # (1) machine-readable attach probe: values + provenance propagation
        p = probe("--json")
        print(f"[quick_probe] self-test probe rc={p.returncode}")
        doc = None
        if p.returncode == 0:
            try:
                doc = json.loads(p.stdout.strip().splitlines()[-1])
            except (json.JSONDecodeError, IndexError):
                doc = None
        ck("attach --json rc=0", p.returncode == 0)
        ck("attach --json stdout parses", doc is not None)
        fields = (doc or {}).get("fields") or {}
        prov = (doc or {}).get("provenance") or {}
        step_c1 = fields.get("step_c1_ms")
        step_c8 = fields.get("step_c8_ms")
        ck("step_c1 in mock range (3..8ms)", bool(step_c1 and 3.0 <= step_c1 <= 8.0))
        ck("step_c8 in mock range (9..20ms)", bool(step_c8 and 9.0 <= step_c8 <= 20.0))
        ck("c8 step > c1 step", bool(step_c1 and step_c8 and step_c8 > step_c1 * 1.5))
        agg = fields.get("agg_c8_tok_s")
        ck("agg_c8 == 8*1000/step_c8",
           bool(agg and step_c8 and abs(agg - 8000.0 / step_c8) < 1e-6))
        ttft = fields.get("ttft_512_ms")
        ck("ttft_512 in mock range (150..400ms)",
           bool(ttft and 150.0 <= ttft <= 400.0))
        pf = fields.get("prefill_4096_tok_s")
        ck("prefill_4096 ~= 2000 t/s (1500..2600)",
           bool(pf and 1500.0 <= pf <= 2600.0))
        ck("sha from server meta", prov.get("sha") == sha)
        ck("kv_tokens parsed from server log", prov.get("kv_tokens") == 586829)
        ck("capture parsed from meta flags",
           prov.get("capture") == "[1,2,4,8]")
        ck("allreduce parsed as [] (tp:0)", prov.get("allreduce") == "[]")
        ck("mode recorded as attach", (doc or {}).get("mode") == "attach")

        # (2) human scoreboard line (the actual user-facing contract)
        p2 = probe()
        out_lines = p2.stdout.strip().splitlines()
        ck("line mode rc=0", p2.returncode == 0)
        ck("stdout is exactly one line", len(out_lines) == 1)
        line = out_lines[0] if out_lines else ""
        for token in ("quick_probe", "ok=1", "sha=", "step_c1_ms=",
                      "step_c8_ms=", "agg_c8_tok_s=", "prefill_4096_tok_s=",
                      "ttft_512_ms=", "kv_tokens=586829", "capture=[1,2,4,8]",
                      "allreduce=[]", "mode=attach", "probe_s=",
                      "dirty=", "env_sha=", "bin=", "bin_stale=",
                      "csrc_dirty_since_build=", "gate=SKIPPED"):
            ck(f"line contains {token}", token in line)
        import re as _re
        m = _re.search(r"step_c8_ms=([\d.]+)", line)
        line_step = float(m.group(1)) if m else None
        ck("line step_c8 parses", bool(line_step and 9.0 <= line_step <= 20.0))

        # (3) scoreboard CSV: header once, both rows, canonical columns
        ck("scoreboard exists", sb.exists())
        rows = list(csv.DictReader(sb.open())) if sb.exists() else []
        ck("scoreboard has 2 rows", len(rows) == 2)
        ck("scoreboard header = canonical columns",
           bool(rows) and list(rows[0].keys()) == CSV_COLS)
        if len(rows) == 2:
            r0 = rows[0]
            r_agg = float(r0["agg_c8_tok_s"])
            r_step = float(r0["step_c8_ms"])
            ck("CSV agg == 8*1000/step (rounding-tolerant)",
               abs(r_agg - 8000.0 / r_step) < 0.5)
            ck("CSV sha propagated", r0["sha"] == sha)
            ck("CSV allreduce/capture propagated",
               r0["allreduce"] == "[]" and r0["capture"] == "[1,2,4,8]")
            ck("CSV ok=1/mode=attach",
               r0["ok"] == "1" and r0["mode"] == "attach")
        ck("run trace json written",
           run_dir.exists() and len(list(run_dir.glob("*.json"))) == 2)

        # (4) unhealthy server -> non-zero with the error in the output
        dead = f"http://127.0.0.1:{_free_port()}"
        p3 = subprocess.run(
            [sys.executable, tool, "--attach", "--base-url", dead,
             "--scoreboard", str(tmpdir / "sb-dead.csv"), "--no-save"],
            capture_output=True, text=True, timeout=60)
        combined = (p3.stdout or "") + (p3.stderr or "")
        ck("dead server rc!=0", p3.returncode != 0)
        ck("dead server error names the URL",
           dead in combined and ("not healthy" in combined
                                 or "unhealthy" in combined.lower()))

        # (5) board gate: boot without MATRIX_GPU_WINDOW refuses (no docker)
        env = {k: v for k, v in os.environ.items() if k != "MATRIX_GPU_WINDOW"}
        p4 = subprocess.run(
            [sys.executable, tool, "--scoreboard", str(tmpdir / "sb-gate.csv"),
             "--dry-run"], capture_output=True, text=True, timeout=60, env=env)
        ck("--dry-run boot works without window", p4.returncode == 0
           and "would run" in (p4.stdout or ""))

        # (5b) cudagraph capture spellings: legacy, split knobs, JSON, mix error
        ck("legacy capture grid still [1,2,4,8]",
           parse_capture({"enforce_eager": "0", "flags_delta":
                          "-cc.cudagraph_capture_sizes=[1,2,4,8]"}) == "[1,2,4,8]")
        ck("eager capture", parse_capture({"enforce_eager": "1"}) == "eager")
        split_meta = {"enforce_eager": "0", "flags_delta":
                      "--tensor-parallel-size 8 -cc.mode=none "
                      "-cc.cudagraph_mode=FULL_DECODE_ONLY "
                      "-cc.decode_cudagraph_capture_request_sizes=[1,2,4,8] "
                      "-cc.max_prefill_cudagraph_capture_tokens=4096"}
        ck("split knobs -> split:dec[1,2,4,8]/pre4096",
           parse_capture(split_meta) == "split:dec[1,2,4,8]/pre4096")
        ck("split-knob capture passes strict provenance",
           strict_provenance_ok({"kv_tokens": 1, "allreduce": "[]",
                                 "capture": parse_capture(split_meta),
                                 "sha": "x"}) == [])
        ck("split decode sizes only -> dec?/pre? fallbacks",
           parse_capture({"enforce_eager": "0", "flags_delta":
                          "-cc.decode_cudagraph_capture_request_sizes=[1,2,4,8]"})
           == "split:dec[1,2,4,8]/pre?")
        ck("split max-request knobs parse",
           parse_capture({"enforce_eager": "0", "flags_delta":
                          "-cc.max_decode_cudagraph_capture_requests=8 "
                          "-cc.max_prefill_cudagraph_capture_tokens=4096"})
           == "split:dec<=8/pre4096")
        ck("JSON -cc shorthand parses",
           parse_capture({"enforce_eager": "0", "flags_delta":
                          '-cc={"cudagraph_mode":"FULL_DECODE_ONLY",'
                          '"decode_cudagraph_capture_request_sizes":[1,2,4,8]}'})
           == "[1,2,4,8]")
        ck("FULL_DECODE_ONLY decode grid shows effective capture set",
           parse_capture({"enforce_eager": "0", "flags_delta":
                          "-cc.cudagraph_mode=FULL_DECODE_ONLY "
                          "-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]"})
           == "[1,2,3,4,5,6,7,8]")
        ck("default CG flags use split decode grid [1..8]",
           "decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]" in CG_FLAGS)
        ck("default CG flags never mix legacy grid",
           "cudagraph_capture_sizes=" not in CG_FLAGS)
        ck("default boot flags parse to capture [1,2,3,4,5,6,7,8]",
           parse_capture({"enforce_eager": "0",
                          "flags_delta": TP_FLAGS + " " + CG_FLAGS})
           == "[1,2,3,4,5,6,7,8]")
        mix_meta = {"enforce_eager": "0", "flags_delta":
                    "-cc.cudagraph_capture_sizes=[1,2,4,8] "
                    "-cc.decode_cudagraph_capture_request_sizes=[1,2,4,8]"}
        ck("legacy+split mix -> INVALID",
           parse_capture(mix_meta) == "INVALID:mixed-legacy+split")
        ck("mixed capture fails strict provenance",
           any("capture" in m for m in strict_provenance_ok(
               {"kv_tokens": 1, "allreduce": "[]",
                "capture": parse_capture(mix_meta), "sha": "x"})))
        ck("mode-only argv -> default (parseable, not unknown)",
           parse_capture({"enforce_eager": "0", "flags_delta":
                          "-cc.cudagraph_mode=FULL_DECODE_ONLY"}) == "default")
        ck("no meta -> unknown", parse_capture({}) == "unknown")

        # (6) --check reference detector (in-process, no extra measurement)
        # reference = tp8k8qhipf row: 17.95 / 44.91 / 178.1 / 2437 / 430.5
        ref_fields = {"step_c1_ms": 17.95, "step_c8_ms": 44.91,
                      "agg_c8_tok_s": 8000.0 / 44.91,
                      "prefill_4096_tok_s": 2437.0, "ttft_512_ms": 430.5}
        ck("--check passes on the tp8k8qhipf reference row",
           check_reference(dict(ref_fields), 0.10) == 0)
        env_def = matrix_env()
        ck("default boot env has MULTIVEC=1",
           "VLLM_GFX906_Q8_MULTIVEC=1" in env_def)
        ck("default boot env has GDN_GROUPED_MMVQ=1",
           "VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1" in env_def)
        ck("default boot env has the five FINAL levers",
           all(x in env_def for x in (
               "VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1",
               "VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1",
               "VLLM_GFX906_QSA_PREFILL_NARROW=1",
               "VLLM_GFX906_FLA_CHUNK_H_TILE=16x4",
               "VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8")))
        ck("--no-levers -> two-flag base (keeps MULTIVEC+GDN, drops levers)",
           matrix_env(False, False, True)
           == MATRIX_ENV + ";" + MULTIVEC_ENV + ";" + GDN_ENV)
        ck("--no-multivec drops only MULTIVEC",
           "VLLM_GFX906_Q8_MULTIVEC=1" not in matrix_env(True)
           and "VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1" in matrix_env(True))
        ck("--no-gdn drops only GDN",
           "VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1" not in matrix_env(False, True)
           and "VLLM_GFX906_Q8_MULTIVEC=1" in matrix_env(False, True))
        ck("all three escapes -> pre-adoption baseline",
           matrix_env(True, True, True) == MATRIX_ENV)
        ck("default label probe-final", default_label() == "probe-final")
        ck("--no-levers label probe-gdn",
           default_label(False, False, True) == "probe-gdn")
        ck("--no-gdn label probe-mv",
           default_label(False, True) == "probe-mv")
        ck("baseline label probe", default_label(True, True, True) == "probe")
        ck("label_from_env: final bundle -> probe-final",
           label_from_env(env_def) == "probe-final")
        ck("label_from_env: two-flag -> probe-gdn",
           label_from_env(matrix_env(False, False, True)) == "probe-gdn")
        ck("label_from_env: bare base -> probe",
           label_from_env(MATRIX_ENV) == "probe")
        for name, band_val in (("band lo 43.8ms", 43.8),
                               ("tp8k8qhipf 44.91ms", 44.91),
                               ("tp8k8fast2 44.717ms", 44.717),
                               ("tp8k8fast 45.484ms", 45.484),
                               ("tp8k8qhipfo 45.009ms", 45.009),
                               ("band hi 45.6ms", 45.6)):
            ff = dict(ref_fields)
            ff["step_c8_ms"] = band_val
            ff["agg_c8_tok_s"] = 8000.0 / band_val
            ck(f"--check accepts c8 {name}",
               check_reference(ff, 0.10) == 0)
        for name, bad_val in (("tp8k8dall 45.719ms", 45.719),
                              ("tp8k8w1f 50.041ms", 50.041),
                              ("tp8k8df 50.609ms", 50.609),
                              ("qsa-maxm 54.6ms", 54.6),
                              ("iso-revert 56.64ms", 56.64),
                              ("pre-adoption 60.0ms", 60.0)):
            ff = dict(ref_fields)
            ff["step_c8_ms"] = bad_val
            ff["agg_c8_tok_s"] = 8000.0 / bad_val
            ck(f"--check rejects old-config c8 {name}",
               check_reference(ff, 0.10) == 5)
        # prefill floor: 2437 +-2.0 % separates the 25-var QSA-on canonical from
        # the 24-var QSA-off control (tp8k8qhipfo 2376.5) and the b5 rows (2372-2376)
        for name, pf_val in (("tp8k8qhipf 2437", 2437.0),
                             ("-2% edge 2388.3", 2388.3),
                             ("+2% edge 2485.7", 2485.7)):
            ff = dict(ref_fields)
            ff["prefill_4096_tok_s"] = pf_val
            ck(f"--check accepts prefill {name}",
               check_reference(ff, 0.10) == 0)
        for name, pf_val in (("tp8k8qhipfo control 2376.481 (QSA off)", 2376.481),
                             ("tp8k8fast2 2372.242 (QSA off)", 2372.242),
                             ("tp8k7hc old 2260.342", 2260.342),
                             ("2x prefill regression 1218.5", 1218.5)):
            ff = dict(ref_fields)
            ff["prefill_4096_tok_s"] = pf_val
            ck(f"--check rejects prefill {name}",
               check_reference(ff, 0.10) == 5)
        ck("kfusion-gdn row (21.43/55.58/1666.5/492.6) fails new windows",
           check_reference({"step_c1_ms": 21.433, "step_c8_ms": 55.58,
                            "agg_c8_tok_s": 8000.0 / 55.58,
                            "prefill_4096_tok_s": 1666.53,
                            "ttft_512_ms": 492.567}, 0.10) == 5)
        off_fields = dict(ref_fields)
        off_fields["step_c8_ms"] = 120.0
        off_fields["agg_c8_tok_s"] = 8000.0 / 120.0
        ck("--check rejects a 2x decode-step regression",
           check_reference(off_fields, 0.10) == 5)
        ck("binary sha recorded", bool(prov.get("binary_c")))
        ck("bin_stale flag recorded", prov.get("bin_stale") in (True, False, None))
        ck("csrc_dirty_since_build recorded",
           prov.get("csrc_dirty_since_build") in (True, False, None))
        ck("env_delta propagated from meta", prov.get("env_delta") == "mock")
        ck("env_sha present", bool(prov.get("env_sha")))

        # (6a) scoreboard schema migration: old header -> new header, no misalignment
        old_cols = [c for c in CSV_COLS if c not in
                    ("csrc_dirty_since_build", "build_commit_iso",
                     "bin_stale_commit", "gate")]
        old_csv = tmpdir / "old-schema.csv"
        with open(old_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=old_cols)
            w.writeheader()
            w.writerow({c: ("OLD_" + c if c in ("sha", "label") else "") for c in old_cols})
        append_scoreboard(old_csv, rows[0] if rows else {c: "" for c in CSV_COLS})
        mig = list(csv.DictReader(old_csv.open()))
        ck("old-schema scoreboard migrated to current header",
           list(mig[0].keys()) == CSV_COLS and len(mig) == 2)
        ck("migration preserves old row values",
           mig[0]["sha"] == "OLD_sha" and mig[0]["label"] == "OLD_label")
        ck("migration fills new columns for old row + new row",
           mig[0]["csrc_dirty_since_build"] == ""
           and mig[1]["sha"] == (rows[0]["sha"] if rows else ""))

        # (6b) clean-tree preflight primitive (temp git repo, no GPU)
        import shutil as _sh
        repo = tmpdir / "tree"
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        (repo / "a.txt").write_text("x")
        subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t",
                        "-c", "user.name=t", "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t",
                        "-c", "user.name=t", "commit", "-qm", "init"], check=True)
        saved_tree = os.environ.get("VLLM_GGUF_TREE")
        try:
            os.environ["VLLM_GGUF_TREE"] = str(repo)
            d_clean, _ = tree_dirty_state()
            (repo / "a.txt").write_text("y")
            d_dirty, detail = tree_dirty_state()
        finally:
            if saved_tree is None:
                os.environ.pop("VLLM_GGUF_TREE", None)
            else:
                os.environ["VLLM_GGUF_TREE"] = saved_tree
        ck("clean serving tree detected", d_clean is False)
        ck("dirty serving tree detected", d_dirty is True
           and "uncommitted" in detail)

        # --- bin_stale semantics: build-relevant paths only ---
        def _git(repo_path, *args):
            subprocess.run(["git", "-C", str(repo_path), "-c", "user.email=t@t",
                            "-c", "user.name=t", *args], check=True)
        # (a) python-only commit must NOT stale a .so built before it
        repo_py = tmpdir / "tree-py"
        repo_py.mkdir()
        _git(repo_py, "init", "-q")
        (repo_py / "vllm").mkdir()
        (repo_py / "vllm" / "hyperconnection.py").write_text("# py only")
        _git(repo_py, "add", "-A")
        _git(repo_py, "commit", "-qm", "python-only")
        py_so = repo_py / "vllm" / "_C.abi3.so"
        py_so.write_bytes(b"fake")
        os.utime(py_so, (0, 0))
        py_b = binary_state(repo_py)
        ck("python-only vllm commit does NOT stale the binary",
           py_b.get("bin_stale") is False)
        ck("python-only: csrc_dirty_since_build=0",
           py_b.get("csrc_dirty_since_build") is False)
        ck("python-only: no build-relevant stale paths",
           py_b.get("stale_paths") == [])
        # (b) a csrc commit DOES stale it (classic rebuild trigger)
        (repo_py / "csrc").mkdir()
        (repo_py / "csrc" / "k.cu").write_text("// k")
        _git(repo_py, "add", "-A")
        _git(repo_py, "commit", "-qm", "csrc")
        py_b2 = binary_state(repo_py)
        ck("csrc commit stales the binary", py_b2.get("bin_stale") is True)
        ck("csrc commit sets csrc_dirty_since_build=1",
           py_b2.get("csrc_dirty_since_build") is True)
        ck("stale commit tracked", bool(py_b2.get("bin_stale_commit")))
        # (c) .so newer than commit+600s is fresh again
        fresh_ts = time.time() + 3600
        os.utime(py_so, (fresh_ts, fresh_ts))
        ck("fresh .so accepted under new rule",
           binary_state(repo_py).get("bin_stale") is False)
        # (d) uncommitted csrc edit still stales it
        (repo_py / "csrc" / "k.cu").write_text("// k2")
        py_b3 = binary_state(repo_py)
        ck("uncommitted csrc edit stales the binary",
           py_b3.get("bin_stale") is True
           and py_b3.get("csrc_dirty_since_build") is True
           and py_b3.get("bin_stale_commit") == "worktree")

        # --- build-commit anchor (vllm/_version.py commit_id) ---
        # The build commit is usually minutes older than the .so; a wall-clock
        # cutoff would wrongly call it stale.  The generated _version.py records
        # the exact source commit -> commits BEFORE/AT it are in the binary.
        repo_a = tmpdir / "tree-anchor"
        repo_a.mkdir()
        _git(repo_a, "init", "-q")
        (repo_a / "vllm").mkdir()
        (repo_a / "vllm" / "x.py").write_text("# base\n")
        (repo_a / "csrc").mkdir()
        (repo_a / "csrc" / "k.cu").write_text("// base\n")
        _git(repo_a, "add", "-A")
        _git(repo_a, "commit", "-qm", "build source")
        build_sha = subprocess.run(
            ["git", "-C", str(repo_a), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
        (repo_a / "vllm" / "_version.py").write_text(
            f"__version__ = '0.1.dev1+g{build_sha[:10]}'\n"
            f"__commit_id__ = commit_id = 'g{build_sha[:10]}'\n")
        so_a = repo_a / "vllm" / "_C.abi3.so"
        so_a.write_bytes(b"fake")
        os.utime(so_a, (0, 0))
        b_a0 = binary_state(repo_a)
        ck("build anchor read from vllm/_version.py",
           b_a0.get("build_commit") == build_sha[:10]
           and b_a0.get("build_source") == "vllm/_version.py")
        ck("build commit itself is NOT stale (anchor beats wall-clock)",
           b_a0.get("bin_stale") is False
           and b_a0.get("csrc_dirty_since_build") is False)
        # python-only commit AFTER the build source: still not stale
        (repo_a / "vllm" / "hyperconnection.py").write_text("# py only\n")
        _git(repo_a, "add", "-A")
        _git(repo_a, "commit", "-qm", "python-only default-OFF")
        b_a1 = binary_state(repo_a)
        ck("python-only commit after build source -> bin_stale=0",
           b_a1.get("bin_stale") is False
           and b_a1.get("csrc_dirty_since_build") is False)
        # csrc commit AFTER the build source: stale + csrc_dirty
        (repo_a / "csrc" / "quant").mkdir()
        (repo_a / "csrc" / "quant" / "gguf_kernel.cu").write_text("// new\n")
        _git(repo_a, "add", "-A")
        _git(repo_a, "commit", "-qm", "csrc change")
        csrc_sha = subprocess.run(
            ["git", "-C", str(repo_a), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
        b_a2 = binary_state(repo_a)
        ck("csrc commit after build source -> bin_stale=1, csrc=1",
           b_a2.get("bin_stale") is True
           and b_a2.get("csrc_dirty_since_build") is True
           and b_a2.get("bin_stale_commit") == csrc_sha)
        ck("stale path names the csrc file",
           any(p.endswith("gguf_kernel.cu") for p in b_a2.get("stale_paths") or []))
        # build-file (setup.py) commit: stale, but NOT csrc_dirty (csrc hits
        # from the earlier csrc commit are still in the anchor..HEAD range)
        (repo_a / "setup.py").write_text("# build tweak\n")
        _git(repo_a, "add", "-A")
        _git(repo_a, "commit", "-qm", "build file tweak")
        b_a3 = binary_state(repo_a)
        ck("build-file commit after build source -> bin_stale=1",
           b_a3.get("bin_stale") is True)

        # (6c) batch-8 numerics gate helpers (notes/38 §11; no engine needed)
        gprov = {"binary_c": "binAAA", "env_sha": "envAAA", "sha": "shaAAA"}
        good_marker = {"gate": "GREEN", "binary_c": "binAAA",
                       "env_sha": "envAAA", "sha": "shaAAA"}
        ck("gate marker reused when binary/env/sha match",
           gate_marker_ok(good_marker, gprov) is True)
        ck("gate marker rejected on different binary",
           gate_marker_ok({**good_marker, "binary_c": "binBBB"}, gprov) is False)
        ck("gate marker rejected on different env",
           gate_marker_ok({**good_marker, "env_sha": "envBBB"}, gprov) is False)
        ck("gate marker rejected on different sha",
           gate_marker_ok({**good_marker, "sha": "shaBBB"}, gprov) is False)
        ck("RED marker never reused",
           gate_marker_ok({"gate": "RED", "binary_c": "binAAA"}, gprov) is False)
        ck("missing marker not reused", gate_marker_ok(None, gprov) is False)
        mk_log = tmpdir / "mock-server.log"
        mk_log.write_text("x\n")
        write_gate_marker(mk_log, gprov, {"status": "GREEN", "tag": "quick",
                                          "gate_dir": "/tmp/g",
                                          "gate_json": "/tmp/g/j.json"})
        mk = C.read_json(gate_marker_path(mk_log))
        ck("GREEN marker written next to server log",
           gate_marker_ok(mk, gprov) is True and mk.get("gate") == "GREEN")
        write_gate_marker(tmpdir / "r.log", gprov, {"status": "RED"})
        ck("RED gate writes no marker",
           not gate_marker_path(tmpdir / "r.log").exists())
        empty_dir = tmpdir / "gate-empty"
        empty_dir.mkdir()
        grc, gtxt = _gate_run(
            [sys.executable, str(ROOT / "scratch" / "numerics_gate.py"),
             "--dir", str(empty_dir), "--tag", "selftest"], timeout=60)
        ck("numerics_gate verdict RED on an ungated dir",
           grc == 2 and "RED" in gtxt)

        # (7) real scoreboard untouched by the self-test
        after = real_sb.stat().st_mtime_ns if real_sb.exists() else None
        ck("real results/scoreboard.csv untouched", real_sb_before == after)
    finally:
        mock.stop()
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)

    failed = [n for n, ok in checks if not ok]
    print(f"[quick_probe] self-test {'PASS' if not failed else 'FAIL'} "
          f"({len(checks) - len(failed)}/{len(checks)} checks)")
    return 0 if not failed else 1


# =================================================================== main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="cheap canonical validation probe (1 boot + 3 measurements)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan (and parsed provenance) without "
                         "booting or measuring; combine with --attach to only "
                         "parse provenance")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--attach", action="store_true",
                      help="attach to an already-running server; never boots")
    mode.add_argument("--self-test", action="store_true",
                      help="CPU-only mock-engine plumbing gate")
    ap.add_argument("--base-url", default=None,
                    help="server base URL (default http://127.0.0.1:<port>)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--label", default=DEFAULT_LABEL,
                    help=f"server_restart label for boot mode (default {DEFAULT_LABEL})")
    ap.add_argument("--log", default=None,
                    help="server log path for boot mode "
                         f"(default {LOG_DIR}/server-<label>-<port>.log)")
    ap.add_argument("--server-log", default=None,
                    help="explicit server log for provenance in attach mode")
    ap.add_argument("--gpus", default="all")
    ap.add_argument("--ready-timeout", type=int, default=1200)
    ap.add_argument("--eager", action="store_true",
                    help="boot notes/29 config (a) (eager control) instead of "
                         "the shipped cudagraph config (b)")
    ap.add_argument("--extra-env", default=None,
                    help="extra ';'-separated KEY=VALUE env deltas for the boot")
    ap.add_argument("--extra-flags", default=None,
                    help="extra vllm serve flags (quote; argparse gotcha: use "
                         "--extra-flags='-x=1' for a dash-leading value)")
    ap.add_argument("--scoreboard", default=str(SCOREBOARD))
    ap.add_argument("--run-dir", default=str(RUNS_DIR),
                    help="where the per-run trace JSON is written")
    ap.add_argument("--note", default="", help="free-text note for the CSV row")
    ap.add_argument("--json", action="store_true",
                    help="print the full trace as one JSON line instead of the "
                         "scoreboard line")
    ap.add_argument("--no-save", action="store_true",
                    help="do not write the per-run trace JSON")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="compare against the notes/29+99 reference numbers "
                         "(use for a no-op change / calibration; exit 5 if off)")
    ap.add_argument("--tol", type=float, default=0.10,
                    help="--check relative tolerance (default 0.10 = 10%%)")
    ap.add_argument("--no-multivec", action="store_true",
                    help="boot the pre-MULTIVEC baseline (drop "
                         "VLLM_GFX906_Q8_MULTIVEC=1; row env_delta/label then "
                         "tag it as the baseline)")
    ap.add_argument("--no-gdn", action="store_true",
                    help="boot the pre-GDN baseline (drop "
                         "VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1; keeps the row "
                         "distinguishable from the canonical env)")
    ap.add_argument("--no-levers", action="store_true",
                    help="drop the five FINAL e2e levers (keeps MULTIVEC+GDN) "
                         "-> the two-flag `iso-revert` control; label probe-gdn")
    ap.add_argument("--gate", choices=["auto", "on", "off"], default="auto",
                    help="batch-8 decode numerics gate (notes/38 §11): 'auto' "
                         "= mandatory on boot, on attach reuse the boot marker "
                         "if binary/env match else run it; 'on' always run; "
                         "'off' skip (recorded as gate=SKIPPED; debug only)")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="boot even if the serving tree has uncommitted changes "
                         "(the row is marked dirty=1; never use for a reference line)")
    ap.add_argument("--no-strict", action="store_true",
                    help="do not fail when provenance (KV/capture/allreduce) "
                         "is missing")
    return ap.parse_args(argv)


def _port_from_base(base: str | None, default: int) -> int:
    if not base:
        return default
    try:
        from urllib.parse import urlparse
        return urlparse(base).port or default
    except ValueError:
        return default


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    args.port = _port_from_base(args.base_url, args.port)
    explicit_label = args.label != DEFAULT_LABEL
    if not args.attach and not explicit_label:
        args.label = default_label(args.no_multivec, args.no_gdn,
                                   args.no_levers)
    args.log = str(args.log or (LOG_DIR / f"server-{args.label}-{args.port}.log"))
    args.scoreboard_path = Path(args.scoreboard)

    if args.dry_run:
        return dry_run(args)

    mode = "attach" if args.attach else "boot"
    base = base_url(args)
    boot_s = None
    booted = not args.attach
    try:
        if not args.attach:
            preboot_checks(args.label, args.port)
            check_tree_clean(args)
            boot_s = boot_server(args)
            log(f"booted and healthy in {boot_s:.1f}s ({base}); measuring")
        else:
            log(f"attach: checking {base}")
        ensure_healthy(base, timeout=15.0)
        model = served_model_name(base)
        if model is None:
            raise ProbeError(f"server at {base} does not answer /v1/models", code=2)
        log(f"served model: {model}")
        log_path = resolve_log(args, booted=not args.attach, port=args.port)
        prov = gather_provenance(base, log_path, booted=not args.attach)
        if args.attach and not explicit_label:
            args.label = label_from_env(prov.get("env_delta") or "")
        missing = strict_provenance_ok(prov)
        if missing and not args.no_strict:
            raise ProbeError(
                "provenance incomplete, run is not comparable: missing "
                + ", ".join(missing) + " (use --no-strict to override)")
        # notes/38 §11: batch-8 decode numerics gate = first measurement on a boot
        gate_res = None
        marker_path = gate_marker_path(log_path)
        marker = None
        if marker_path is not None and marker_path.exists():
            try:
                marker = C.read_json(marker_path)
            except (OSError, json.JSONDecodeError):
                marker = None
        if args.gate == "off":
            gate_res = {"status": "SKIPPED", "source": "flag", "reasons": []}
            log("WARNING: batch-8 decode numerics gate SKIPPED (--gate off); "
                "timing is only trustworthy if the boot was gated elsewhere")
        elif (args.gate == "auto" and not booted and marker
              and gate_marker_ok(marker, prov)):
            gate_res = {"status": "GREEN", "source": "boot-marker",
                        "gate_dir": marker.get("gate_dir"),
                        "gate_json": marker.get("gate_json"), "reasons": []}
            log(f"batch-8 numerics gate: GREEN (reused boot marker {marker_path})")
        else:
            gate_res = run_numerics_gate(base, model, args.label)
            if gate_res["status"] == "GREEN":
                write_gate_marker(log_path, prov, gate_res)
            else:
                if mode == "boot":
                    log("gate RED -> stopping server; no timing is trusted "
                        "on this boot (notes/38 §11)")
                    try:
                        subprocess.run(
                            ["bash", str(BENCH / "server_restart.sh"), "stop",
                             "--label", args.label, "--port", str(args.port)],
                            capture_output=True, text=True, timeout=180)
                    except (OSError, subprocess.SubprocessError) as exc:
                        log(f"WARNING: teardown after RED failed: {exc}")
                raise ProbeError(
                    "batch-8 decode numerics gate RED: "
                    + ("; ".join(gate_res.get("reasons") or [])
                       or gate_res.get("output_tail", "")[-400:])
                    + f" (gate dir {gate_res.get('gate_dir')})", code=7)
        measured = run_probe(base, model, warmup=not args.no_warmup)
    except ProbeError as exc:
        msg = str(exc).replace("\n", " | ")[:600]
        print(f"quick_probe ok=0 mode={mode} ERROR={msg}", flush=True)
        log(f"ERROR: {exc}")
        code = getattr(exc, "code", 4)
        if mode == "boot" and code == 2:
            code = 3
        return code
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - a probe failure must be one line
        msg = f"unexpected: {type(exc).__name__}: {exc}".replace("\n", " | ")[:600]
        print(f"quick_probe ok=0 mode={mode} ERROR={msg}", flush=True)
        log(f"ERROR: {msg}")
        return 4

    fields, cells = measured["fields"], measured["cells"]
    gate_label = gate_res.get("status", "?") if gate_res else "?"
    if gate_res and gate_res.get("source") == "boot-marker":
        gate_label = "GREEN(boot)"
    line = build_line(mode, True, prov, fields, boot_s, measured["probe_s"],
                      gate=gate_label)
    row = build_row(mode, True, prov, fields, boot_s, measured["probe_s"],
                    args.port, args.label, args.note, gate=gate_label)
    doc = {
        "tool": TOOL_VERSION, "utc": utc_iso(), "mode": mode,
        "base_url": base, "port": args.port, "label": args.label,
        "scoreboard_line": line, "csv_row": row,
        "fields": fields, "provenance": prov, "cells": cells,
        "gate": gate_res,
        "timings": {"boot_s": boot_s, "probe_s": measured["probe_s"]},
        "config": {"env": matrix_env(args.no_multivec, args.no_gdn,
                                     args.no_levers),
                   "extra_env": args.extra_env,
                   "flags": (TP_FLAGS + ("" if args.eager else " " + CG_FLAGS)
                             + (" " + args.extra_flags if args.extra_flags else "")),
                   "eager": args.eager, "frozen": FROZEN},
        "cmd": " ".join(sys.argv),
    }
    try:
        append_scoreboard(args.scoreboard_path, row)
        if not args.no_save:
            trace = save_run(doc, mode, Path(args.run_dir))
            log(f"trace: {trace}")
    except OSError as exc:
        log(f"WARNING: could not record results: {exc}")
    if args.json:
        print(json.dumps(doc, default=str), flush=True)
    else:
        print(line, flush=True)
    if args.check:
        return check_reference(fields, args.tol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
