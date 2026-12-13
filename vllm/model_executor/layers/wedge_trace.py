"""Env-gated sync markers used to localise a GPU wedge (default OFF).

Set VLLM_GFX906_WEDGE_TRACE=1 to print a marker to stderr and then block on
torch.cuda.synchronize() at each instrumented point.  The last marker printed
names the sync that never returned, i.e. the launch window that contains the
kernel that wedged the ring.  This file is a diagnostic; nothing imports it
unless the model code calls wt().

Each marker also reports `t` (monotonic clock), `host` (time since the previous
marker's synchronize returned, i.e. host-side work) and, on a second `[WS]` line,
`sync` (how long this marker's synchronize blocked, i.e. device-side work), so
the trace doubles as a per-layer segment profiler.
"""
import os
import sys
import time

import torch

ENABLED = os.getenv("VLLM_GFX906_WEDGE_TRACE", "0").lower() in {
    "1", "true", "yes", "on",
}
# Optional comma-separated tag substrings to leave async (no marker, no sync).
SKIP = tuple(
    t for t in os.getenv("VLLM_GFX906_WEDGE_TRACE_SKIP", "").split(",") if t
)

_last_sync_end = 0.0


def wt(tag, device=None) -> None:
    global _last_sync_end
    if not ENABLED:
        return
    if SKIP and any(s in tag for s in SKIP):
        return
    try:
        dev = device if device is not None else torch.cuda.current_device()
        idx = dev.index if hasattr(dev, "index") else dev
    except Exception:
        idx = -1
    t0 = time.monotonic()
    host_ms = 1000.0 * (t0 - _last_sync_end) if _last_sync_end else 0.0
    print(
        f"[WT] t={t0:.6f} host={host_ms:.2f}ms pid={os.getpid()} dev={idx} {tag}",
        file=sys.stderr,
        flush=True,
    )
    torch.cuda.synchronize(0 if idx == -1 else idx)
    _last_sync_end = time.monotonic()
    print(
        f"[WS] sync={1000.0 * (_last_sync_end - t0):.2f}ms pid={os.getpid()} "
        f"dev={idx} {tag}",
        file=sys.stderr,
        flush=True,
    )
