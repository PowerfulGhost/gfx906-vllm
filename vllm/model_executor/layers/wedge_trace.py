"""Env-gated sync markers used to localise a GPU wedge (default OFF).

Set VLLM_GFX906_WEDGE_TRACE=1 to print a marker to stderr and then block on
torch.cuda.synchronize() at each instrumented point.  The last marker printed
names the sync that never returned, i.e. the launch window that contains the
kernel that wedged the ring.  This file is a diagnostic; nothing imports it
unless the model code calls wt().
"""
import os
import sys

import torch

ENABLED = os.getenv("VLLM_GFX906_WEDGE_TRACE", "0").lower() in {
    "1", "true", "yes", "on",
}
# Optional comma-separated tag substrings to leave async (no marker, no sync).
SKIP = tuple(
    t for t in os.getenv("VLLM_GFX906_WEDGE_TRACE_SKIP", "").split(",") if t
)


def wt(tag, device=None) -> None:
    if not ENABLED:
        return
    if SKIP and any(s in tag for s in SKIP):
        return
    try:
        dev = device if device is not None else torch.cuda.current_device()
        idx = dev.index if hasattr(dev, "index") else dev
    except Exception:
        idx = -1
    print(
        f"[WT] pid={os.getpid()} dev={idx} {tag}",
        file=sys.stderr,
        flush=True,
    )
    torch.cuda.synchronize(0 if idx == -1 else idx)
