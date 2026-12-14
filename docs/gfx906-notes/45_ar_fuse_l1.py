#!/usr/bin/env python3
"""ar_fuse_l1.py -- 8-rank L1 for the AR-fusion question.

Measures on the real gfx906 RCCL TP group:
  A. eager per-call p50 for the decode payload sizes (5 KB c1, 10 KB, 20 KB c4,
     40 KB c8, 80 KB) and 10 MB;
  B. IN-GRAPH chain replay: 96 x 5 KB vs 48 x 10 KB (the literal "fuse 96->48"
     claim), 96 x 40 KB vs 48 x 80 KB (c8), 96 x 20 KB vs 48 x 40 KB (c4);
  C. correctness of the graph chain against the exact fp16 sum (8 ranks).

Usage (inside infra/drun.sh --gpus all):
  /opt/venv/bin/python scratch/ar_fuse_l1.py --out /tmp/pd/ar_fuse_l1.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics

import torch
import torch.distributed as dist


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _eager(pg, nbytes: int, reps: int = 120) -> dict:
    n = nbytes // 2
    x = torch.ones(n, dtype=torch.float16, device="cuda")
    for _ in range(10):
        dist.all_reduce(x, group=pg)
    torch.cuda.synchronize()
    its = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        dist.all_reduce(x, group=pg)
        e1.record()
        e1.synchronize()
        its.append(e0.elapsed_time(e1) * 1e3)
    its.sort()
    return {
        "bytes": nbytes,
        "median_us": round(statistics.median(its), 2),
        "p10_us": round(its[len(its) // 10], 2),
        "p90_us": round(its[9 * len(its) // 10], 2),
    }


def _graph_chain(pg, rank: int, world: int, nbytes: int, count: int, reps: int = 15) -> dict:
    """Capture a graph with `count` back-to-back in-place ARs of `nbytes` each."""
    n = nbytes // 2
    src = torch.full((n,), float(rank + 1), dtype=torch.float16, device="cuda")
    bufs = [src.clone() for _ in range(count)]
    expected = sum(range(1, world + 1))

    def run():
        for b in bufs:
            dist.all_reduce(b, group=pg)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run()
        torch.cuda.synchronize()
    # reset buffers after warmup (they are the capture inputs)
    for b in bufs:
        b.fill_(float(rank + 1))
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    # correctness after one replay
    g.replay()
    torch.cuda.synchronize()
    err = max(float((b.float() - expected).abs().max().item()) for b in bufs)
    # replay timing
    its = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        its.append(e0.elapsed_time(e1))
    its.sort()
    med = statistics.median(its)
    return {
        "bytes": nbytes,
        "count": count,
        "total_ms_median": round(med, 3),
        "per_ar_us": round(med * 1e3 / count, 2),
        "max_abs_err": err,
        "exp_sum": float(expected),
    }


def _worker(idx: int, world: int, out_path: str) -> None:
    torch.cuda.set_device(idx)
    dist.init_process_group("nccl", init_method="env://", rank=idx, world_size=world)
    try:
        pg = dist.new_group(ranks=list(range(world)), backend="nccl")
        res = {"world": world, "rank": idx}
        res["env"] = {k: v for k, v in os.environ.items() if k.startswith(("NCCL_", "RCCL_"))}
        sizes = [5120, 10240, 20480, 40960, 81920, 163840, 327680, 10485760]
        res["eager"] = [_eager(pg, b) for b in sizes]
        chains = [
            (5120, 96),
            (10240, 48),
            (20480, 96),
            (40960, 48),
            (40960, 96),
            (81920, 48),
        ]
        res["graph"] = []
        for nbytes, count in chains:
            r = _graph_chain(pg, idx, world, nbytes, count)
            r["label"] = f"{count}x{nbytes // 1024}KB"
            res["graph"].append(r)
            if idx == 0:
                print(f"[ar-fuse] graph {r['label']:>10}: total {r['total_ms_median']:6.2f} ms  "
                      f"per-AR {r['per_ar_us']:6.1f} us  err={r['max_abs_err']:.1f}", flush=True)
        if idx == 0:
            for r in res["eager"]:
                print(f"[ar-fuse] eager {r['bytes']:>9d} B: med {r['median_us']:7.1f} us "
                      f"p10 {r['p10_us']:.1f} p90 {r['p90_us']:.1f}", flush=True)
            with open(out_path, "w") as fh:
                json.dump(res, fh, indent=2)
            print(f"[ar-fuse] wrote {out_path}", flush=True)
    finally:
        try:
            dist.barrier()
        except Exception:
            pass
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/pd/ar_fuse_l1.json")
    ap.add_argument("--world", type=int, default=8)
    a = ap.parse_args()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_free_port()))
    torch.multiprocessing.spawn(_worker, args=(a.world, a.out), nprocs=a.world)


if __name__ == "__main__":
    main()
