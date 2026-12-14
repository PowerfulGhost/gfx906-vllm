#!/usr/bin/env python3
"""ar_push_l1b.py -- 8-rank in-graph L1: push-8 vs RCCL (fixed harness).

Why "b": in a standalone process, importing vllm AFTER init_process_group
poisons the already-created RCCL group (measured 2026-12-15 00:43: 5 KB AR
87.5 us pre-import -> 1.48 s post-import; push 242 ms).  The engine imports
vllm before creating the process group, so it is unaffected; this harness does
the same (vllm import at module top, before spawn/PG init).

Run after the build that carries the push-8 kernel, with
VLLM_GFX906_CUSTOM_AR_PUSH=1 and amdsmi on PYTHONPATH (or import vllm first):
  ./infra/drun.sh --gpus 0,1,2,3,4,5,6,7 --env VLLM_GFX906_CUSTOM_AR_PUSH=1 \
    --env PYTHONPATH=$PWD/gfx906-vllm:/opt/rocm/share/amd_smi -- \
    /opt/venv/bin/python scratch/ar_push_l1b.py --out /tmp/pd/ar_push_l1b.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import time

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.custom_all_reduce import (
    CustomAllreduce,
    _CAR_PUSH_MULTI_RANK,
)

SIZES = [5120, 40960]
CHAINS = [(5120, 96), (10240, 48), (40960, 96), (81920, 48)]


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _inputs(n: int, rank: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed + rank * 7919)
    return torch.randn(n, generator=g, dtype=torch.float16, device="cuda")


def _refs(x, pg, world):
    xs = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(xs, x, group=pg)
    ref = sum(t.float() for t in xs)
    acc = xs[0].float()
    for t in xs[1:]:
        acc = acc + t.float()
    return ref, acc.to(torch.float16)


def _agree(x, pg, world):
    xs = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(xs, x, group=pg)
    return all(torch.equal(xs[0], t) for t in xs[1:])


def _err(x, ref):
    return float((x.float() - ref).abs().max().item())


def _eager(pg, ca, rank, world, nbytes, reps=12):
    n = nbytes // 2
    x = _inputs(n, rank, seed=nbytes)
    ref, ref_order = _refs(x, pg, world)

    def rccl():
        o = x.clone()
        dist.all_reduce(o, group=pg)
        return o

    def push():
        return ca.custom_all_reduce(x)

    for _ in range(3):
        rccl()
        push()
    torch.cuda.synchronize()
    res = {}
    for name, fn in (("rccl", rccl), ("push", push)):
        ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(reps)]
        for a, b in ev:
            a.record()
            fn()
            b.record()
        torch.cuda.synchronize()
        res[name + "_us"] = round(statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev), 1)
    out_r, out_c = rccl(), push()
    torch.cuda.synchronize()
    res.update({
        "bytes": nbytes,
        "rccl_vs_ref": _err(out_r, ref), "push_vs_ref": _err(out_c, ref),
        "push_vs_rccl": _err(out_c, out_r),
        "push_vs_rccl_ndiff": int((out_c != out_r).sum().item()),
        "push_order_exact": bool(torch.equal(out_c, ref_order)),
        "rccl_order_exact": bool(torch.equal(out_r, ref_order)),
        "push_rank_agree": _agree(out_c, pg, world),
        "rccl_rank_agree": _agree(out_r, pg, world),
    })
    if rank == 0:
        print(f"[l1b] eager {nbytes:>6} B: rccl {res['rccl_us']:6.1f} us  push {res['push_us']:6.1f} us  "
              f"push-vs-ref {res['push_vs_ref']:.4g}  push-vs-rccl {res['push_vs_rccl']:.4g} "
              f"({res['push_vs_rccl_ndiff']} elems)  order-exact push={res['push_order_exact']} "
              f"rccl={res['rccl_order_exact']}  agree push={res['push_rank_agree']} "
              f"rccl={res['rccl_rank_agree']}", flush=True)
    return res


def _graph_rccl(pg, rank, world, nbytes, count, reps=6):
    n = nbytes // 2
    srcs = [_inputs(n, rank, seed=nbytes + 17 * i) for i in range(count)]
    bufs = [s.clone() for s in srcs]
    refs = [_refs(s, pg, world) for s in srcs]

    def run():
        for b in bufs:
            dist.all_reduce(b, group=pg)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    for b, src in zip(bufs, srcs):
        b.copy_(src)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    g.replay()
    torch.cuda.synchronize()
    err = max(_err(b, r[0]) for b, r in zip(bufs, refs))
    ox = all(torch.equal(b, r[1]) for b, r in zip(bufs, refs))
    ag = all(_agree(b, pg, world) for b in bufs[:4])
    its = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        its.append(a.elapsed_time(b))
    return {"bytes": nbytes, "count": count, "total_ms": round(statistics.median(its), 3),
            "per_ar_us": round(statistics.median(its) * 1e3 / count, 1),
            "err": err, "ordexact": ox, "agree": ag}


def _graph_push(ca, pg, rank, world, nbytes, count, reps=6):
    n = nbytes // 2
    srcs = [_inputs(n, rank, seed=nbytes + 17 * i) for i in range(count)]
    refs = [_refs(s, pg, world) for s in srcs]
    torch.cuda.synchronize()
    dist.barrier(group=pg)
    outs = []
    g = torch.cuda.CUDAGraph()
    with ca.capture():
        with torch.cuda.graph(g):
            for src in srcs:
                outs.append(ca.custom_all_reduce(src))
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    err = max(_err(o, r[0]) for o, r in zip(outs, refs))
    ox = all(torch.equal(o, r[1]) for o, r in zip(outs, refs))
    ag = all(_agree(o, pg, world) for o in outs[:4])
    snap = [o.clone() for o in outs]
    its = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        its.append(a.elapsed_time(b))
    det = all(torch.equal(x, y) for x, y in zip(snap, outs))
    return {"bytes": nbytes, "count": count, "total_ms": round(statistics.median(its), 3),
            "per_ar_us": round(statistics.median(its) * 1e3 / count, 1),
            "err": err, "ordexact": ox, "agree": ag, "det": det}


def _worker(idx, world, out_path):
    torch.cuda.set_device(idx)
    dist.init_process_group("nccl", init_method="env://", rank=idx, world_size=world)
    try:
        pg = dist.new_group(ranks=list(range(world)), backend="nccl")
        cpu_pg = dist.new_group(ranks=list(range(world)), backend="gloo")
        ca = CustomAllreduce(group=cpu_pg, device=torch.device("cuda", idx))
        info = {"world": world, "disabled": bool(ca.disabled),
                "push_multi_rank": bool(getattr(ca, "_push_multi_rank", False)),
                "fully_connected": bool(getattr(ca, "fully_connected", None)),
                "flag": bool(_CAR_PUSH_MULTI_RANK)}
        if idx == 0:
            print(f"[l1b] ca info: {info}", flush=True)
        assert not ca.disabled and info["push_multi_rank"], "custom AR not active"
        res = {"info": info,
               "env": {k: v for k, v in os.environ.items()
                       if k.startswith(("VLLM_GFX906_CUSTOM", "NCCL_", "RCCL_"))}}
        res["eager"] = [_eager(pg, ca, idx, world, b) for b in SIZES]
        res["graph_rccl"], res["graph_push"] = [], []
        for nbytes, count in CHAINS:
            r = _graph_rccl(pg, idx, world, nbytes, count)
            p = _graph_push(ca, pg, idx, world, nbytes, count)
            r["label"] = p["label"] = f"{count}x{nbytes // 1024}KB"
            res["graph_rccl"].append(r)
            res["graph_push"].append(p)
            if idx == 0:
                print(f"[l1b] graph {r['label']:>10}: RCCL {r['total_ms']:5.2f} ms "
                      f"({r['per_ar_us']:5.1f} us/AR; err {r['err']:.3g}, ordexact {r['ordexact']}, "
                      f"agree {r['agree']})  |  PUSH {p['total_ms']:5.2f} ms "
                      f"({p['per_ar_us']:5.1f} us/AR; err {p['err']:.3g}, ordexact {p['ordexact']}, "
                      f"agree {p['agree']}, det {p['det']})", flush=True)
        if idx == 0:
            with open(out_path, "w") as fh:
                json.dump(res, fh, indent=2)
            print(f"[l1b] wrote {out_path}", flush=True)
    finally:
        try:
            dist.barrier()
        except Exception:
            pass
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/pd/ar_push_l1b.json")
    a = ap.parse_args()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_port()))
    torch.multiprocessing.spawn(_worker, args=(8, a.out), nprocs=8)


if __name__ == "__main__":
    main()
