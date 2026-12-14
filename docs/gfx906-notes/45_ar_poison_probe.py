import os, socket, statistics, time, torch, torch.distributed as dist
def _port():
    s=socket.socket(); s.bind(("127.0.0.1",0)); p=s.getsockname()[1]; s.close(); return p
def t(fn, reps=12):
    ev=[(torch.cuda.Event(True),torch.cuda.Event(True)) for _ in range(reps)]
    for _ in range(2): fn()
    torch.cuda.synchronize()
    for a,b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize()
    return sorted(a.elapsed_time(b)*1e3 for a,b in ev)[reps//2]
def w(i):
    torch.cuda.set_device(i); dist.init_process_group("nccl", init_method="env://", rank=i, world_size=8)
    pg=dist.new_group(ranks=list(range(8)), backend="nccl"); cpu=dist.new_group(ranks=list(range(8)), backend="gloo")
    x=torch.randn(2560, dtype=torch.float16, device="cuda")
    def rccl():
        o=x.clone(); dist.all_reduce(o, group=pg)
    r0=t(rccl)
    if i==0: print(f"pre-import RCCL p50 {r0:.1f} us", flush=True)
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    r1=t(rccl)
    if i==0: print(f"post-import RCCL p50 {r1:.1f} us", flush=True)
    ca=CustomAllreduce(group=cpu, device=torch.device("cuda", i))
    r2=t(rccl)
    if i==0: print(f"post-CA RCCL p50 {r2:.1f} us  ca.disabled={ca.disabled} push={getattr(ca,'_push_multi_rank',None)}", flush=True)
    if i==0:
        import subprocess
        print("threads:", len(os.listdir(f"/proc/{os.getpid()}/task")), flush=True)
    dist.barrier()
    if i==0: print("DONE", flush=True)
    dist.destroy_process_group()
if __name__=="__main__":
    os.environ.setdefault("MASTER_ADDR","127.0.0.1"); os.environ.setdefault("MASTER_PORT",str(_port()))
    torch.multiprocessing.spawn(w, args=(), nprocs=8)
