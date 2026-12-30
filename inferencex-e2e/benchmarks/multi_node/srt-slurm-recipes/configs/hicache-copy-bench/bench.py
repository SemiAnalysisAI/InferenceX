#!/usr/bin/env python3
"""HiCache copy microbenchmark, no model: `direct` (engine image) against `direct_kernel`
(page_row.py and hicache_direct.py from sgl-project/sglang#56660, unchanged; the page_row
kernel source is the image's own). GLM-5.4 TP8 shapes: 79 KV layers of 36,864 B and
22 indexer layers of 8,448 B per 64-token page.

Prints one `RESULT {json}` line per case. Exit 1 if any copied byte differs."""
import importlib.util, json, os, random, statistics, sys, time, traceback
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE, KV_L, KV_B, IX_L, IX_B = 64, 79, 576, 22, 8448
PDEV, PHOST = 4096, 4800
SIZES = (64, 645, 1024, 3200)
ARMS = ("direct", "kernel16", "kernel1024")
REPS, WARM = 12, 2


def load_port():
    for name in ("page_row", "hicache_direct"):
        full = f"sglang.kernels.ops.kvcache.{name}"
        spec = importlib.util.spec_from_file_location(full, f"{HERE}/{name}.py")
        sys.modules[full] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return sys.modules["sglang.kernels.ops.kvcache.hicache_direct"]


def host_pool(shape, seed):
    n = 1
    for d in shape:
        n *= d
    raw = torch.empty(n + 65536, dtype=torch.uint8)
    off = -raw.data_ptr() % 65536
    t = raw[off:off + n].view(shape)
    t.fill_(seed)  # first touch on this process's NUMA node
    rc = int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), n, 0))
    assert rc == 0, rc
    return t


class Bench:
    def __init__(self, rank):
        self.rank, self.dev = rank, torch.device("cuda", rank)
        torch.cuda.set_device(rank)
        node = rank // 2
        cpus = {c for c in range(node * 72, node * 72 + 72)} & os.sched_getaffinity(0)
        if cpus:
            os.sched_setaffinity(0, cpus)
        hd = load_port()
        from sgl_kernel import kvcacheio
        self.io = kvcacheio
        g = torch.Generator(device=self.dev).manual_seed(rank)
        rnd = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, device=self.dev, generator=g)
        self.kv = [rnd(PDEV * PAGE, KV_B) for _ in range(KV_L)]
        self.ix = [rnd(PDEV, IX_B) for _ in range(IX_L)]
        self.hkv = host_pool((PHOST, KV_L, PAGE, KV_B), 1)
        self.hix = host_pool((PHOST, IX_L, IX_B), 2)
        self.k = {}
        for q in (16, 1024):
            hd._BLOCK_QUOTA = q
            mk = lambda n, h, d: hd.HiCacheDirectKernel(pool_name=n, unsupported=None, host_pool=h, device_layers=d, page_size=PAGE)
            self.k[q] = (hd, mk("kv", self.hkv, self.kv), mk("indexer", self.hix, self.ix))
        S = torch.cuda.Stream
        self.sched, self.fwd, self.index, self.d2h, self.h2d = S(), S(), S(), S(), S()
        self.a = torch.randn(6144, 6144, device=self.dev, dtype=torch.bfloat16)
        self.b = torch.randn_like(self.a)
        self.gemm_n = 1
        ms = self.gemm_ms(200)
        self.gemm_n = max(1, round(400 / (ms / 200)))

    def gemm(self, n):
        for _ in range(n):
            torch.mm(self.a, self.b, out=self.c)

    def gemm_ms(self, n):
        self.c = torch.empty_like(self.a)
        with torch.cuda.stream(self.fwd):
            self.gemm(5)
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); self.gemm(n); e.record()
        e.synchronize()
        return s.elapsed_time(e)

    def pages(self, n, seed):
        r = random.Random(seed)
        hp, dp = r.sample(range(PHOST), n), r.sample(range(PDEV), n)
        off = torch.arange(PAGE)
        tok = lambda p: (torch.tensor(p)[:, None] * PAGE + off).reshape(-1)
        with torch.cuda.stream(self.sched):
            dt = tok(dp).to(self.dev)
        self.sched.synchronize()
        return hp, dp, tok(hp), dt

    def submit(self, arm, load, ht, dt):
        """Same steps and streams as the controller and L2TransferEngine in the image."""
        stream = self.h2d if load else self.d2h
        with torch.cuda.stream(self.sched):  # HiCacheController.move_indices
            if arm == "direct":
                h, d = ht, dt.cpu()
            else:
                h, d = ht.pin_memory().to(self.dev, non_blocking=True), dt
            start = torch.cuda.Event(); start.record()
        with torch.cuda.stream(self.index):  # prepare_transfer_indices
            start.wait(self.index)
            if arm == "direct":
                kv = (h, d)
                ix = tuple(x.reshape(-1, PAGE)[:, 0] // PAGE for x in kv)
            else:
                hd, kk, ki = self.k[int(arm[6:])]
                hd._BLOCK_QUOTA = int(arm[6:])
                kv, ix = kk.page_ids(h, d), ki.page_ids(h, d)
            ready = torch.cuda.Event(); ready.record()
        with torch.cuda.stream(stream):
            ready.wait(stream)
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            if arm == "direct":
                if load:
                    for l in range(KV_L):
                        self.io.transfer_kv_per_layer_direct_pf_lf([self.hkv], [self.kv[l]], kv[0], kv[1], l, PAGE)
                        if l < IX_L:
                            self.io.transfer_kv_per_layer_direct_pf_lf([self.hix], [self.ix[l]], ix[0], ix[1], l, 1)
                else:
                    self.io.transfer_kv_all_layer_direct_lf_pf(self.kv, [self.hkv], kv[1], kv[0], PAGE)
                    self.io.transfer_kv_all_layer_direct_lf_pf(self.ix, [self.hix], ix[1], ix[0], 1)
            elif load:
                for l in range(KV_L):
                    kk.copy(*kv, load=True, host_layer=l)
                    if l < IX_L:
                        ki.copy(*ix, load=True, host_layer=l)
            else:
                kk.copy(*kv, load=False); ki.copy(*ix, load=False)
            e.record()
        return s, e, (h, d, kv, ix)

    def settle(self):
        torch.cuda.synchronize()

    def idle(self, arm, load, n, seed):
        _, _, ht, dt = self.pages(n, seed)
        self.settle(); t0 = time.perf_counter()
        s, e, keep = self.submit(arm, load, ht, dt)
        t1 = time.perf_counter(); e.synchronize(); t2 = time.perf_counter()
        return dict(submit_ms=(t1 - t0) * 1e3, end_ms=(t2 - t0) * 1e3, gpu_copy_ms=s.elapsed_time(e))

    def busy(self, arm, load, n, seed, fenced):
        """A 0.4 s GEMM loop stands in for the forward. fenced: the copy waits for it, as
        the write fence does. Otherwise both overlap, and the GEMM slowdown is the cost."""
        _, _, ht, dt = self.pages(n, seed)
        self.settle()
        with torch.cuda.stream(self.fwd):
            fs, fe = torch.cuda.Event(True), torch.cuda.Event(True)
            fs.record(); self.gemm(self.gemm_n); fe.record()
        if arm is None:
            fe.synchronize(); return dict(gemm_ms=fs.elapsed_time(fe))
        if fenced:
            (self.h2d if load else self.d2h).wait_stream(self.fwd)
        t0 = time.perf_counter()
        s, e, keep = self.submit(arm, load, ht, dt)
        t1 = time.perf_counter(); done = fe.query(); e.synchronize(); fe.synchronize()
        return dict(submit_ms=(t1 - t0) * 1e3, gemm_ms=fs.elapsed_time(fe), gemm_done_at_submit=float(done), gpu_copy_ms=s.elapsed_time(e))

    def check(self, arm, n, seed):
        hp, dp, ht, dt = self.pages(n, seed)
        ok = True
        hpt, dpt = torch.tensor(hp), torch.tensor(dp, device=self.dev)
        self.hkv.fill_(7); self.hix.fill_(7)
        _, e, keep = self.submit(arm, False, ht, dt); e.synchronize()
        for l in range(KV_L):
            ok &= torch.equal(self.hkv[hpt, l], self.kv[l].view(PDEV, PAGE, KV_B)[dpt].cpu())
        for l in range(IX_L):
            ok &= torch.equal(self.hix[hpt, l], self.ix[l][dpt].cpu())
        rest = torch.ones(PHOST, dtype=torch.bool); rest[hpt] = False
        ok &= bool((self.hkv[rest] == 7).all()) and bool((self.hix[rest] == 7).all())
        want = [t.clone() for t in self.kv], [t.clone() for t in self.ix]
        for t, p in [(t.view(PDEV, -1), dpt) for t in self.kv] + [(t, dpt) for t in self.ix]:
            t[p] = 0
        self.settle()
        _, e, keep = self.submit(arm, True, ht, dt); e.synchronize()
        ok &= all(torch.equal(x, y) for x, y in zip(self.kv + self.ix, want[0] + want[1]))
        return ok


def summary(rows):
    out = {}
    for k in rows[0]:
        v = sorted(r[k] for r in rows)
        out[k] = [round(x, 4) for x in (statistics.median(v), v[0], v[-1])]
    return out


def emit(rank, **kw):
    print("RESULT " + json.dumps(dict(rank=rank, **kw)), flush=True)


def cases(b, tag, sizes, modes, group):
    for n in sizes:
        for load in (False, True):
            for mode in modes:
                fn = {"idle": lambda a, s: b.idle(a, load, n, s),
                      "fenced": lambda a, s: b.busy(a, load, n, s, True),
                      "overlap": lambda a, s: b.busy(a, load, n, s, False)}[mode]
                rows = {a: [] for a in ARMS}
                for r in range(WARM + REPS):
                    for a in (ARMS if r % 2 else ARMS[::-1]):
                        if group:
                            dist.barrier()
                        x = fn(a, 1000 + r)
                        if r >= WARM:
                            rows[a].append(x)
                for a in ARMS:
                    emit(b.rank, phase=tag, pages=n, dir="h2d" if load else "d2h", mode=mode, arm=a, reps=REPS, median_min_max=summary(rows[a]))


def run(rank, world):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29555", GLOO_SOCKET_IFNAME="lo")
    dist.init_process_group("gloo", rank=rank, world_size=world)
    b = Bench(rank)
    good = True
    for n in SIZES:
        for a in ARMS:
            ok = b.check(a, n, 5 + n); good &= ok
            emit(rank, phase="bytes", pages=n, arm=a, equal=ok)
    dist.barrier()
    if rank == 0:
        emit(0, phase="env", gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
             gemm_alone_ms=summary([b.busy(None, False, 64, 1, False) for _ in range(8)]), gemm_n=b.gemm_n)
        cases(b, "one_gpu", SIZES, ("idle", "fenced", "overlap"), False)
    dist.barrier()
    cases(b, "four_gpus", (645, 3200), ("idle", "overlap"), True)
    dist.barrier()
    dist.destroy_process_group()
    if not good:
        raise SystemExit(1)


if __name__ == "__main__":
    t = time.time()
    try:
        mp.spawn(run, args=(torch.cuda.device_count(),), nprocs=torch.cuda.device_count())
        print(f"BENCH_DONE ok {time.time() - t:.0f}s", flush=True)
    except BaseException:
        traceback.print_exc()
        print(f"BENCH_DONE failed {time.time() - t:.0f}s", flush=True)
        sys.exit(1)
