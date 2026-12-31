#!/usr/bin/env bash
# Sizing test for a two-node hierarchical all-reduce on this H100 pair. Three arms, BF16 on
# the wire, every rank aligned before each timed call:
#   C  today's 16-rank NCCL all-reduce at 288 KiB, the engine's per-layer call
#   A  vLLM's custom symmetric-memory all-reduce at 8 ranks inside one node, 288 KiB and 36 KiB
#   B  the design: reduce-scatter in-node, swap 1/8 of the data across the node boundary,
#      all-gather in-node, measured as its three legs plus one chained pass
# Never fails the job; writes /logs/bench and ends the job itself so the logs are staged.
set +u
set +e
mkdir -p /logs/bench 2>/dev/null
LOG="/logs/bench/ar-hier-setup-$$.log"
if ( : >"${LOG}" ) 2>/dev/null; then
  exec > >(tee -a "${LOG}") 2>&1
else
  LOG="/tmp/ar-hier-setup-$$.log"
  echo "bench: /logs/bench is not writable, logging to ${LOG} and the service log only"
fi
set -x

# The setup script does not inherit the image's LD_LIBRARY_PATH, so NCCL cannot find the
# libfabric net plugin by itself and silently falls back to sockets: the first attempt measured
# 736 us per 288 KiB all-reduce that way against 106 us in the engine. Find the plugin and put
# its directory on the search path before torchrun starts.
echo "== nccl net plugins on disk"
find / -xdev -name 'libnccl-net.so*' 2>/dev/null | head -5
ldconfig -p 2>/dev/null | grep -i "nccl-net" | head -5
PLUGIN=$(find / -xdev -name 'libnccl-net.so*' 2>/dev/null | head -1)
if [ -n "${PLUGIN}" ]; then
  PLUGIN_DIR=$(dirname "${PLUGIN}")
  export LD_LIBRARY_PATH="${PLUGIN_DIR}:${LD_LIBRARY_PATH}"
  export FI_PROVIDER=efa
  export NCCL_NET=Libfabric
  export NCCL_IB_DISABLE=1
  export AR_NET_PLUGIN="${PLUGIN}"
  echo "bench: net plugin ${PLUGIN}, using Libfabric over EFA"
else
  echo "bench: no libnccl-net plugin found, NCCL will fall back to sockets and the numbers will not compare"
fi
export NCCL_CUMEM_ENABLE=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,TUNING,ENV

echo "== env"
env | grep -E '^(HEAD_NODE_IP|SLURM_|FI_|NCCL_|VLLM_NCCL_|LD_LIBRARY_PATH)=' | sort
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | head -8
python3 -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__)" 2>&1

master="${HEAD_NODE_IP:-}"
if [ -z "${master}" ]; then
  echo "bench: HEAD_NODE_IP is unset, skipping"
  exit 0
fi
if ! command -v torchrun >/dev/null 2>&1; then
  echo "bench: torchrun is missing, skipping"
  exit 0
fi

cat > /tmp/h100_ar_hier.py <<'PY'
"""Size a two-node hierarchical all-reduce against today's NCCL tree call.

Arms, all bf16, all with a dist.barrier() in front of every timed call so the ranks start
together:
  c_nccl16_288k   what the engine pays per layer today: one 16-rank NCCL all-reduce
  a_custom8_288k  vLLM's custom symmetric-memory all-reduce, 8 ranks inside one node
  a_custom8_36k   the same at the hierarchical design's in-node leg size
  b_hop_36k       the cross-node swap, 8 pairs at once, 36 KiB per pair
  b_hop_288k      the same at full size, for comparison
  b_chain         in-node leg, hop, in-node leg, back to back
Each arm is timed eager with a barrier per call, and from a captured CUDA graph where the
operation can be captured. The graph number is the one that compares with a kernel duration
in the step profile.
"""
import inspect
import json
import os
import socket
import statistics
import traceback

import torch
import torch.distributed as dist

ROWS, HIDDEN = 18, 8192
ELEMS = {288: ROWS * HIDDEN, 36: ROWS * HIDDEN // 8}
ITERS = int(os.environ.get("AR_ITERS", "100"))
WARM = 20
OUT = {}


def rec(key, value):
    OUT[key] = value


def safe(fn, key):
    try:
        fn()
    except Exception:
        rec(key + "_error", traceback.format_exc(limit=4)[-1400:])


def summarize(times):
    times = sorted(times)
    if not times:
        return {}
    pick = lambda q: round(times[int(q * (len(times) - 1))], 1)  # noqa: E731
    return {
        "n": len(times),
        "median_us": round(statistics.median(times), 1),
        "p10_us": pick(0.10),
        "p90_us": pick(0.90),
        "min_us": round(times[0], 1),
        "max_us": round(times[-1], 1),
    }


def aligned(fn, iters=ITERS, warm=WARM):
    """Barrier, one call, one event pair. Every rank enters the call from the same line."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        dist.barrier()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    dist.barrier()
    return summarize(times)


def in_graph(fn, inner=10, outer=10, warm=3):
    """Amortised per-call cost with no CPU submission inside the timed loop."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):
            fn()
    torch.cuda.synchronize()
    for _ in range(warm):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(outer):
        dist.barrier()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / inner)
    dist.barrier()
    out = summarize(times)
    out["inner_per_graph"] = inner
    return out


def build_custom(group, device):
    """vLLM's custom all-reduce, built the way the engine builds it."""
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    rec("custom_file", inspect.getsourcefile(CustomAllreduce))
    rec("custom_signature", str(inspect.signature(CustomAllreduce.__init__)))
    errors = []
    for name, build in (
        ("group_kw", lambda: CustomAllreduce(group=group, device=device)),
        ("positional", lambda: CustomAllreduce(group, device)),
        ("with_max_size", lambda: CustomAllreduce(group=group, device=device,
                                                 max_size=8 * 1024 * 1024)),
    ):
        try:
            comm = build()
            rec("custom_built_by", name)
            rec("custom_build_errors", errors)
            return comm
        except Exception:
            errors.append(name + ": " + traceback.format_exc(limit=2).splitlines()[-1][:220])
    rec("custom_build_errors", errors)
    return None


def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    host = socket.gethostname()

    rec("host", host)
    rec("rank", rank)
    rec("world", world)
    rec("device", torch.cuda.get_device_name(0))
    rec("torch", torch.__version__)
    rec("torch_cuda", torch.version.cuda)
    try:
        rec("torch_nccl", ".".join(str(v) for v in torch.cuda.nccl.version()))
    except Exception:
        rec("torch_nccl", None)
    rec("env", {k: v for k, v in os.environ.items()
                if k.startswith(("NCCL_", "FI_", "VLLM_NCCL", "LD_LIBRARY_PATH"))})
    rec("net_plugin", os.environ.get("AR_NET_PLUGIN"))
    try:
        import subprocess

        rec("clocks", subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[:1])
    except Exception:
        rec("clocks", None)

    # Node grouping by hostname. The two nodes are the two NVLink domains, and the design's
    # in-node legs have to run inside one of them.
    hosts = [None] * world
    dist.all_gather_object(hosts, host)
    rec("hosts", hosts)
    groups = {}
    for name in sorted(set(hosts)):
        groups[name] = dist.new_group([i for i, h in enumerate(hosts) if h == name],
                                      backend="gloo")
    my_group = groups[host]
    my_ranks = [i for i, h in enumerate(hosts) if h == host]
    other_ranks = [i for i, h in enumerate(hosts) if h != host]
    pos = my_ranks.index(rank)
    peer = other_ranks[pos] if pos < len(other_ranks) else other_ranks[0]
    rec("my_group_ranks", my_ranks)
    rec("peer", peer)

    big = torch.zeros(ELEMS[288], dtype=torch.bfloat16, device="cuda")
    small = torch.zeros(ELEMS[36], dtype=torch.bfloat16, device="cuda")
    rec("bytes", {k: v * 2 for k, v in ELEMS.items()})

    comm = None
    try:
        comm = build_custom(my_group, device)
        if comm is not None:
            rec("custom_disabled", bool(getattr(comm, "disabled", True)))
            rec("custom_attrs", {k: str(v)[:120] for k, v in vars(comm).items()})
    except Exception:
        rec("custom_build_error", traceback.format_exc(limit=4)[-1200:])
    usable = comm is not None and not getattr(comm, "disabled", True)

    arms = {}

    def arm(name, fn_eager, fn_graph=None, iters=ITERS):
        entry = {}
        safe(lambda: entry.update(aligned(fn_eager, iters=iters)), name + "_aligned")
        if fn_graph is not None:
            safe(lambda: entry.update({"graph": in_graph(fn_graph)}), name + "_graph")
        arms[name] = entry
        rec("arms", arms)

    # C: what the engine pays per layer today.
    arm("c_nccl16_288k", lambda: dist.all_reduce(big), lambda: dist.all_reduce(big))
    # A: the custom kernel inside one node.
    if usable:
        arm("a_custom8_288k", lambda: comm.all_reduce(big), lambda: comm.all_reduce(big))
        arm("a_custom8_36k", lambda: comm.all_reduce(small), lambda: comm.all_reduce(small))

    # B: the cross-node swap as the design would use it, eight pairs at once.
    out36 = torch.zeros(ELEMS[36], dtype=torch.bfloat16, device="cuda")
    out288 = torch.zeros(ELEMS[288], dtype=torch.bfloat16, device="cuda")

    def hop(buf, out):
        reqs = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, buf, peer),
            dist.P2POp(dist.irecv, out, peer),
        ])
        for req in reqs:
            req.wait()

    arm("b_hop_36k", lambda: hop(small, out36))
    arm("b_hop_288k", lambda: hop(big, out288))

    if usable:
        def chain():
            comm.all_reduce(small)
            hop(small, out36)
            comm.all_reduce(small)

        arm("b_chain", chain, iters=max(20, ITERS // 2))

    # The bracket: best case is b_chain (36 KiB in-node legs), worst case is two full-size
    # in-node all-reduces plus the 36 KiB hop, since a reduce-scatter plus all-gather of 288 KiB
    # moves roughly eight times the bytes of a 36 KiB all-reduce inside the node.
    def med(arm_name, key="median_us"):
        return arms.get(arm_name, {}).get(key)

    best = med("b_chain")
    worst = None
    a288, hop36 = med("a_custom8_288k"), med("b_hop_36k")
    if isinstance(a288, (int, float)) and isinstance(hop36, (int, float)):
        worst = round(2 * a288 + hop36, 1)
    rec("bracket_us", {
        "best_case_b_chain": best,
        "worst_case_2xa_custom8_288k_plus_hop36k": worst,
        "today_c_nccl16_288k": med("c_nccl16_288k"),
        "today_c_nccl16_288k_graph": arms.get("c_nccl16_288k", {}).get("graph", {}).get("median_us"),
    })

    # Rank spread on the arm that matters, so imbalance is measured rather than inferred.
    medians = [None] * world
    dist.all_gather_object(medians, arms.get("c_nccl16_288k", {}).get("median_us"))
    rec("c_median_by_rank", medians)
    got = [m for m in medians if isinstance(m, (int, float))]
    if got:
        rec("c_spread", {"min": min(got), "max": max(got),
                         "med": round(statistics.median(got), 1)})

    path = "/logs/bench/ar-hier-r%d.json" % rank
    with open(path, "w") as handle:
        json.dump(OUT, handle, indent=1, sort_keys=True)
    print("AR_HIER r%d %s" % (rank, json.dumps(OUT, sort_keys=True)), flush=True)
    dist.barrier()
    dist.destroy_process_group()


try:
    main()
except Exception:
    print("AR_HIER_FATAL " + traceback.format_exc(limit=8), flush=True)
PY

timeout 900 torchrun --nnodes=2 --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-id="h100arhier-${SLURM_JOB_ID:-0}" \
  --rdzv-endpoint="${master}:29523" --max-restarts=0 /tmp/h100_ar_hier.py \
  2>&1 | tee "/logs/bench/ar-hier-torchrun.log"
echo "bench: torchrun exit ${PIPESTATUS[0]}"
grep -aE 'NCCL INFO (Using|Connected|Channel|Tuning|TUNING|via|NET|NVLS|Ring|Tree)|NET/(Socket|IB|Libfabric)|TUNER|LL128|Simple|proxy|Proxy|GIN' \
  "/logs/bench/ar-hier-torchrun.log" > "/logs/bench/ar-hier-nccl.log" 2>/dev/null
echo "bench: nccl summary lines $(wc -l < "/logs/bench/ar-hier-nccl.log")"
echo "bench: lines mentioning proxy: $(grep -ac proxy "/logs/bench/ar-hier-torchrun.log")"
ls -l /logs/bench/ 2>&1 | head -30

# Wait for all 16 rank records before ending the job, then end it on purpose (exit 42) so the
# launcher stages the logs. A job that has to be cancelled loses them.
count=$(ls /logs/bench/ar-hier-r*.json 2>/dev/null | wc -l)
deadline=$(( $(date +%s) + 420 ))
while [ "${count:-0}" -lt 16 ] && [ "$(date +%s)" -lt "${deadline}" ]; do
  sleep 15
  count=$(ls /logs/bench/ar-hier-r*.json 2>/dev/null | wc -l)
done
echo "bench: ${count:-0} rank record(s) present; ending the job deliberately (exit 42)"
sync
set +e
exit 42
