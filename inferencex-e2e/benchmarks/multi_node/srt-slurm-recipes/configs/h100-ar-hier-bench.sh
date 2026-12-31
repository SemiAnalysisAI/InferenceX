#!/usr/bin/env bash
# Size a two-node hierarchical all-reduce against the 16-rank NCCL call the engine makes
# today, for Ergo on H100 at TP16. Every arm is bf16 on the wire, and every timed call is
# entered right after a barrier so the two nodes start together.
#
# Three phases, each its own torchrun, so a fault in one costs only that phase:
#   safe    c_nccl16_288k (what the engine pays), a_nccl8_288k (in-node reference),
#           b_hop_36k and b_hop_288k (the cross-node swap as the design uses it)
#   custom  vLLM's custom shared-memory all-reduce at 288 KiB and 36 KiB, eager
#   chain   in-node leg, hop, in-node leg, back to back, on both in-node legs
# The last two are the two ends of the bracket: chain is the best case, and two 288 KiB
# in-node all-reduces plus the 36 KiB hop is the worst case.
#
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

# The image ships aws-ofi-nccl and libfabric; the setup shell does not inherit the image's
# LD_LIBRARY_PATH, so NCCL has to be told where the plugin is or it silently falls back to
# sockets, which costs about seven times the latency of the transport the engine really uses.
PLUGIN=$(ldconfig -p 2>/dev/null | awk '/libnccl-net/{print $NF; exit}')
if [ -z "${PLUGIN}" ]; then
  PLUGIN=$(find /opt /usr/local /usr/lib -maxdepth 6 -name 'libnccl-net*so' 2>/dev/null | head -1)
fi
PLUGIN_DIR=$(dirname "${PLUGIN}" 2>/dev/null)
echo "bench: net plugin ${PLUGIN:-none} in ${PLUGIN_DIR:-none}"
# NCCL asks dlopen for the plain name libnccl-net.so and the image only carries the
# provider-suffixed file, so give it that exact name in a directory of our own. Without this
# NCCL_NET=Libfabric makes initialization fail outright, and without NCCL_NET it quietly
# falls back to sockets, which costs about seven times the latency of the real transport.
NETDIR=""
if [ -n "${PLUGIN_DIR}" ] && [ -d "${PLUGIN_DIR}" ]; then
  NETDIR=$(mktemp -d)
  if [ -e "${PLUGIN_DIR}/libnccl-net.so" ]; then
    ln -sf "${PLUGIN_DIR}/libnccl-net.so" "${NETDIR}/libnccl-net.so"
  else
    ln -sf "${PLUGIN}" "${NETDIR}/libnccl-net.so"
  fi
  ls -l "${NETDIR}"
fi
if [ -e "${NETDIR}/libnccl-net.so" ]; then
  export LD_LIBRARY_PATH="${NETDIR}:${PLUGIN_DIR}:/opt/amazon/efa/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"
  export NCCL_NET=Libfabric
  export FI_PROVIDER=efa
  export NCCL_IB_DISABLE=1
  export AR_NET_PLUGIN="${NETDIR}/libnccl-net.so"
  echo "bench: using Libfabric over EFA, plugin staged at ${NETDIR}"
  LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" ldd "${NETDIR}/libnccl-net.so" 2>&1 | grep -i "not found" \
    && echo "bench: plugin has unresolved libraries" || echo "bench: plugin resolves"
else
  unset NCCL_NET
  echo "bench: no net plugin found, NCCL will fall back to sockets and the hop cannot compare"
fi
export NCCL_DEBUG=WARN
export NCCL_DEBUG_SUBSYS=INIT,NET

echo "== env"
env | grep -E '^(HEAD_NODE_IP|SLURM_JOB_ID|FI_|NCCL_|VLLM_NCCL_|LD_LIBRARY_PATH)=' | sort
ls /opt/amazon/ofi-nccl/lib 2>&1 | head -10

cat > /tmp/h100_ar_hier.py <<'PY'
"""Size a two-node hierarchical all-reduce against today's 16-rank NCCL call.

Phase is argv[1]. Records go to /logs/bench/ar-hier-r<rank>-<phase>.json after every call so a
fault later in the phase still leaves what was measured.
"""
import inspect
import json
import os
import socket
import statistics
import sys
import traceback

import torch
import torch.distributed as dist

PHASE = sys.argv[1] if len(sys.argv) > 1 else "safe"
ROWS, HIDDEN = 18, 8192
ELEMS = {288: ROWS * HIDDEN, 36: ROWS * HIDDEN // 8}
ITERS = int(os.environ.get("AR_ITERS", "20"))
WARM = 5
OUT = {"phase": PHASE}
RANK = None


def rec(key, value):
    OUT[key] = value
    if RANK is None:
        return
    path = "/logs/bench/ar-hier-r%d-%s.json" % (RANK, PHASE)
    try:
        with open(path + ".tmp", "w") as handle:
            json.dump(OUT, handle, indent=1, sort_keys=True)
        os.replace(path + ".tmp", path)
    except Exception:
        pass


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
    rec("aligned_step", "warm")
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    rec("aligned_step", "warm_barrier")
    dist.barrier()
    torch.cuda.synchronize()
    rec("aligned_step", "loop")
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


def back_to_back(fn, iters=ITERS, warm=WARM):
    """No cross-rank barrier: issue the call iters times, time the whole run, divide.

    The engine issues these back to back inside a graph, so this is the closest eager
    analogue, and unlike a barrier-per-call loop it cannot deadlock a rank.
    """
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    dist.barrier()
    return {"median_us": round(start.elapsed_time(end) * 1e3 / iters, 1),
            "n": iters, "mode": "back_to_back"}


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


def both(fn, iters=ITERS):
    """Back-to-back first, then with a barrier per call, so a barrier hang costs only the second."""
    out = {}
    rec("aligned_step", "back_to_back")
    out["back_to_back"] = back_to_back(fn, iters=iters)
    rec("aligned_step", "aligned_start")
    out["aligned"] = aligned(fn, iters=iters)
    rec("aligned_step", "done")
    return out


def build_custom(group, device):
    """vLLM's custom all-reduce, built the way the engine builds it: the group's CPU group."""
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    rec("custom_file", inspect.getsourcefile(CustomAllreduce))
    rec("custom_signature", str(inspect.signature(CustomAllreduce.__init__)))
    try:
        comm = CustomAllreduce(group=group, device=device)
    except Exception:
        rec("custom_build_error", traceback.format_exc(limit=3)[-1200:])
        return None
    rec("custom_disabled", bool(getattr(comm, "disabled", True)))
    rec("custom_rank", getattr(comm, "rank", None))
    rec("custom_world", getattr(comm, "world_size", None))
    rec("custom_max_size", getattr(comm, "max_size", None))
    rec("custom_fully_connected", bool(getattr(comm, "fully_connected", False)))
    rec("custom_mnnvl_only", bool(getattr(comm, "mnnvl_only", False)))
    return comm


def main():
    global RANK
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    RANK = rank
    world = dist.get_world_size()
    host = socket.gethostname()

    rec("host", host)
    rec("rank", rank)
    rec("world", world)
    rec("local_rank", local)
    rec("device", torch.cuda.get_device_name(local))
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
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30
        ).stdout.strip().splitlines()[:1])
    except Exception:
        rec("clocks", None)

    # Node grouping by hostname: the two nodes are the two NVLink domains, and the design's
    # in-node legs have to run inside one of them.
    hosts = [None] * world
    dist.all_gather_object(hosts, host)
    rec("hosts", hosts)
    my_ranks = [i for i, h in enumerate(hosts) if h == host]
    other_ranks = [i for i, h in enumerate(hosts) if h != host]
    cpu_group = dist.new_group(my_ranks, backend="gloo")
    nccl_group = dist.new_group(my_ranks, backend="nccl")
    pos = my_ranks.index(rank)
    peer = other_ranks[pos] if pos < len(other_ranks) else other_ranks[0]
    rec("my_group_ranks", my_ranks)
    rec("peer", peer)

    big = torch.zeros(ELEMS[288], dtype=torch.bfloat16, device=device)
    small = torch.zeros(ELEMS[36], dtype=torch.bfloat16, device=device)
    rec("bytes", {k: v * 2 for k, v in ELEMS.items()})

    def hop(buf, out):
        reqs = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, buf, peer),
            dist.P2POp(dist.irecv, out, peer),
        ])
        for req in reqs:
            req.wait()

    out36 = torch.zeros(ELEMS[36], dtype=torch.bfloat16, device=device)
    out288 = torch.zeros(ELEMS[288], dtype=torch.bfloat16, device=device)

    if PHASE == "gate":
        # Two ranks, one per node, a few seconds: proves the transport before a full run.
        x = torch.zeros(ELEMS[288], dtype=torch.bfloat16, device=device)
        first = aligned(lambda: dist.all_reduce(x), iters=10, warm=3)
        rec("gate_2rank_us", first)
        rec("gate_2rank_ok", bool(first.get("median_us") and first["median_us"] < 400))
        rec("done", True)
        dist.barrier()
        dist.destroy_process_group()
        return

    if PHASE == "safe":
        arms = {}
        # Gate: today's all-reduce, called back to back and from a graph, has to land in the
        # 82 to 133 us band the engine's own calls occupy. Outside it, no other arm counts.
        gate = {"back_to_back": back_to_back(lambda: dist.all_reduce(big), iters=20, warm=5)}
        gate["graph"] = in_graph(lambda: dist.all_reduce(big), inner=10, outer=5, warm=2)
        us = gate["graph"].get("median_us")
        gate["band_us"] = [82, 133]
        gate["ok"] = bool(isinstance(us, (int, float)) and 82 <= us <= 133)
        rec("gate", gate)
        if not gate["ok"]:
            rec("gate_failed", True)
            rec("done", True)
            dist.barrier()
            dist.destroy_process_group()
            return
        plan = [
            ("c_nccl16_288k", lambda: dist.all_reduce(big)),
            ("a_nccl8_288k", lambda: dist.all_reduce(big, group=nccl_group)),
            ("b_hop_36k", lambda: hop(small, out36)),
            ("b_hop_288k", lambda: hop(big, out288)),
        ]
        # Back-to-back and graph first: they cannot deadlock, so the numbers exist before any
        # barrier-per-call loop runs.
        for name, fn in plan:
            arms[name] = {"back_to_back": back_to_back(fn)}
            rec("arms", arms)
        arms["c_nccl16_288k_graph"] = in_graph(lambda: dist.all_reduce(big))
        rec("arms", arms)
        for name, fn in plan:
            arms.setdefault(name, {})["aligned"] = aligned(fn)
            rec("arms", arms)
        medians = [None] * world
        dist.all_gather_object(medians, arms.get("c_nccl16_288k", {}).get("median_us"))
        got = [m for m in medians if isinstance(m, (int, float))]
        rec("c_median_by_rank", medians)
        if got:
            rec("c_spread", {"min": min(got), "max": max(got),
                             "med": round(statistics.median(got), 1)})

    elif PHASE == "custom":
        comm = build_custom(cpu_group, device)
        if comm is not None and not getattr(comm, "disabled", True):
            arms = {}
            tiny = torch.zeros(512, dtype=torch.bfloat16, device=device)
            ref = tiny.clone()
            dist.all_reduce(ref, group=nccl_group)
            arms["probe_512"] = {"back_to_back": back_to_back(lambda: comm.all_reduce(tiny), iters=20)}
            rec("probe_512_ok", True)
            got = comm.all_reduce(tiny)
            torch.cuda.synchronize()
            rec("probe_512_matches_nccl", bool(torch.equal(got, ref)))
            rec("arms", arms)
            arms["a_custom8_288k"] = {"back_to_back": back_to_back(lambda: comm.all_reduce(big))}
            rec("arms", arms)
            arms["a_custom8_36k"] = {"back_to_back": back_to_back(lambda: comm.all_reduce(small))}
            rec("arms", arms)
            arms["probe_512"]["aligned"] = aligned(lambda: comm.all_reduce(tiny), iters=10)
            rec("arms", arms)
            arms["a_custom8_288k"]["aligned"] = aligned(lambda: comm.all_reduce(big))
            rec("arms", arms)
        else:
            rec("arms", {"custom_unavailable": True})

    elif PHASE == "chain":
        comm = build_custom(cpu_group, device)
        usable = comm is not None and not getattr(comm, "disabled", True)
        arms = {}
        if usable:
            def chain():
                comm.all_reduce(small)
                hop(small, out36)
                comm.all_reduce(small)

            def chain_graph():
                comm.custom_all_reduce(small)
                hop(small, out36)
                comm.custom_all_reduce(small)

            arms["b_chain"] = {"back_to_back": back_to_back(chain, iters=max(10, ITERS // 2))}
            rec("arms", arms)
            try:
                with comm.capture():
                    arms["b_chain_graph"] = in_graph(chain_graph, inner=5, outer=5)
            except Exception:
                rec("b_chain_graph_error", traceback.format_exc(limit=4)[-1200:])
            rec("arms", arms)
        else:
            rec("custom_unavailable", True)

        # The in-node legs on NCCL instead of the custom kernel, so the bracket has a second
        # point even when the custom kernel is unavailable.
        def chain_nccl():
            dist.all_reduce(small, group=nccl_group)
            hop(small, out36)
            dist.all_reduce(small, group=nccl_group)

        arms["b_chain_nccl8"] = {"back_to_back": back_to_back(chain_nccl, iters=max(10, ITERS // 2))}
        rec("arms", arms)
        if usable:
            arms["b_chain"]["aligned"] = aligned(chain, iters=max(10, ITERS // 2))
            rec("arms", arms)
        arms["b_chain_nccl8"]["aligned"] = aligned(chain_nccl, iters=max(10, ITERS // 2))
        rec("arms", arms)

        # The bracket itself is two phases wide (best case from this phase, worst case from
        # the custom phase), so it is combined offline from the rank records.
    else:
        rec("unknown_phase", PHASE)

    rec("done", True)
    dist.barrier()
    dist.destroy_process_group()


try:
    main()
except Exception:
    print("AR_HIER_FATAL " + traceback.format_exc(limit=8), flush=True)
PY

master=${HEAD_NODE_IP:-$(hostname -I | awk '{print $1}')}
echo "bench: master ${master}"

run_phase() {
  local phase=$1
  echo "bench: phase ${phase} starting $(date -u +%H:%M:%S)"
  timeout 240 torchrun --nnodes=2 --nproc-per-node=8 \
    --rdzv-backend=c10d --rdzv-id="h100arhier-${SLURM_JOB_ID:-0}-${phase}" \
    --rdzv-endpoint="${master}:29523" --max-restarts=0 /tmp/h100_ar_hier.py "${phase}" \
    >> "/logs/bench/ar-hier-${phase}.log" 2>&1
  echo "bench: phase ${phase} exit $? at $(date -u +%H:%M:%S)"
  local count
  count=$(ls /logs/bench/ar-hier-r*-"${phase}".json 2>/dev/null | wc -l)
  echo "bench: phase ${phase} wrote ${count} rank record(s)"
}

gate_phase() {
  echo "bench: two-rank gate starting $(date -u +%H:%M:%S)"
  timeout 180 torchrun --nnodes=2 --nproc-per-node=1 \
    --rdzv-backend=c10d --rdzv-id="h100arhier-${SLURM_JOB_ID:-0}-gate" \
    --rdzv-endpoint="${master}:29523" --max-restarts=0 /tmp/h100_ar_hier.py gate \
    >> /logs/bench/ar-hier-gate.log 2>&1
  echo "bench: two-rank gate exit $? at $(date -u +%H:%M:%S)"
  grep -a "gate_2rank" /logs/bench/ar-hier-r0-gate.json 2>/dev/null
}

gate_phase
run_phase safe
run_phase custom
run_phase chain

grep -aE 'NET/(Socket|IB|Libfabric)|Loaded net plugin|Using network|Proxy|proxy' \
  /logs/bench/ar-hier-*.log 2>/dev/null | sort -u | head -40 > /logs/bench/ar-hier-nccl.log
echo "bench: transport lines in ar-hier-nccl.log: $(wc -l < /logs/bench/ar-hier-nccl.log)"
cat /logs/bench/ar-hier-nccl.log | head -20
ls -l /logs/bench/ | head -40

# End the job on purpose (exit 42) after the last record lands, so the launcher stages logs.
deadline=$(( $(date +%s) + 180 ))
while [ "$(ls /logs/bench/ar-hier-r*.json 2>/dev/null | wc -l)" -lt 1 ] && \
      [ "$(date +%s)" -lt "${deadline}" ]; do
  sleep 10
done
echo "bench: $(ls /logs/bench/ar-hier-r*.json 2>/dev/null | wc -l) record(s) present; ending the job deliberately (exit 42)"
sync
set +e
exit 42
