#!/usr/bin/env bash
# Settling test for the cross-node all-reduce precision question. Calls the collective
# through vLLM's own pynccl wrapper in the image the recipe pins, so the library that
# answers is the library the server loads, not torch's bundled copy. Writes everything to
# /logs/bench and never fails the job.
# No errexit and no nounset: whatever runs this script must not treat a failing probe as a
# dead service. Output is teed, so the service log keeps the whole story when /logs is lost.
set +u
set +e
mkdir -p /logs/bench 2>/dev/null
LOG="/logs/bench/pynccl-setup-$$.log"
if ( : >"${LOG}" ) 2>/dev/null; then
  exec > >(tee -a "${LOG}") 2>&1
else
  LOG="/tmp/pynccl-setup-$$.log"
  echo "bench: /logs/bench is not writable, logging to ${LOG} and the service log only"
fi
set -x

# Only the branch that mounts host EFA needs the overrides: the main image ships its own
# libfabric and aws-ofi-nccl and picks Libfabric by itself, and forcing the host copies there
# shadows the image's stack with a different libfabric version.
if [ -d /opt/amazon/efa/lib ] && [ -d /opt/host-efa/lib ]; then
  export FI_PROVIDER=efa
  export NCCL_NET=Libfabric
  export NCCL_IB_DISABLE=1
  export LD_LIBRARY_PATH=/opt/host-efa/lib:/opt/host-efa/libdir/libibverbs:/opt/amazon/efa/lib:/opt/amazon/ofi-nccl/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib
  echo "bench: EFA user space present, using Libfabric"
else
  echo "bench: no EFA user space in this image, leaving NCCL's transport default"
fi
export NCCL_CUMEM_ENABLE=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,TUNING,ENV

echo "== env"
env | grep -E '^(HEAD_NODE_IP|SLURM_|FI_|NCCL_|VLLM_NCCL_|LD_LIBRARY_PATH|LD_PRELOAD)=' | sort
echo "== container"
cat /etc/os-release 2>/dev/null | head -3
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | head -8

# The 27-row inputs from the earlier engine-path run, so one case is bit-identical to the
# number this test is settling. Unreachable network falls back to the generated inputs.
FIXTURE=/logs/bench/ar_inputs_rows27_20261230.pt
WANT=7698dd72837fa4b6ef9e34c6f6d78d7b0dc76b77ef2ff1058671171f8091537f
for ref in dnm/h100-ergo-pynccl-main dnm/h100-ergo-pynccl-7db3c47; do
  url="https://raw.githubusercontent.com/SemiAnalysisAI/InferenceX/${ref}/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/configs/ar_inputs_rows27_20261230.pt"
  if curl -q -fsS --max-time 60 "${url}" -o "${FIXTURE}.part"; then
    if [ "$(sha256sum "${FIXTURE}.part" | cut -d' ' -f1)" = "${WANT}" ]; then
      mv "${FIXTURE}.part" "${FIXTURE}"
      echo "bench: fixture from ${ref}, sha256 verified"
      break
    fi
    echo "bench: fixture from ${ref} has the wrong digest, falling back"
    rm -f "${FIXTURE}.part"
  else
    echo "bench: fixture fetch from ${ref} failed"
  fi
done
ls -l "${FIXTURE}" 2>&1

master="${HEAD_NODE_IP:-}"
if [ -z "${master}" ]; then
  echo "bench: HEAD_NODE_IP is unset, skipping"
  exit 0
fi
if ! command -v torchrun >/dev/null 2>&1; then
  echo "bench: torchrun is missing, skipping"
  exit 0
fi

cat > /tmp/h100_pynccl.py <<'PY'
import glob
import inspect
import json
import os
import statistics
import traceback

import torch
import torch.distributed as dist

HIDDEN = 8192
ROWS = tuple(int(r) for r in os.environ.get("BENCH_ROWS", "9,27,54,128,8192").split(","))
TAG = os.environ.get("BENCH_TAG", "pynccl")
OUT = "/logs/bench/pynccl-%s.json" % TAG
# The 8192-row case is 128 MB per rank; its gathered inputs are 2 GB, so only a slice is
# kept on disk and the full statistics carry the result.
SAVE_ELEMS = 65536
FIXTURE = "/logs/bench/ar_inputs_rows27_20261230.pt"


def nccl_maps():
    keep = []
    try:
        with open("/proc/self/maps") as handle:
            for line in handle:
                if "nccl" in line.lower():
                    path = line.split()[-1]
                    if path.startswith("/") and path not in keep:
                        keep.append(path)
    except Exception:
        pass
    return keep


def nccl_files():
    seen = []
    for root in ("/usr/local/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/opt", "/usr/local/cuda"):
        for path in glob.glob(root + "/**/libnccl.so*", recursive=True):
            if os.path.islink(path):
                continue
            try:
                seen.append({"path": path, "mb": round(os.path.getsize(path) / 1e6, 1)})
            except OSError:
                pass
    return seen[:40]


def version_tuple(raw):
    # NCCL packs the version as major * 10000 + minor * 100 + patch.
    try:
        number = int(raw)
    except Exception:
        return str(raw)
    return "%d.%d.%d" % (number // 10000, (number // 100) % 100, number % 100)


def build_comm(group, device, record):
    """vLLM's own pynccl wrapper, built the way the engine builds it."""
    import vllm
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    record["vllm"] = getattr(vllm, "__version__", "unknown")
    record["pynccl_file"] = inspect.getsourcefile(PyNcclCommunicator)
    record["pynccl_signature"] = str(inspect.signature(PyNcclCommunicator.__init__))
    attempts = [
        ("group_kw", lambda: PyNcclCommunicator(group=group, device=device)),
        ("positional", lambda: PyNcclCommunicator(group, device)),
        ("library_path_none", lambda: PyNcclCommunicator(group=group, device=device, library_path=None)),
    ]
    errs = []
    for name, fn in attempts:
        try:
            comm = fn()
            record["comm_built_by"] = name
            record["comm_build_errors"] = errs
            return comm
        except Exception:
            errs.append(name + ": " + traceback.format_exc(limit=2).splitlines()[-1][:220])
    record["comm_build_errors"] = errs
    return None


def timed(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    dist.barrier()
    times.sort()
    return {
        "median_us": round(statistics.median(times), 1),
        "p10_us": round(times[int(0.10 * (len(times) - 1))], 1),
        "p90_us": round(times[int(0.90 * (len(times) - 1))], 1),
        "min_us": round(times[0], 1),
    }


def kernels(calls):
    """pynccl does not report its algorithm, so the kernel name does: NCCL spells the
    algorithm into the name of the device function it launches."""
    from torch.profiler import ProfilerActivity, profile

    out = {}
    for name, fn in calls.items():
        try:
            with profile(activities=[ProfilerActivity.CUDA]) as window:
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
            out[name] = sorted(
                {e.key.split("(")[0] for e in window.key_averages() if "nccl" in e.key.lower()}
            )
        except Exception:
            out[name] = traceback.format_exc(limit=2).splitlines()[-1][:160]
    return out


def _stream(n, seed):
    """Integer-only stream: torch's RNG is not guaranteed to give the same draw in two
    images, and both images have to see the same inputs."""
    idx = torch.arange(n, dtype=torch.int64) + 1
    state = (idx * 6364136223846793005 + ((seed * 1442695040888963407 + 1) & 0x7FFFFFFFFFFFFFFF)) & 0x7FFFFFFFFFFFFFFF
    state = (state ^ (state >> 33)) * -49064778989728563 & 0x7FFFFFFFFFFFFFFF
    return (state ^ (state >> 29)) & 0x7FFFFFFFFFFFFFFF


def gauss(n, seed, chunk=1 << 23):
    """Normal values from that stream, so the sums carry Gaussian-sized extremes. Uniform
    magnitudes cancel too well and understate every rounding error."""
    parts = []
    for start in range(0, n, chunk):
        size = min(chunk, n - start)
        first = ((_stream(size, seed + start) >> 11).to(torch.float64) + 0.5) / float(1 << 52)
        second = ((_stream(size, seed + start + 999983) >> 11).to(torch.float64) + 0.5) / float(1 << 52)
        parts.append(torch.sqrt(-2.0 * torch.log(first)) * torch.cos(6.283185307179586 * second))
    return torch.cat(parts)


def load_input(rows, n, rank, world):
    if rows == 27 and os.path.isfile(FIXTURE):
        gathered = torch.load(FIXTURE, map_location="cpu")
        if tuple(gathered.shape) == (world, n):
            return gathered[rank].to(torch.bfloat16).cuda(), "fixture-20261230"
        return None, "fixture-shape %s" % (tuple(gathered.shape),)
    return gauss(n, rows * 1000 + rank).to(torch.bfloat16).cuda(), "hash-gauss-rows%d-rank%d" % (rows, rank)


def stats_block(cand, true64, mag, rms_ref):
    err = (cand.double() - true64).abs()
    block = {
        "max_of_max": round(float(err.max().item() / mag), 6),
        "mean_of_max": round(float(err.mean().item() / mag), 9),
        "rms_of_ref_rms": round(float(err.pow(2).mean().sqrt().item() / rms_ref), 6),
        "frac_gt_true": round(float((err > true64.abs()).float().mean().item()), 6),
    }
    del err
    return block


def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    record = {
        "host": os.uname().nodename,
        "world": world,
        "rank": rank,
        "tag": TAG,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_nccl": ".".join(str(v) for v in torch.cuda.nccl.version()),
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("NCCL_", "FI_", "VLLM_NCCL", "LD_LIBRARY_PATH", "LD_PRELOAD"))
        },
        "fixture": os.path.isfile(FIXTURE),
        "cases": [],
    }
    record["maps_before"] = nccl_maps()
    comm = None
    try:
        comm = build_comm(dist.distributed_c10d._get_default_group(), device, record)
    except Exception:
        record["comm_error"] = traceback.format_exc(limit=4)
    record["maps_after"] = nccl_maps()
    if comm is not None:
        record["comm_attrs"] = {k: str(v)[:160] for k, v in vars(comm).items()}
        record["pynccl_rank"] = getattr(comm, "rank", None)
        record["pynccl_world_size"] = getattr(comm, "world_size", None)
        record["pynccl_disabled"] = getattr(comm, "disabled", None)
        library = getattr(comm, "nccl", None)
        if library is not None:
            for name in ("ncclGetVersion", "get_version"):
                fn = getattr(library, name, None)
                if callable(fn):
                    try:
                        raw = fn()
                        record["pynccl_nccl_version"] = version_tuple(raw)
                        record["pynccl_nccl_version_raw"] = str(raw)
                        break
                    except Exception:
                        record["pynccl_version_error"] = traceback.format_exc(limit=2).splitlines()[-1][:200]
    if rank == 0:
        record["nccl_files"] = nccl_files()
        try:
            import vllm.distributed.device_communicators.pynccl as module

            with open("/logs/bench/pynccl_source.py", "w") as handle:
                handle.write(open(module.__file__).read())
        except Exception:
            record["source_dump_error"] = traceback.format_exc(limit=2).splitlines()[-1][:200]

    for rows in ROWS:
        n = rows * HIDDEN
        entry = {"rows": rows, "kb": round(n * 2 / 1024, 1)}
        try:
            x, source = load_input(rows, n, rank, world)
            entry["input_source"] = source
            if x is None:
                entry["error"] = "no input: " + source
                record["cases"].append(entry)
                continue
            # A zero buffer keeps its value under any number of all-reduces, so the
            # timing loop cannot overflow bf16.
            zero = torch.zeros(n, dtype=torch.bfloat16, device="cuda")
            if comm is not None:
                try:
                    comm.all_reduce(zero)
                except TypeError:
                    comm.all_reduce(zero, stream=torch.cuda.current_stream())
                torch.cuda.synchronize()
                entry["pynccl"] = timed(lambda: comm.all_reduce(zero))
            entry["torch"] = timed(lambda: dist.all_reduce(zero))
            # Both profiled on every rank, since the collective needs all of them;
            # only rank 0 keeps the names.
            calls = {"torch": lambda t=zero: dist.all_reduce(t)}
            if comm is not None:
                calls["pynccl"] = lambda t=zero: comm.all_reduce(t)
            seen = kernels(calls)
            if rank == 0:
                entry["kernels"] = seen

            served = x.clone()
            if comm is not None:
                comm.all_reduce(served)
            else:
                dist.all_reduce(served)
            torch.cuda.synchronize()
            entry["served_by"] = "pynccl" if comm is not None else "torch"

            gathered = torch.empty(world * n, dtype=torch.bfloat16, device="cuda")
            dist.all_gather_into_tensor(gathered, x)
            if rank == 0:
                xi = gathered.view(world, n)
                true64 = xi.double().sum(0)
                mag = true64.abs().max().item() or 1.0
                rms_ref = float(true64.pow(2).mean().sqrt().item()) or 1.0
                one = true64.float().to(torch.bfloat16)
                entry["served"] = stats_block(served, true64, mag, rms_ref)
                entry["one_round"] = stats_block(one, true64, mag, rms_ref)
                entry["ratio_over_one_round"] = round(
                    entry["served"]["max_of_max"] / (entry["one_round"]["max_of_max"] or 1e-9), 3
                )
                # Two multi-rounding references on the same inputs, so the run proves its
                # own inputs can show a rounding difference at all: a ring that rounds
                # after every rank and a tree that rounds at every level.
                ring = xi[0].to(torch.bfloat16)
                for other in range(1, world):
                    ring = (ring.double() + xi[other].double()).to(torch.bfloat16)
                level = [xi[i].to(torch.bfloat16) for i in range(world)]
                while len(level) > 1:
                    level = [
                        (level[j].double() + level[j + 1].double()).to(torch.bfloat16)
                        for j in range(0, len(level), 2)
                    ]
                entry["round_each_ring_step"] = stats_block(ring, true64, mag, rms_ref)
                entry["round_each_tree_level"] = stats_block(level[0], true64, mag, rms_ref)
                entry["input_absmax"] = round(float(xi.abs().max().item()), 4)
                entry["input_absmean"] = round(float(xi.abs().mean().item()), 4)
                entry["sum_absmax"] = round(float(mag), 4)
                base = "/logs/bench/pynccl_%s_rows%d_%s.pt"
                if n <= 4 * 1024 * 1024:
                    torch.save(xi.cpu(), base % ("inputs", rows, TAG))
                    torch.save(served.cpu(), base % ("served", rows, TAG))
                    torch.save(true64.float().cpu(), base % ("ref_fp32", rows, TAG))
                    entry["saved"] = "inputs, served and fp32 reference, full size"
                else:
                    torch.save(
                        {
                            "inputs_head": xi[:, :SAVE_ELEMS].cpu(),
                            "served_head": served[:SAVE_ELEMS].cpu(),
                            "ref_head": true64.float()[:SAVE_ELEMS].cpu(),
                        },
                        base % ("head", rows, TAG),
                    )
                    entry["saved"] = "first %d elements of each rank; full statistics above" % SAVE_ELEMS
                del xi, true64, one
            dist.barrier()
        except Exception:
            entry["error"] = traceback.format_exc(limit=3)
        record["cases"].append(entry)
        if rank == 0:
            print("PYNCCL_CASE " + TAG + " " + json.dumps(entry), flush=True)
            with open(OUT, "w") as handle:
                json.dump(record, handle, indent=1)
    if rank == 0:
        print("PYNCCL_JSON " + TAG + " " + json.dumps(record), flush=True)
        with open(OUT, "w") as handle:
            json.dump(record, handle, indent=1)
    dist.destroy_process_group()


try:
    main()
except Exception:
    print("PYNCCL_FATAL " + traceback.format_exc(limit=8), flush=True)

PY

# The collective picks algorithm and protocol from the transport, so the log has to carry
# NCCL's own decisions next to each case's error. TUNING prints the tuner's choice; the
# profiler kernel names in the JSON give the algorithm independently.
BENCH_TAG=ce9a16ef timeout 900 torchrun --nnodes=2 --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-id="h100pynccl-${SLURM_JOB_ID:-0}" \
  --rdzv-endpoint="${master}:29513" --max-restarts=0 /tmp/h100_pynccl.py \
  2>&1 | tee "/logs/bench/pynccl-torchrun-${BENCH_TAG}.log"
echo "bench: torchrun exit ${PIPESTATUS[0]}"
grep -aE 'NCCL INFO (Using|Connected|Channel|Tuning|TUNING|via|NET|NVLS|Ring|Tree)|NET/(Socket|IB|Libfabric)|TUNER|LL128|Simple' \
  "/logs/bench/pynccl-torchrun-${BENCH_TAG}.log" > "/logs/bench/pynccl-nccl-${BENCH_TAG}.log" 2>/dev/null
echo "bench: nccl summary lines $(wc -l < "/logs/bench/pynccl-nccl-${BENCH_TAG}.log")"
ls -l /logs/bench/ 2>&1 | head -40

set +e
exit 0
