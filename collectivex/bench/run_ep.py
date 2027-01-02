#!/usr/bin/env python3
"""CollectiveX v1 EP benchmark entrypoint for torchrun or rank environments."""

from __future__ import annotations

import argparse
import importlib
import ctypes
import math
import os
import sys

# Make the sibling bench/ modules importable when run as `bench/run_ep.py` under
# torchrun (it executes the file as __main__, not as a package).
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import ep_harness  # noqa: E402  (stdlib-only; safe before torch)


def _mapped_collective_paths(maps_path: str = "/proc/self/maps") -> list[str]:
    """Every NCCL/RCCL shared object mapped into this process, by real path."""
    try:
        with open(maps_path, encoding="utf-8") as handle:
            return sorted({
                os.path.realpath(line.rstrip().split()[-1])
                for line in handle
                if any(name in line for name in ("libnccl.so", "librccl.so"))
                and os.path.isfile(line.rstrip().split()[-1])
            })
    except OSError:
        return []


def _collective_version(path: str) -> str | None:
    try:
        version = ctypes.c_int()
        if ctypes.CDLL(path).ncclGetVersion(ctypes.byref(version)) != 0:
            return None
        return ep_harness.format_collective_version(version.value)
    except (AttributeError, OSError):
        return None


def _loaded_collective_libraries(paths: list[str], version=_collective_version) -> list[dict]:
    """Each mapped library's version and where it loaded from. The path keeps its last four
    components (wheel, torch or system copy) and drops the storage root above them."""
    return [
        {"path": "/".join(path.split(os.sep)[-4:]), "version": version(path)}
        for path in paths
    ]


def _runtime_info(torch, *, vendor: str) -> dict:
    """Return the runtime versions needed to compare and debug results."""
    runtime_kind = "cuda" if vendor == "nvidia" else "hip"
    collective_kind = "nccl" if vendor == "nvidia" else "rccl"
    libraries = _loaded_collective_libraries(_mapped_collective_paths())
    return {
        "accelerator_runtime": getattr(torch.version, runtime_kind),
        # One version only when exactly one copy is mapped; collective_libraries lists every copy.
        "collective_library": {
            "kind": collective_kind,
            "version": libraries[0]["version"] if len(libraries) == 1 else None,
        },
        "collective_libraries": libraries,
        "framework": str(torch.__version__),
        "vendor": vendor,
    }


CPU_FACTS = ("torch_num_threads", "torch_num_interop_threads", "omp_num_threads", "cpu_affinity_cpus")


def _apply_thread_policy(torch) -> None:
    """vLLM's set_torch_threads_for_runtime: a GPU worker serves with one intra-op thread. The
    rank wrapper already exports OMP_NUM_THREADS=1; this covers a rank started any other way."""
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)


def _cpu_facts(torch, environ=os.environ) -> list[float]:
    """This rank's CPU_FACTS; NaN where a value is unset or the platform cannot report it."""
    omp = environ.get("OMP_NUM_THREADS", "")
    affinity = getattr(os, "sched_getaffinity", None)
    return [
        float(torch.get_num_threads()),
        float(torch.get_num_interop_threads()),
        float(omp) if omp.isdigit() else math.nan,
        float(len(affinity(0))) if affinity else math.nan,
    ]


def summarize_rank_cpu(rows: list[list[float]]) -> dict:
    """Rank-ordered CPU_FACTS as published under runtime.cpu (null where a rank had no value)."""
    return {
        name: [None if math.isnan(row[index]) else int(row[index]) for row in rows]
        for index, name in enumerate(CPU_FACTS)
    }


def _rank_cpu(torch, dist, device) -> dict:
    local = torch.tensor(_cpu_facts(torch), device=device, dtype=torch.float64)
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    return summarize_rank_cpu([[float(x) for x in row.tolist()] for row in gathered])


# backend name -> (module, class), imported only after torch initializes.
BACKENDS = {
    "deepep-v2": ("ep_deepep_v2", "DeepEPV2Backend"),
    "deepep-v26": ("ep_deepep_v26", "DeepEPV26Backend"),
    "mori": ("ep_mori", "MoRIBackend"),
    "uccl-ep": ("ep_uccl", "UCCLEPBackend"),
    "nccl-ep": ("ep_nccl", "NCCLEPBackend"),
    "flashinfer-ep": ("ep_flashinfer", "FlashInferEPBackend"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description="CollectiveX EP dispatch/combine sweep")
    ap.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    ep_harness.add_common_args(ap)
    args = ap.parse_args()

    if not ep_harness.is_case_id(args.case_id):
        print(f"ERROR: invalid native case ID {args.case_id!r}", file=sys.stderr)
        return 2

    try:
        import torch
        import torch.distributed as dist
    except Exception as exc:  # pragma: no cover
        print(f"ERROR: torch unavailable: {exc!r}", file=sys.stderr)
        return 3

    _apply_thread_policy(torch)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    vendor = "amd" if torch.version.hip else "nvidia"
    device_name = torch.cuda.get_device_name(device)
    args.runtime_device_product = device_name
    args.image = os.environ.get("COLLECTIVEX_IMAGE", "")
    _run = {
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "source_sha": os.environ.get("COLLECTIVEX_SOURCE_SHA")
        or os.environ.get("GITHUB_SHA"),
        # run.sh records whether collectivex/ had uncommitted edits; such results never publish.
        "source_dirty": {"0": False, "1": True}.get(os.environ.get("COLLECTIVEX_SOURCE_DIRTY")),
    }
    args.git_run = _run if any(_run.values()) else None

    module, class_name = BACKENDS[args.backend]
    Backend = getattr(importlib.import_module(module), class_name)
    if not dist.is_initialized():
        Backend.init_process_group(dist, rank, world_size, device)

    args.runtime = {**_runtime_info(torch, vendor=vendor), "cpu": _rank_cpu(torch, dist, device)}

    # Construct + run inside a try so a backend exception (esp. a new adapter on GPU) prints its
    # FULL traceback to STDOUT — torchrun captures per-rank stdout but only summarizes stderr, so an
    # uncaught exception is otherwise invisible. Print on every rank (prefixed) then re-raise.
    try:
        backend = Backend(args, rank, world_size, local_rank, device)
        if rank == 0:
            print(
                f"[run_ep] backend={args.backend} phase={args.phase} mode={args.mode} "
                f"world={world_size} ep_size={world_size} hidden={args.hidden} "
                f"topk={args.topk} experts={args.experts} precision={args.precision} "
                f"routing={args.routing} seed={args.seed}"
            )
        rc = ep_harness.run_sweep(args, backend, torch, dist, device, rank, world_size)
    except Exception:
        import traceback

        print(
            f"[run_ep][rank{rank}] backend={args.backend} FAILED:\n"
            + traceback.format_exc(),
            flush=True,
        )
        raise
    # finalize() handles backend-specific teardown: DeepEP returns rc cleanly;
    # MoRI hard-exits past its post-shmem_finalize teardown assertion.
    return backend.finalize(rc)


if __name__ == "__main__":
    raise SystemExit(main())
