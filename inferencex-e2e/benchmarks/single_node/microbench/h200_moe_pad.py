#!/usr/bin/env python3
"""Does the SM90 MegaMoE kernel do work for the empty part of an expert block?

Runs the image's own `deep_gemm::sm90_fp8_fp4_mega_moe` through vLLM's
`DeepGemmMegaMoEExperts` at the prefill shape the c32 capture shows: 1,024 rows a
launch, 32 local experts, top 8, hidden 8,192, intermediate 4,096, MXFP4 weights,
ReLU^2 (non-gated), block-FP8 activations. One process, one GPU, EP world 1, so
every expert is local and the rows per expert are the production ones.

It changes one thing at a time: the block-size hint the engine passes to the
kernel (`num_tokens_for_block_m`), from what the engine uses today (1,024 times
ERGO_MEGAMOE_BLOCK_M_MULT) down to the row count itself, at five routing loads.
If empty slots cost time, the hint moves the clock. If they don't, it won't.

Outputs are checked against an FP64 reference built from the same quantized
weights and the same quantized inputs, so a rounding change shows up as a
numerics change, not as speed.

Results land in speedbench_results/ as JSON and as a log.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

import torch

HIDDEN = 8192
INTER = 4096
EXPERTS = 32
TOP_K = 8
ROWS = 1024
HINTS = (1024, 1920, 2048, 4096)
ROUTINGS = ("even", "random", "one", "four", "eight")
RESULT = Path(os.environ.get("RESULT_DIR", "/workspace/speedbench_results"))


def set_rows(rows: int) -> None:
    global ROWS
    ROWS = rows


def log(msg: str) -> None:
    print(f"[moepad] {msg}", flush=True)


def deep_gemm_module():
    from vllm.utils.deep_gemm import _import_deep_gemm

    dg = _import_deep_gemm()
    if dg is None:
        raise RuntimeError("DeepGEMM is not importable in this image")
    return dg


def dg_math():
    import importlib

    return importlib.import_module(f"{deep_gemm_module().__name__}.utils.math")


def setup_env() -> dict:
    """Distributed and vLLM globals the experts module needs, world 1."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    fd, store = tempfile.mkstemp()
    os.close(fd)
    # Same globals the MegaMoE tests set up: a default VllmConfig for the
    # duration, then a world-1 process group with TP 1 and EP 1.
    config_cm = set_current_vllm_config(VllmConfig())
    config_cm.__enter__()
    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method=f"file://{store}",
        local_rank=0,
        backend=current_platform.dist_backend,
    )
    initialize_model_parallel(1, 1)
    return {"store": store}


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MXFP4 checkpoint (codes, UE8M0 scale bytes) and the dequantized weight."""
    math = dg_math()
    q, sf = math.per_token_cast_to_fp4(w, use_ue8m0=True, gran_k=32)
    deq = math.cast_back_from_fp4(q, sf, gran_k=32)
    return q, (sf.view(torch.int32) >> 23).to(torch.uint8), deq


def fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """What the kernel's block-FP8 L2 input does to an activation."""
    math = dg_math()
    q, sf = math.per_token_cast_to_fp8(x.bfloat16(), use_ue8m0=False, gran_k=128)
    return math.cast_back_from_fp8(q, sf, gran_k=128)


def prepare_format() -> tuple[object, dict]:
    """Allow ReLU^2 on the image's MXFP4 format and report what it holds.

    The engine's own path reaches ReLU^2 through the plain MXFP4 format: the
    experts constructor swaps in the SM90 variant when the GPU is H200. Builds
    differ in whether that variant's activation set already lists relu2, so add
    it to the module constants (which is all the constructor reads) instead of
    passing a hand-made format that would skip the swap.
    """
    import inspect
    from dataclasses import replace

    import vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe as mega

    formats = [
        (name, value)
        for name, value in vars(mega).items()
        if isinstance(value, mega.MegaMoEWeightFormat)
    ]
    table = {}
    for name, fmt in formats:
        table[name] = {
            "format_name": fmt.name,
            "kernel": fmt.kernel,
            "mma_type": fmt.mma_type,
            "sm90": bool(getattr(fmt, "sm90", False)),
            "activations": sorted(fmt.activations),
        }
    for name, fmt in formats:
        if "relu2" not in fmt.activations:
            setattr(
                mega,
                name,
                replace(fmt, activations=frozenset(set(fmt.activations) | {"relu2"})),
            )
    target = getattr(mega, "MEGA_MOE_MXFP4", None)
    probe = {"formats": table}
    with contextlib.suppress(Exception):
        from vllm.models.ergo.nvidia import mega_moe as ergo

        probe["ergo_weight_format_src"] = inspect.getsource(ergo._weight_format)
        probe["ergo_experts"] = [n for n in dir(ergo) if "Experts" in n]
    return target, probe


def build_experts(vllm_config, activation, weight_format, post_expert_norm_eps=None):
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        DeepGemmMegaMoEExperts,
    )

    with torch.device("cuda"):
        return DeepGemmMegaMoEExperts(
            vllm_config,
            num_experts=EXPERTS,
            num_local_experts=EXPERTS,
            experts_start_idx=0,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            activation=activation,
            weight_format=weight_format,
            max_num_tokens=ROWS,
            post_expert_norm_eps=post_expert_norm_eps,
            prefix="microbench.moepad",
        )


def load_weights(experts, seed: int) -> dict:
    """Random MXFP4 experts through the real weight loader, keeping the CPU copy
    of each expert's dequantized weight for the FP64 reference."""
    generator = torch.Generator().manual_seed(seed)
    kept = {"w13": [], "w2": []}
    for expert_id in range(EXPERTS):
        pairs = {}
        for name, shape, fan_in in (
            ("w13", (INTER, HIDDEN), HIDDEN),
            ("w2", (HIDDEN, INTER), INTER),
        ):
            dense = torch.randn(*shape, generator=generator) / fan_in**0.5
            q, sf, deq = quantize_weight(dense.to(dtype=torch.bfloat16).cuda())
            deq = deq.cpu()
            pairs[name] = (q, sf)
            kept[name].append(deq)
        for name, shard_id in (("w13", "w1"), ("w2", "w2")):
            q, sf = pairs[name]
            for suffix, tensor in (("weight", q), ("weight_scale", sf)):
                param = f"{name}_{suffix}"
                try:
                    ok = experts.weight_loader(
                        getattr(experts, param),
                        tensor,
                        f"experts.{param}",
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                except TypeError:
                    experts.weight_loader(
                        getattr(experts, param),
                        tensor,
                        f"experts.{param}",
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    ok = True
                if not ok:
                    raise RuntimeError(f"weight_loader refused {param} expert {expert_id}")
        del pairs
    experts.process_weights_after_loading()
    return kept


def routing(name: str, rows: int, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """Routing weights and ids for `rows` rows, top 8 of EXPERTS."""
    generator = torch.Generator().manual_seed(seed)
    if name == "even":
        ids = (torch.arange(rows * TOP_K) % EXPERTS).view(rows, TOP_K)
    elif name == "random":
        ids = torch.randint(0, EXPERTS, (rows, TOP_K), generator=generator)
    elif name == "one":
        ids = torch.zeros(rows, TOP_K, dtype=torch.long)
    elif name == "four":
        ids = torch.randint(0, 4, (rows, TOP_K), generator=generator)
    elif name == "eight":
        ids = torch.randint(0, 8, (rows, TOP_K), generator=generator)
    else:
        raise ValueError(name)
    weights = torch.full((rows, TOP_K), 1.0 / TOP_K)
    return weights.cuda(), ids.to(torch.long).cuda()


def expert_rows(ids: torch.Tensor) -> torch.Tensor:
    return torch.bincount(ids.flatten(), minlength=EXPERTS)


def reference(
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    cpu_weights: dict,
    rows: int | None = None,
    norm_scale: torch.Tensor | None = None,
    norm_eps: float = 0.0,
) -> torch.Tensor:
    """FP64 routed output: the same quantized weights and inputs, exact math.

    With `norm_scale` set, each route's `y` is RMS-normalized over the hidden
    dimension and scaled by that expert's row of the table before the weighted
    sum, which is the order the engine documents for post-expert norm.
    """
    math_dtype = torch.float64
    x = fp8_round_trip(hidden.cuda()).to(math_dtype)
    rows = hidden.shape[0] if rows is None else rows
    out = torch.zeros(rows, HIDDEN, dtype=math_dtype, device="cuda")
    ids_cpu = ids.cpu()
    w_cpu = weights.cpu()
    for expert_id in range(EXPERTS):
        rows, slot = (ids_cpu == expert_id).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        w13 = cpu_weights["w13"][expert_id].cuda().to(math_dtype)
        w2 = cpu_weights["w2"][expert_id].cuda().to(math_dtype)
        a = torch.relu(x[rows] @ w13.t()) ** 2
        a = fp8_round_trip(a.float()).to(math_dtype)
        y = a @ w2.t()
        if norm_scale is not None:
            var = (y * y).mean(dim=-1, keepdim=True)
            y = y * torch.rsqrt(var + norm_eps)
            y = y * norm_scale[expert_id].to(math_dtype)
        y = y * w_cpu[rows, slot, None].cuda()
        out.index_add_(0, rows.cuda(), y)
        del w13, w2, a
    return out


def compare(out: torch.Tensor, ref: torch.Tensor) -> dict:
    diff = (out.double() - ref).abs()
    denom = ref.abs().max().clamp_min(1e-30)
    cos = torch.nn.functional.cosine_similarity(
        out.double().flatten()[None], ref.flatten()[None]
    ).item()
    return {
        "max_abs": diff.max().item(),
        "max_rel_against_max": (diff.max() / denom).item(),
        "ref_max": ref.abs().max().item(),
        "cosine": cos,
    }


def time_calls(fn, warmup: int = 3, iters: int = 15) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return {
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "iters": iters,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--json-out", default=str(RESULT / "h200_moe_pad.json"))
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--mode",
        choices=("pad", "norm"),
        default="pad",
        help="pad: block-size sweep. norm: does SM90 apply the per-expert output norm?",
    )
    args = parser.parse_args()
    set_rows(args.rows)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and int(os.environ.get("RANK", "0")) != 0:
        # One rank does the work; the launcher's other ranks just exit.
        return 0
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(key, None)
    torch.cuda.set_device(local_rank)

    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MegaMoEActivation,
    )

    env_mult = os.environ.pop("ERGO_MEGAMOE_BLOCK_M_MULT", None)
    report: dict = {
        "rows": ROWS,
        "hidden": HIDDEN,
        "intermediate": INTER,
        "local_experts": EXPERTS,
        "top_k": TOP_K,
        "hints": list(HINTS),
        "routings": list(ROUTINGS),
        "env_block_m_mult_at_start": env_mult,
        "torch": torch.__version__,
    }
    from types import SimpleNamespace

    setup_env()
    import vllm

    report["vllm"] = vllm.__version__
    report["gpu"] = torch.cuda.get_device_name(0)
    dg = deep_gemm_module()
    report["deep_gemm_module"] = dg.__name__
    cands = []
    for module in (dg, getattr(dg, "mega", None)):
        if module is None:
            continue
        for name in dir(module):
            low = name.lower()
            if "mega" in low and callable(getattr(module, name, None)):
                cands.append((module, name))
    report["mega_entry_points"] = sorted({n for _, n in cands})
    with contextlib.suppress(Exception):
        report["c_entry_points"] = sorted(
            n for n in dir(dg._C) if "mega" in n.lower()
        )
    with contextlib.suppress(Exception):
        report["mega_py_src"] = inspect.getsource(dg.mega.fp8_fp4_mega_moe)
    with contextlib.suppress(Exception):
        report["mega_sig"] = str(inspect.signature(dg.mega.fp8_fp4_mega_moe))
    with contextlib.suppress(Exception):
        report["dg_name"] = dg.__name__
    import importlib

    try:
        standalone = importlib.import_module("deep_gemm")
        report["standalone_dg"] = {
            "name": standalone.__name__,
            "path": getattr(standalone, "__file__", None),
            "same_object": standalone is dg,
        }
    except Exception as exc:  # noqa: BLE001
        report["standalone_dg"] = f"{type(exc).__name__}: {exc}"
    with contextlib.suppress(Exception):
        report["c_sm90_names"] = [n for n in dir(dg._C) if "sm90" in n.lower()]
    with contextlib.suppress(Exception):
        kk = experts._kernel_kwargs
        report["kernel_kwargs_desc"] = f"{type(kk).__name__}: {kk!r}"[:600]

    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=ROWS),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    activation = MegaMoEActivation("relu2")
    weight_format, probe = prepare_format()
    report["format_probe"] = probe
    if weight_format is None:
        log("no fp8_fp4_mega_moe format in this image accepts relu2")
        log(json.dumps(probe["formats"], indent=1))
        RESULT.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=1))
        return 2
    log(f"format passed in: {weight_format.name}")
    norm_eps = 1e-12 if args.mode == "norm" else None
    experts = build_experts(vllm_config, activation, weight_format, norm_eps)
    chosen = experts.weight_format
    report["weight_format"] = {
        "name": chosen.name,
        "kernel": chosen.kernel,
        "mma_type": chosen.mma_type,
        "sm90": bool(getattr(chosen, "sm90", False)),
        "activations": sorted(chosen.activations),
        "hidden_quant": str(chosen.hidden_quant),
    }
    log(f"experts chose: {report['weight_format']}")
    report["block_m_from_mean_tokens"] = bool(
        getattr(experts, "_block_m_from_mean_tokens", False)
    )
    report["block_m_table"] = {}
    report["forward_src"] = ""
    with contextlib.suppress(Exception):
        report["forward_src"] = inspect.getsource(type(experts).forward)
    log(f"block-m hint honoured by the wrapper: {report['block_m_from_mean_tokens']}")
    for line in report["forward_src"].splitlines():
        line = line.strip()
        if line.startswith("def ") or "block" in line or "num_tokens" in line:
            log(f"forward| {line}")

    log("loading random MXFP4 experts through the weight loader")
    cpu_weights = load_weights(experts, args.seed)
    report["l2_activation_scale"] = float(experts.l2_activation_scale)

    # Take over the kernel call so the block-size hint is set at the boundary the
    # engine uses, whatever plumbing this build has inside forward().
    kernel_name = chosen.kernel
    kernel = getattr(dg, kernel_name)
    # The plain entry point asserts arch_major == 10, so on H200 the engine reaches
    # the SM90 build through its own name. Find it instead of assuming it.
    real, real_name = kernel, kernel_name
    if getattr(chosen, "sm90", False):
        picked = [
            (m, n)
            for m, n in cands
            if "sm90" in n.lower() and "fp8_fp4" in n.lower()
        ]
        if picked:
            module, real_name = picked[0]
            real = getattr(module, real_name)
    report["kernel_used"] = real_name
    try:
        params = inspect.signature(real).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_hint = "num_tokens_for_block_m" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    report["kernel_accepts_hint"] = bool(accepts_hint)
    report["kernel_signature"] = str(params)[:2000]
    state = {"hint": None, "seen": [], "override": {}}

    def kernel_proxy(*kargs, **kwargs):
        kwargs.update(state["override"])
        if accepts_hint and state["hint"] is not None:
            kwargs["num_tokens_for_block_m"] = state["hint"]
        state["seen"].append(kwargs.get("num_tokens_for_block_m"))
        state.setdefault("norm_seen", []).append(
            {
                k: (None if v is None else f"{type(v).__name__}{getattr(v, 'shape', '')}")
                for k, v in kwargs.items()
                if "post_expert" in k
            }
        )
        return real(*kargs, **kwargs)

    # forward() may have bound the kernel into its own module namespace, so patch
    # every module that holds a reference to the original function.
    patched = []
    for module in list(sys.modules.values()):
        with contextlib.suppress(Exception):
            if getattr(module, kernel_name, None) is kernel:
                setattr(module, kernel_name, kernel_proxy)
                patched.append(getattr(module, "__name__", "?"))
    setattr(dg, kernel_name, kernel_proxy)
    patched.append(getattr(dg, "__name__", "deep_gemm"))
    report["kernel_patched_modules"] = sorted(set(patched))
    log(f"kernel proxy installed in: {report['kernel_patched_modules']}")
    for hint in HINTS:
        with contextlib.suppress(Exception):
            report["block_m_table"][str(hint)] = int(experts.get_block_m(hint))
    log(f"kernel used: {real_name}, accepts hint: {accepts_hint}")
    log(f"mega entry points: {report['mega_entry_points']}")
    log(f"c entry points: {report.get('c_entry_points')}")
    log(f"dg module: {report.get('dg_name')} standalone: {report.get('standalone_dg')}")
    log(f"mega signature: {report.get('mega_sig')}")
    for line in str(report.get("mega_py_src", "")).splitlines():
        log(f"mega.py| {line.rstrip()}")
    log(f"c sm90 names: {report.get('c_sm90_names')}")
    log(f"kernel kwargs: {report.get('kernel_kwargs_desc')}")
    log(f"expert attrs: {[k for k in vars(experts) if any(t in k for t in ('kernel', 'recipe', 'fast', 'activat'))]}")
    for line in report["forward_src"].splitlines():
        log(f"fwd| {line.rstrip()}")
    log(f"block_m table: {report['block_m_table']}")

    hidden = torch.randn(ROWS, HIDDEN).bfloat16().cuda()
    cases = []
    routes: dict = {}
    report["max_num_tokens"] = int(getattr(experts, "max_num_tokens", ROWS))
    report["has_mean_num_tokens"] = hasattr(experts, "_mean_num_tokens")

    def run_case(label: str, rows: int, route_name: str, hint, ref=None):  # noqa: C901
        weights, ids = routes[(rows, route_name)]
        hidden_rows = hidden[:rows]
        state["hint"] = hint
        state["seen"].clear()
        out = experts(hidden_rows, weights, ids)
        torch.cuda.synchronize()
        stats = time_calls(
            lambda: experts(hidden_rows, weights, ids), iters=args.repeats
        )
        seen = sorted({h for h in state["seen"] if h is not None})
        record = {
            "case": label,
            "rows": rows,
            "routing": route_name,
            "hint_requested": hint,
            "hint_seen_by_kernel": seen,
            "rows_per_expert_mean": float(expert_rows(ids).float().mean()),
            "rows_per_expert_max": int(expert_rows(ids).max()),
            **stats,
        }
        if ref is not None:
            record["numerics"] = compare(out, ref)
        if hint is not None and len(seen) <= 2:
            with contextlib.suppress(Exception):
                from torch.profiler import ProfilerActivity, profile

                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    experts(hidden_rows, weights, ids)
                torch.cuda.synchronize()
                symbols = [
                    e.key
                    for e in prof.key_averages()
                    if "mega_moe" in e.key and "impl" in e.key
                ]
                record["kernel_symbols"] = [x[:190] for x in symbols[:2]]
        cases.append(record)
        log(
            f"{label}: {stats['median_ms']:.3f} ms (min {stats['min_ms']:.3f}) "
            f"hint seen {seen} rows/expert {record['rows_per_expert_mean']:.0f}"
        )
        return out

    # Smoke: find the argument set that lets the SM90 build run at all. The plain
    # call asserts arch_major == 10, so one of the recipe or flag values the
    # wrapper passes is being read as the SM100 path.
    routes[(ROWS, "even")] = routing("even", ROWS)
    _smoke_w, _smoke_ids = routes[(ROWS, "even")]
    smoke = [] if args.mode == "pad" else [{"override": "{}", "ok": True}]
    for variant in () if args.mode == "norm" else (
        {},
        {"recipe": (1, 1, 128)},
        {"fast_math": False},
        {"recipe": (1, 1, 128), "fast_math": False},
        {"post_expert_norm_scales": None, "post_expert_norm_eps": 0.0},
        {"x_bf16": None},
    ):
        state["override"] = variant
        try:
            experts(hidden, _smoke_w, _smoke_ids)
            torch.cuda.synchronize()
            smoke.append({"override": str(variant), "ok": True})
            log(f"smoke ok: {variant}")
        except Exception as exc:  # noqa: BLE001
            smoke.append(
                {"override": str(variant), "ok": False, "error": f"{type(exc).__name__}: {exc}"[:220]}
            )
            log(f"smoke failed: {variant} -> {type(exc).__name__}: {str(exc)[:120]}")
        finally:
            state["override"] = {}
    report["smoke"] = smoke
    working = [row for row in smoke if row["ok"]]
    report["smoke_working"] = working[0]["override"] if working else None
    if not working:
        RESULT.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=1))
        log("no argument set ran the SM90 kernel; wrote the probe report")
        return 3
    state["override"] = (
        eval(working[0]["override"])  # noqa: S307 - our own literal
        if working[0]["override"] != "{}"
        else {}
    )

    if args.mode == "norm":
        report["mode"] = "norm"
        report["post_expert_norm_eps"] = experts.post_expert_norm_eps
        report["fused_shared_experts"] = bool(experts.has_fused_shared_experts)
        table = experts.post_expert_norm_scale
        report["norm_table"] = list(table.shape)
        routes[(ROWS, "even")] = routing("even", ROWS)
        weights, ids = routes[(ROWS, "even")]
        gen = torch.Generator().manual_seed(args.seed + 1)
        base = (0.5 + torch.rand(EXPERTS, HIDDEN, generator=gen)).cuda()
        ref_with = reference(hidden, ids, weights, cpu_weights, norm_scale=base, norm_eps=norm_eps)
        ref_without = reference(hidden, ids, weights, cpu_weights)
        report["ref_gap"] = compare(ref_with, ref_without)
        log(f"references differ: cos {report['ref_gap']['cosine']:.6f}")

        def run_norm(label: str, scale: torch.Tensor, refs: dict) -> None:
            table.data.copy_(scale)
            torch.cuda.synchronize()
            state["norm_seen"] = []
            out = experts(hidden, weights, ids)
            torch.cuda.synchronize()
            seen = state["norm_seen"][-1] if state["norm_seen"] else {}
            stats = time_calls(lambda: experts(hidden, weights, ids), iters=args.repeats)
            record = {
                "case": label,
                "rows": ROWS,
                "norm_kwargs_seen": {k: str(v) for k, v in seen.items()},
                "norm_table_sum": float(table.double().sum().item()),
                **stats,
                "vs": {name: compare(out, ref) for name, ref in refs.items()},
            }
            cases.append(record)
            log(
                f"{label}: {stats['median_ms']:.3f} ms, kernel saw {record['norm_kwargs_seen']}"
            )
            for name, num in record["vs"].items():
                log(
                    f"  vs {name}: cos {num['cosine']:.6f} "
                    f"max_rel {num['max_rel_against_max']:.5f}"
                )

        run_norm("norm-on/base", base, {"fp64-with-norm": ref_with, "fp64-no-norm": ref_without})
        tripled = base * 3.0
        ref_tripled = reference(
            hidden, ids, weights, cpu_weights, norm_scale=tripled, norm_eps=norm_eps
        )
        report["ref_tripled_gap"] = compare(ref_tripled, ref_with)
        run_norm(
            "norm-on/tripled",
            tripled,
            {"fp64-with-norm-tripled": ref_tripled, "fp64-with-norm-base": ref_with},
        )
        report["cases"] = cases
        closest = {
            record["case"]: max(record["vs"].items(), key=lambda kv: kv[1]["cosine"])
            for record in cases
        }
        report["closest_ref"] = {
            case: {"ref": name, "cosine": num["cosine"]} for case, (name, num) in closest.items()
        }
        expect = {
            "norm-on/base": "fp64-with-norm",
            "norm-on/tripled": "fp64-with-norm-tripled",
        }
        applied = all(
            name == expect[case] and num["cosine"] > 0.999
            for case, (name, num) in closest.items()
        )
        report["norm_applied"] = applied
        RESULT.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=1))
        log(f"norm applied by the SM90 kernel: {applied}")
        log(f"wrote {args.json_out}")
        return 0

    # A: the hint sweep at the production row count.
    for route_name in ROUTINGS:
        routes[(ROWS, route_name)] = routing(route_name, ROWS)
        weights, ids = routes[(ROWS, route_name)]
        ref = reference(hidden, ids, weights, cpu_weights)
        for hint in HINTS:
            run_case(f"hint-sweep/{route_name}/hint{hint}", ROWS, route_name, hint)
        report.setdefault("numerics", {})[route_name] = compare(
            run_case(f"hint-sweep/{route_name}/fp64", ROWS, route_name, None), ref
        )

    # B: real rows per expert at one hint, from 256 down to 32. If the clock is
    # flat across this, the kernel is paying for the block, not for the rows.
    for rows in (ROWS, ROWS // 2, ROWS // 4, ROWS // 8):
        route_name = "even"
        routes[(rows, route_name)] = routing(route_name, rows)
        weights, ids = routes[(rows, route_name)]
        ref = reference(hidden[:rows], ids, weights, cpu_weights)
        out = run_case(f"row-sweep/{rows}", rows, route_name, None)
        report.setdefault("row_sweep_numerics", {})[str(rows)] = compare(out, ref)

    report["rows_per_expert"] = {
        f"{rows}/{name}": {
            "mean": float(expert_rows(ids).float().mean()),
            "max": int(expert_rows(ids).max()),
            "min": int(expert_rows(ids).min()),
            "empty": int((expert_rows(ids) == 0).sum()),
        }
        for (rows, name), (_, ids) in routes.items()
    }

    report["cases"] = cases
    RESULT.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(report, indent=1))
    log(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
