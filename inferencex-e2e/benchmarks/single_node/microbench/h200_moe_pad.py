#!/usr/bin/env python3
"""Does the SM90 MegaMoE kernel do work for the empty part of an expert block?

The Ergo prefill step runs 63 MegaMoE launches of `deep_gemm.fp8_fp4_mega_moe`
at 1,024 rows a rank over 32 local experts (256 experts on EP8, top-8 routing),
so a typical expert owns 32 of those rows. The kernel picks a block size from
`deep_gemm.get_block_m_for_mega_moe`, and the recipe multiplies that hint by
`ERGO_MEGAMOE_BLOCK_M_MULT=4.0`, so the kernel plans 4,096-row blocks for
1,024 rows of work.

This measures what that hint costs: same rows, same experts, same weights, only
`num_tokens_for_block_m` changes, plus routing patterns that fill experts
evenly or lopsidedly. Weights are random and identical across experts, so the
FP64 reference for a row is one expert matmul, independent of which expert the
row was routed to; that keeps the numeric check local to one rank while still
exercising the masked, padded path.

No server. Eight ranks, the image's own deep_gemm and vLLM staging kernel.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import traceback
from pathlib import Path

RESULT = Path(os.environ.get("RESULT_DIR", "/workspace/speedbench_results"))

HIDDEN = 8192
INTERMEDIATE = 4096
NUM_EXPERTS = 256
TOP_K = 8


def clean(text: object, limit: int = 400) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()[:limit]


def signature_of(fn: object) -> str:
    try:
        return clean(inspect.signature(fn), 900)
    except (TypeError, ValueError) as exc:
        return f"signature unavailable: {exc}"


def deep_gemm_module():
    """The image's DeepGEMM, however this tag exposes it."""
    try:
        import vllm.third_party.deep_gemm as vendored

        return vendored, "vllm.third_party.deep_gemm"
    except Exception:  # noqa: BLE001
        import deep_gemm as top

        return top, "deep_gemm"


def probe(dg: object, out: dict, world: int) -> None:
    names = [n for n in dir(dg) if not n.startswith("_")]
    out["deep_gemm_version"] = getattr(dg, "__version__", None)
    out["deep_gemm_file"] = getattr(dg, "__file__", None)
    out["callables"] = {
        n: signature_of(getattr(dg, n))
        for n in names
        if any(t in n for t in ("moe", "gemm", "block_m", "sf", "symm"))
        and callable(getattr(dg, n))
    }
    # The block-size table the engine asks for, at the shapes this recipe runs.
    table = []
    getter = getattr(dg, "get_block_m_for_mega_moe", None)
    if getter is None:
        out["notes"].append("get_block_m_for_mega_moe missing")
        return
    sig = inspect.signature(getter)
    out["notes"].append(f"get_block_m_for_mega_moe{sig}")
    params = list(sig.parameters)
    for rows in (28, 128, 512, 1024, 4096, 8192):
        for mult in (1, 2, 4):
            argmap = {
                "group_size": world,
                "num_groups": world,
                "ep_size": world,
                "ep_world_size": world,
                "world_size": world,
                "num_experts": NUM_EXPERTS,
                "num_max_tokens_per_rank": 8192,
                "max_tokens_per_rank": 8192,
                "num_tokens": int(rows * mult),
                "top_k": TOP_K,
                "num_topk": TOP_K,
            }
            args = []
            for p in params:
                if p not in argmap:
                    args = None
                    break
                args.append(argmap[p])
            if args is None:
                out["notes"].append(f"unknown parameter in {params}")
                break
            try:
                table.append(
                    {"rows": rows, "mult": mult, "block_m": int(getter(*args))}
                )
            except Exception as exc:  # noqa: BLE001
                out["notes"].append(f"block_m({rows}x{mult}) failed: {clean(exc)}")
    out["block_m_table"] = table


def build_weights(dg: object, torch: object, n_local: int, seed: int) -> dict:
    """Random MXFP4 experts in the SM90 MegaMoE kernel layout.

    One weight set, copied to all `n_local` experts so the FP64 reference for a
    row does not depend on which expert the router picked.
    """
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        mxfp4_quantize,
    )

    g = torch.Generator(device="cuda").manual_seed(seed)

    def one(n_out: int, n_in: int) -> tuple[object, object]:
        w = torch.randn(n_out, n_in, generator=g, device="cuda", dtype=torch.bfloat16)
        w *= 0.02
        packed, scales = mxfp4_quantize(w)
        return packed, scales

    w13, sf13 = one(2 * INTERMEDIATE, HIDDEN)
    w2, sf2 = one(HIDDEN, INTERMEDIATE)
    w13 = w13.view(torch.int8).repeat(n_local, 1, 1).contiguous()
    w2 = w2.view(torch.int8).repeat(n_local, 1, 1).contiguous()
    sf13 = sf13.repeat(n_local, 1, 1).contiguous()
    sf2 = sf2.repeat(n_local, 1, 1).contiguous()

    def ue8m0_to_float(sf: object) -> object:
        return (sf.to(torch.int32) << 23).view(torch.float32)

    layout = None
    l1 = l2 = None
    if hasattr(dg, "transform_weights_for_mega_moe"):
        s13 = dg.transform_sf_into_required_layout(
            ue8m0_to_float(sf13), 2 * INTERMEDIATE, HIDDEN, (1, 32), n_local
        )
        s2 = dg.transform_sf_into_required_layout(
            ue8m0_to_float(sf2), HIDDEN, INTERMEDIATE, (1, 32), n_local
        )
        l1, l2 = dg.transform_weights_for_mega_moe((w13, s13), (w2, s2))
        layout = "transform_weights_for_mega_moe"
    elif hasattr(dg, "relayout_fp4_weights_for_sm90_mega_moe"):
        l1 = (
            dg.relayout_fp4_weights_for_sm90_mega_moe(w13),
            dg.transform_fp4_sf_for_sm90_mega_moe(sf13, w13),
        )
        l2 = (
            dg.relayout_fp4_weights_for_sm90_mega_moe(w2),
            dg.transform_fp4_sf_for_sm90_mega_moe(sf2, w2),
        )
        layout = "relayout_fp4_for_sm90"
    else:
        raise RuntimeError("no MegaMoE weight layout helper in this deep_gemm")
    return {
        "l1": l1,
        "l2": l2,
        "layout": layout,
        "w13_bf16": None,
        "packed": (w13[:1], sf13[:1], w2[:1], sf2[:1]),
    }


def dequant_reference(torch: object, packed: tuple, x: object) -> object:
    """FP64 reference for one expert on `x` rows, ReLU^2 gated."""
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )

    w13_p, sf13, w2_p, sf2 = packed
    w13 = dequantize_mxfp4_e8m0(w13_p[0], sf13[0], torch.float64)
    w2 = dequantize_mxfp4_e8m0(w2_p[0], sf2[0], torch.float64)
    gated = x.double() @ w13.double().t()
    gate, up = gated.chunk(2, dim=-1)
    # The model is ReLU^2: activation=MegaMoEActivation.RELU2 == 2 in the trace.
    act = torch.relu(gate) ** 2
    return act @ w2.double().t()


def make_routing(torch: object, rows: int, n_local: int, mode: str, start: int) -> object:
    """topk ids over the 256 global experts, shaped [rows, 8].

    Each rank owns a contiguous block of `n_local` experts, so `local` picks
    this rank's own ids and the kernel has all the rows it was given.
    """
    ids = torch.zeros(rows, TOP_K, dtype=torch.int32, device="cuda")
    if mode == "even":
        # Every expert gets exactly rows*8/n_local rows, best case for the kernel.
        slots = rows * TOP_K // n_local
        col = torch.arange(rows * TOP_K, device="cuda") // max(slots, 1)
        ids = (start + col % n_local).to(torch.int32).view(rows, TOP_K)
    elif mode == "random":
        ids = torch.randint(0, n_local, (rows, TOP_K), device="cuda").to(torch.int32) + start
    elif mode == "one":
        ids = torch.full((rows, TOP_K), start, dtype=torch.int32, device="cuda")
    elif mode == "four":
        base = (torch.arange(rows * TOP_K, device="cuda") % 4).to(torch.int32)
        ids = (start + base).view(rows, TOP_K).to(torch.int32)
    elif mode == "eight":
        base = (torch.arange(rows * TOP_K, device="cuda") % 8).to(torch.int32)
        ids = (start + base).view(rows, TOP_K).to(torch.int32)
    else:
        raise ValueError(f"unknown routing mode {mode}")
    return ids.contiguous()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--blocks", type=int, nargs="+", default=[1024, 1920, 2048, 4096])
    parser.add_argument("--routing", nargs="+", default=["even", "random", "one", "four"])
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--probe", action="store_true", help="signatures and the block table only")
    parser.add_argument("--json-out", default=str(RESULT / "h200_moe_pad.json"))
    args = parser.parse_args()

    report: dict = {
        "argv": sys.argv,
        "rows": args.rows,
        "hidden": HIDDEN,
        "intermediate": INTERMEDIATE,
        "num_experts": NUM_EXPERTS,
        "top_k": TOP_K,
        "cases": [],
        "notes": [],
        "failures": [],
        "staging": None,
    }

    import torch
    import torch.distributed as dist

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    n_local = NUM_EXPERTS // world
    report["world"] = world
    report["local_experts"] = n_local
    report["start_idx"] = rank * n_local
    report["torch"] = torch.__version__

    dg, dg_name = deep_gemm_module()
    report["deep_gemm_module"] = dg_name

    if rank == 0:
        probe(dg, report, world)

    if args.probe:
        if rank == 0:
            RESULT.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, indent=1))
            print(json.dumps({k: report[k] for k in ("block_m_table", "notes")}, indent=1))
            for n, s in report["callables"].items():
                print(f"  {n}{s}")
        dist.destroy_process_group()
        return 0

    weights = build_weights(dg, torch, n_local, seed=1234)
    report["weight_layout"] = weights["layout"]
    group = dist.group.WORLD
    symm = None
    buffer_kwargs: dict = {}
    for name, value in (
        ("num_shared_experts", 0),
        ("shared_dtype", None),
        ("mma_type", "fp8_fp4"),
        ("activation", "relu2"),
    ):
        try:
            buffer_kwargs[name] = value
        except Exception:  # noqa: BLE001
            pass
    variants = [
        {k: v for k, v in buffer_kwargs.items() if v is not None},
        {"mma_type": "fp8_fp4"},
        {"activation": "relu2"},
        {},
    ]
    last_exc: Exception | None = None
    for variant in variants:
        try:
            symm = dg.get_symm_buffer_for_mega_moe(
                group, NUM_EXPERTS, 8192, TOP_K, HIDDEN, INTERMEDIATE, **variant
            )
            report["symm_kwargs"] = sorted(variant)
            last_exc = None
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue
    try:
        if symm is None:
            raise last_exc or RuntimeError("no variant accepted")
        report["symm_buffer"] = "ok"
        for attr in ("num_max_tokens_per_rank", "x", "x_sf", "topk_idx", "topk_weights"):
            if hasattr(symm, attr):
                value = getattr(symm, attr)
                report.setdefault("symm_fields", {})[attr] = (
                    tuple(value.shape) if hasattr(value, "shape") else value
                )
    except Exception as exc:  # noqa: BLE001
        report["failures"].append(f"symm buffer: {clean(exc)}\n{traceback.format_exc(limit=3)}")
        if rank == 0:
            RESULT.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, indent=1))
        dist.destroy_process_group()
        return 1

    stage_fn = None
    stage_name = None
    try:
        from vllm.models.deepseek_v4.xpu.model import (
            _stage_deepseek_v4_mega_moe_inputs as stage_fn,
        )

        stage_name = "deepseek_v4.xpu._stage_deepseek_v4_mega_moe_inputs"
    except Exception as exc:  # noqa: BLE001
        report["notes"].append(f"dsv4 staging import failed: {clean(exc)}")
    if stage_fn is None:
        try:
            from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
                prepare_megamoe_inputs as stage_fn,
            )

            stage_name = "deep_gemm_mega_moe.prepare_megamoe_inputs"
        except Exception as exc:  # noqa: BLE001
            report["notes"].append(f"ergo staging import failed: {clean(exc)}")
    report["staging"] = stage_name
    report["staging_signature"] = signature_of(stage_fn) if stage_fn else None

    kernel = getattr(dg, "fp8_fp4_mega_moe", None)
    report["kernel_signature"] = signature_of(kernel) if kernel else None
    if kernel is None:
        report["failures"].append("fp8_fp4_mega_moe missing")
        dist.destroy_process_group()
        return 1
    kernel_params = set(inspect.signature(kernel).parameters)

    def call_kernel(y: object, block_m: int | None) -> None:
        kwargs: dict = {"activation": "relu2", "fast_math": True}
        if "activation" not in kernel_params:
            kwargs.pop("activation")
        if "num_tokens_for_block_m" in kernel_params and block_m is not None:
            kwargs["num_tokens_for_block_m"] = block_m
        kernel(y, weights["l1"], weights["l2"], symm, **kwargs)

    def stage(x: object, ids: object, wts: object, rows: int) -> None:
        xa = symm.x[:rows]
        xsf = symm.x_sf[:rows] if getattr(symm, "x_sf", None) is not None else None
        idx = symm.topk_idx[:rows]
        tw = symm.topk_weights[:rows]
        stage_fn(x, wts, ids, xa, xsf, idx, tw)

    ref_done = False
    for mode in args.routing:
        ids = make_routing(torch, args.rows, n_local, mode, rank * n_local)
        wts = torch.full((args.rows, TOP_K), 1.0 / TOP_K, device="cuda", dtype=torch.float32)
        x = torch.randn(args.rows, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.05
        # Same rows on every rank: the reference is per-row and rank-local.
        dist.broadcast(x, src=0)
        stage(x, ids, wts, args.rows)
        y = torch.empty(args.rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
        for block in args.blocks:
            if "num_tokens_for_block_m" not in kernel_params and block != args.blocks[0]:
                break
            try:
                for _ in range(args.warmup):
                    call_kernel(y, block)
                torch.cuda.synchronize()
                start = torch.cuda.Event(True)
                end = torch.cuda.Event(True)
                start.record()
                for _ in range(args.reps):
                    call_kernel(y, block)
                end.record()
                torch.cuda.synchronize()
                ms = start.elapsed_time(end) / args.reps
                case = {
                    "routing": mode,
                    "block_m": block,
                    "rows": args.rows,
                    "ms": round(ms, 4),
                    "us_per_row": round(ms * 1000.0 / args.rows, 3),
                }
                if not ref_done:
                    per_expert = {}
                    counts = torch.bincount((ids - rank * n_local).flatten().long(), minlength=n_local)
                    per_expert = {
                        "min": int(counts.min()),
                        "max": int(counts.max()),
                        "mean": round(float(counts.float().mean()), 2),
                        "nonzero": int((counts > 0).sum()),
                    }
                    case["rows_per_expert"] = per_expert
                if rank == 0:
                    report["cases"].append(case)
                if not ref_done:
                    ref = dequant_reference(torch, weights["packed"], x.float())
                    got = y.double()
                    diff = (got - ref).abs()
                    scale = ref.abs().clamp_min(1e-9)
                    report["numeric"] = {
                        "routing": mode,
                        "max_abs": float(diff.max()),
                        "max_rel": float((diff / scale).max()),
                        "ref_abs_mean": float(ref.abs().mean()),
                        "nan": int(torch.isnan(got).sum()),
                    }
                    ref_done = True
            except Exception as exc:  # noqa: BLE001
                if rank == 0:
                    report["failures"].append(
                        f"{mode} block {block}: {clean(exc)}\n{traceback.format_exc(limit=3)}"
                    )
                break

    if rank == 0:
        RESULT.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=1))
        print(f"wrote {args.json_out}")
        for case in report["cases"]:
            print(
                f"  {case['routing']:>7} block {case['block_m']:>5} "
                f"{case['ms']:.3f} ms  {case['us_per_row']:.2f} us/row"
            )
        if "numeric" in report:
            print("numeric", json.dumps(report["numeric"]))
        for failure in report["failures"]:
            print("FAILED", failure)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
