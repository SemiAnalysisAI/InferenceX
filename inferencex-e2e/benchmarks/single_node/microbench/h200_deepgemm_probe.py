#!/usr/bin/env python3
"""Read what the image's DeepGEMM and vLLM MoE paths expose, before timing anything.

No GPU work beyond device queries. The MoE prefill microbenchmark needs real
argument lists for the fused-MoE kernel and the block-size knob it sweeps, and
those differ between DeepGEMM tags. Printing them from inside the image beats
guessing a signature and paying a queue wait to find out.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
import traceback
from pathlib import Path

RESULT = Path(os.environ.get("RESULT_DIR", "/workspace/speedbench_results"))
REPORT = RESULT / "h200_deepgemm_probe.json"


def clean(text: object, limit: int = 400) -> str:
    out = re.sub(r"\s+", " ", str(text)).strip()
    return out[:limit]


def module_report() -> dict:
    import deep_gemm

    report: dict = {
        "deep_gemm_file": getattr(deep_gemm, "__file__", None),
        "deep_gemm_version": getattr(deep_gemm, "__version__", None),
        "submodules": [],
        "callables": {},
        "notes": [],
    }
    path = Path(report["deep_gemm_file"] or ".")
    report["submodules"] = sorted(
        p.name for p in path.parent.glob("*.py")
    )[:60]
    for name in sorted(dir(deep_gemm)):
        if name.startswith("_"):
            continue
        obj = getattr(deep_gemm, name)
        if not callable(obj):
            continue
        if "moe" not in name and "gemm" not in name:
            continue
        try:
            report["callables"][name] = clean(inspect.signature(obj), 700)
        except (TypeError, ValueError) as exc:
            report["callables"][name] = f"signature unavailable: {exc}"
    return report


def vllm_report() -> dict:
    import vllm

    out: dict = {
        "vllm_version": getattr(vllm, "__version__", None),
        "vllm_file": getattr(vllm, "__file__", None),
        "env": {},
        "block_size_hits": [],
        "deep_gemm_hits": [],
    }
    try:
        from vllm import envs

        for key in dir(envs):
            if not key.isupper():
                continue
            if not any(tag in key for tag in ("MOE", "DEEP_GEMM", "BLOCK")):
                continue
            try:
                out["env"][key] = clean(getattr(envs, key), 120)
            except Exception as exc:  # noqa: BLE001
                out["env"][key] = f"unreadable: {exc}"
    except Exception as exc:  # noqa: BLE001
        out["env"] = {"error": clean(exc)}
    root = Path(out["vllm_file"] or ".").parent
    patterns = {
        "block_size_hits": re.compile(r"\bBLOCK_[NMK]\b|\bblock_[nmk]\b"),
        "deep_gemm_hits": re.compile(r"deep_gemm\."),
    }
    for key, pattern in patterns.items():
        for path in list(root.rglob("*.py")):
            if "test" in path.parts:
                continue
            try:
                lines = path.read_text(errors="ignore").splitlines()
            except OSError:
                continue
            for number, line in enumerate(lines, 1):
                if pattern.search(line):
                    out[key].append(f"{path.relative_to(root)}:{number}: {clean(line, 160)}")
                    if len(out[key]) >= 80:
                        break
            if len(out[key]) >= 80:
                break
    return out


def main() -> int:
    report: dict = {"device": {}, "deep_gemm": {}, "vllm": {}, "failures": []}
    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["device"] = {
                "name": props.name,
                "sm": f"{props.major}.{props.minor}",
                "sms": props.multi_processor_count,
                "memory_gib": round(props.total_memory / 2**30, 1),
            }
            report["device_count"] = torch.cuda.device_count()
    except Exception as exc:  # noqa: BLE001
        report["failures"].append(f"torch: {clean(exc)}")

    try:
        report["deep_gemm"] = module_report()
    except Exception as exc:  # noqa: BLE001
        report["failures"].append(f"deep_gemm: {clean(exc)}\n{traceback.format_exc(limit=2)}")

    try:
        report["vllm"] = vllm_report()
    except Exception as exc:  # noqa: BLE001
        report["failures"].append(f"vllm: {clean(exc)}\n{traceback.format_exc(limit=2)}")

    RESULT.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1))
    print(f"report {REPORT}")
    print(f"torch {report.get('torch')} cuda {report.get('cuda')} device {report['device'].get('name')}")
    print(f"deep_gemm version {report['deep_gemm'].get('deep_gemm_version')} at {report['deep_gemm'].get('deep_gemm_file')}")
    for name, sig in report["deep_gemm"].get("callables", {}).items():
        print(f"  {name}{sig}")
    for entry in report["vllm"].get("block_size_hits", [])[:20]:
        print(f"  block {entry}")
    for failure in report["failures"]:
        print(f"FAILED {failure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
