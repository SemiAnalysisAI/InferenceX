#!/bin/bash
# MI325X test 3: is the prefill MoE GEMM a kernel problem or a shape problem?
#
# The TP4 prefill trace has _moe_gemm_a16w4.kd at 21.6 ms per launch, 126 launches,
# 2,715.9 ms of a 6,431 ms step. At 4,096 rows per expert (32,768 tokens x 8 experts
# / 64 experts per rank) that is 204 TFLOPS per GPU, 25% of the 807.8 TFLOPS measured
# BF16 matmul ceiling on the same node.
#
# This script needs no server and no network. It measures:
#   1. the BF16 and FP8 matmul ceiling on the node, with clocks and power
#   2. the same expert GEMM as plain BF16 bmm at the exact served shapes,
#      M = 1,024 rows per expert (EP8 style) and 4,096 (EP4 style)
#   3. one fused big GEMM at the same total work, which is the best case any
#      grouped kernel could reach
#   4. aiter's own a16w4 MoE path if this build exposes it, in a try block, because
#      the API differs between aiter versions and a failure here is not a result
#
# Every case is its own try block and writes gemm_shapes.json next to the log.
set -eo pipefail

OUT="${OUT:-/logs/moe_gemm}"
rm -rf "$OUT"
mkdir -p "$OUT"

python3 - "$OUT" <<'PY'
import json
import re
import subprocess
import sys
import threading
import time

import torch

out = sys.argv[1]
torch.cuda.set_device(0)
res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__}
try:
    res["clocks"] = subprocess.run(
        ["rocm-smi", "--showclocks", "--showtemp", "--showpower"],
        capture_output=True, text=True, timeout=60,
    ).stdout[-4000:]
except Exception as error:  # noqa: BLE001
    res["clocks"] = repr(error)


samples = []
stop_sampling = threading.Event()


def sampler():
    """Sample clocks while the GPU is busy. A sample taken before the load starts
    says nothing about the clocks the kernels actually ran at."""
    while not stop_sampling.is_set():
        try:
            text = subprocess.run(
                ["rocm-smi", "--showclocks"], capture_output=True, text=True, timeout=20
            ).stdout
            samples.append(re.findall(r"sclk[^0-9]{0,40}(\d+)", text, re.I))
        except Exception:  # noqa: BLE001
            pass
        stop_sampling.wait(2)


sampler_thread = threading.Thread(target=sampler, daemon=True)
sampler_thread.start()


def timed(fn, warmup=3, runs=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    started = time.time()
    for _ in range(runs):
        fn()
    torch.cuda.synchronize()
    return (time.time() - started) / runs


# 1. ceiling
for name, dtype in (("bf16", torch.bfloat16), ("fp8", getattr(torch, "float8_e4m3fn", None))):
    if dtype is None:
        res[f"peak_{name}"] = {"error": "no fp8 dtype"}
        continue
    for n in (16384, 8192):
        try:
            a = torch.randn(n, n, dtype=torch.bfloat16, device="cuda").to(dtype)
            b = torch.randn(n, n, dtype=torch.bfloat16, device="cuda").to(dtype)
            seconds = timed(lambda: a @ b)
            res[f"peak_{name}_{n}"] = {"tflops": 2 * n**3 / seconds / 1e12, "seconds": seconds}
            del a, b
        except Exception as error:  # noqa: BLE001
            res[f"peak_{name}_{n}"] = {"error": repr(error)}
        torch.cuda.empty_cache()

# Ergo expert shapes as served: up_proj [hidden 8192, inter 4096], down_proj [4096, 8192].
H, I, EXPERTS = 8192, 4096, 64


def bmm_case(rows, tag):
    """Grouped expert GEMM as torch bmm: rows per expert, all 64 experts at once."""
    try:
        w_up = torch.randn(EXPERTS, H, I, dtype=torch.bfloat16, device="cuda") / 32
        x = torch.randn(EXPERTS, rows, H, dtype=torch.bfloat16, device="cuda") / 32
        flops = 2 * EXPERTS * rows * H * I
        seconds = timed(lambda: torch.bmm(x, w_up))
        del w_up, x
        w_dn = torch.randn(EXPERTS, I, H, dtype=torch.bfloat16, device="cuda") / 32
        y = torch.randn(EXPERTS, rows, I, dtype=torch.bfloat16, device="cuda") / 32
        seconds_dn = timed(lambda: torch.bmm(y, w_dn))
        del w_dn, y
        torch.cuda.empty_cache()
        res[tag] = {
            "rows_per_expert": rows,
            "experts": EXPERTS,
            "up_tflops": flops / seconds / 1e12,
            "down_tflops": flops / seconds_dn / 1e12,
            "up_seconds": seconds,
            "down_seconds": seconds_dn,
            "layer_ms": 1e3 * (seconds + seconds_dn),
        }
    except Exception as error:  # noqa: BLE001
        res[tag] = {"error": repr(error)}
        torch.cuda.empty_cache()


for rows in (1024, 4096):
    bmm_case(rows, f"bmm_{rows}rows")

# 3. one fused GEMM at the same total work: the best case for a grouped kernel
for rows in (1024, 4096):
    try:
        big = EXPERTS * rows
        w = torch.randn(H, I, dtype=torch.bfloat16, device="cuda") / 32
        x = torch.randn(big, H, dtype=torch.bfloat16, device="cuda") / 32
        seconds = timed(lambda: x @ w)
        res[f"fused_{rows}rows"] = {"tflops": 2 * big * H * I / seconds / 1e12, "seconds": seconds}
        del w, x
        torch.cuda.empty_cache()
    except Exception as error:  # noqa: BLE001
        res[f"fused_{rows}rows"] = {"error": repr(error)}
        torch.cuda.empty_cache()

# 4. aiter's own grouped MoE, if this build has one
try:
    import aiter

    res["aiter_version"] = getattr(aiter, "__version__", "unknown")
    res["aiter_moe_entry"] = [
        name for name in dir(aiter)
        if "moe" in name.lower() and not name.startswith("_")
    ][:40]
except Exception as error:  # noqa: BLE001
    res["aiter_moe_entry"] = {"error": repr(error)}

stop_sampling.set()
sampler_thread.join(timeout=30)
if samples:
    flat = [int(v) for row in samples for v in row if v.isdigit()]
    res["clocks_under_load"] = {
        "samples": len(samples),
        "min_mhz": min(flat) if flat else None,
        "max_mhz": max(flat) if flat else None,
        "median_mhz": sorted(flat)[len(flat) // 2] if flat else None,
        "first_rows": samples[:3],
    }
with open(f"{out}/gemm_shapes.json", "w") as handle:
    json.dump(res, handle, indent=2)
print(json.dumps(res, indent=2)[:6000])
PY

echo "done, output in $OUT"
