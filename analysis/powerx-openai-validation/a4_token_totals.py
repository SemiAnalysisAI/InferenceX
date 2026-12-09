# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""A4: compare each AgentX row's server token totals with its client request records."""

from collections import Counter
from collections.abc import Callable

import matplotlib.pyplot as plt
from common import HERE, get_json, write_csv
from matplotlib.ticker import FormatStrFormatter

TOLERANCE = 0.02
REPORTED = ("447344", "448925", "448724")
ENERGY_CHECKS = (  # stored metric, its energy numerator, its client-record denominator
    ("joules_per_successful_query", "total_gpu_energy_j", lambda c: c["requests"]),
    ("joules_per_input_token", "total_gpu_energy_j", lambda c: c["client_prompt"]),
    ("joules_per_output_token", "total_gpu_energy_j", lambda c: c["client_generation"]),
    (
        "joules_per_total_token",
        "total_gpu_energy_j",
        lambda c: c["client_prompt"] + c["client_generation"],
    ),
    ("prefill_joules_per_input_token", "prefill_gpu_energy_j", lambda c: c["client_prompt"]),
    ("decode_joules_per_output_token", "decode_gpu_energy_j", lambda c: c["client_generation"]),
)
CSV_COLUMNS = (
    "id", "date", "hardware", "framework", "model", "conc", "disagg", "prefill_workers",
    "prefill_gpus", "decode_workers", "decode_gpus", "decode_hosts", "router", "power_valid",
    "snapshot", "ratio_prompt", "ratio_generation", "pattern",
)  # fmt: skip


def fetch_rows() -> tuple[list[dict], int]:
    """Latest snapshot of every model plus the AgentX history; returns AgentX rows and the single-turn count."""
    availability = get_json("/api/v1/availability")
    rows: dict[str, dict] = {}
    for model in sorted({a["model"] for a in availability}):
        for row in get_json("/api/v1/benchmarks", {"model": model}):
            rows.setdefault(str(row["id"]), row | {"snapshot": "latest"})
    for model in sorted(
        {a["model"] for a in availability if a["benchmark_type"] == "agentic_traces"}
    ):
        history = get_json(
            "/api/v1/benchmarks/history", {"model": model, "benchmarkType": "agentic_traces"}
        )
        for row in history:
            rows.setdefault(str(row["id"]), row | {"snapshot": "history"})
    single_turn = [r for r in rows.values() if r["benchmark_type"] == "single_turn"]
    assert not any("total_prompt_tokens" in r["metrics"] for r in single_turn)
    return [r for r in rows.values() if r["benchmark_type"] == "agentic_traces"], len(single_turn)


def pattern(ratio_prompt: float, ratio_generation: float) -> str:
    prompt_matches, generation_matches = (
        abs(r - 1) <= TOLERANCE for r in (ratio_prompt, ratio_generation)
    )
    prompt_doubled, generation_doubled = (
        r >= 2 * (1 - TOLERANCE) for r in (ratio_prompt, ratio_generation)
    )
    if prompt_matches and generation_matches:
        return "match"
    if ratio_generation < 1 - TOLERANCE:
        return "generation<1"
    if prompt_doubled and generation_doubled:
        return "2x/2x"
    if prompt_doubled and generation_matches:
        return "2x/1x"
    return "above"


def reads_token_totals_for_input_share(row: dict) -> bool:
    """Whether the app's input-share fallback (measuredInputShare in chip-basis.ts returns null) is reached."""
    m = row["metrics"]
    scale_in = scale_out = 1.0
    if row["disagg"]:
        assert (
            row["prefill_num_workers"] > 0 and row["decode_num_workers"] > 0
        )  # pool sizes are recorded
        chips = row["num_prefill_gpu"] + row["num_decode_gpu"]
        scale_in, scale_out = row["num_prefill_gpu"] / chips, row["num_decode_gpu"] / chips
    for a, b in ((scale_in, scale_out), (1.0, 1.0)):
        rate_sum = m["input_tput_per_gpu"] * a + m["output_tput_per_gpu"] * b
        if m["tput_per_gpu"] > 0 and rate_sum > 0 and abs(rate_sum / m["tput_per_gpu"] - 1) <= 0.01:
            return False
    return True


def compare(row: dict) -> dict | None:
    m = row["metrics"]
    requests = m.get("total_requests_completed")
    if not requests or "mean_input_tokens" not in m or "total_prompt_tokens" not in m:
        return None
    c = {
        "requests": requests,
        "client_prompt": requests * m["mean_input_tokens"],
        "client_generation": requests * m["mean_output_tokens_actual"],
    }
    c["ratio_prompt"] = m["total_prompt_tokens"] / c["client_prompt"]
    c["ratio_generation"] = m["total_generation_tokens"] / c["client_generation"]
    workers = row["workers"] or []
    power_valid = m.get("power_valid") == 1 and m.get("power_metric_schema_version") == 2
    return c | {
        "id": str(row["id"]),
        "date": row["date"],
        "hardware": row["hardware"],
        "framework": row["framework"],
        "model": row["model"],
        "conc": row["conc"],
        "disagg": row["disagg"],
        "prefill_workers": row["prefill_num_workers"],
        "prefill_gpus": row["num_prefill_gpu"],
        "decode_workers": row["decode_num_workers"],
        "decode_gpus": row["num_decode_gpu"],
        "decode_hosts": len({h for w in workers if w["role"] == "decode" for h in w["hosts"]})
        or "",
        "router": m.get("router_name", ""),
        "power_valid": power_valid,
        "snapshot": row["snapshot"],
        "total_prompt_tokens": m["total_prompt_tokens"],
        "total_generation_tokens": m["total_generation_tokens"],
        "input_share_fallback": reads_token_totals_for_input_share(row),
        "pattern": pattern(c["ratio_prompt"], c["ratio_generation"]),
        # Each stored rate times its client-record denominator, over the stored numerator: 1.0 when consistent.
        "throughput_check": m["input_tput_tps"] * m["duration_seconds"] / c["client_prompt"],
        "energy_checks": {
            metric: m[metric] * denominator(c) / m[energy]
            for metric, energy, denominator in ENERGY_CHECKS
            if power_valid and metric in m
        },
    }


def print_counts(title: str, rows: list[dict], key: Callable[[dict], tuple]) -> None:
    counts = Counter(key(r) for r in rows)
    print(f"\n{title}")
    for group, count in sorted(counts.items(), key=lambda item: [str(part) for part in item[0]]):
        print(f"  {count:5d}  " + "  ".join(str(part) for part in group))


def plot(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    for disagg, color, marker in ((False, "#257de0", "o"), (True, "#f47230", "^")):
        group = [r for r in rows if r["disagg"] is disagg and r["ratio_generation"] > 0.05]
        ax.scatter(
            [r["ratio_prompt"] for r in group],
            [r["ratio_generation"] for r in group],
            s=14, color=color, marker=marker, alpha=0.5, linewidths=0,
            label=f"{'disaggregated' if disagg else 'aggregated'} ({len(group)} rows)",
        )  # fmt: skip
    for r in rows:
        if r["id"] in REPORTED:
            ax.annotate(
                r["id"], (r["ratio_prompt"], r["ratio_generation"]), xytext=(8, -14),
                textcoords="offset points", fontsize=8, color="#191919",
                arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.6},
            )  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FormatStrFormatter("%g"))
    ax.axvline(1, color="#666666", lw=0.6)
    ax.axhline(1, color="#666666", lw=0.6)
    ax.grid(color="#e5e5e5", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("total_prompt_tokens / (requests x mean input tokens)")
    ax.set_ylabel("total_generation_tokens / (requests x mean output tokens)")
    ax.set_title("AgentX rows: server token totals over client record totals", fontsize=10)
    ax.text(
        0.99, 0.01, "Public API rows, latest + history; rows with a generation ratio under 0.05 not drawn",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#666666",
    )  # fmt: skip
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    (HERE / "plots").mkdir(exist_ok=True)
    fig.savefig(HERE / "plots" / "a4_token_total_ratios.png", bbox_inches="tight")


def main() -> None:
    agentic, single_turn_count = fetch_rows()
    rows = [c for c in map(compare, agentic) if c]
    mismatched = sorted((r for r in rows if r["pattern"] != "match"), key=lambda r: int(r["id"]))
    print(f"single-turn rows: {single_turn_count}, none carries total_prompt_tokens")
    print(
        f"AgentX rows: {len(agentic)}, comparable: {len(rows)}, outside +-{TOLERANCE:.0%}: {len(mismatched)}"
    )
    for tolerance in (0.001, 0.1):
        outside = sum(
            max(abs(r["ratio_prompt"] - 1), abs(r["ratio_generation"] - 1)) > tolerance
            for r in rows
        )
        print(f"  outside +-{tolerance:.1%}: {outside}")

    print("\nReported ids")
    for r in rows:
        if r["id"] in REPORTED:
            print(
                f"  {r['id']}  {r['hardware']} {r['framework']}  requests {r['requests']:,}  "
                f"client prompt {r['client_prompt']:,.0f}  server {r['total_prompt_tokens']:,}  "
                f"ratio {r['ratio_prompt']:.4f} | client generation {r['client_generation']:,.0f}  "
                f"server {r['total_generation_tokens']:,}  ratio {r['ratio_generation']:.4f}"
            )

    aggregated_vllm = [r for r in rows if r["framework"] == "vllm" and not r["disagg"]]
    for title, group, key in (
        (
            "By pattern, power validity, snapshot",
            rows,
            lambda r: (r["pattern"], f"power_valid={r['power_valid']}", r["snapshot"]),
        ),
        (
            "By framework, disaggregated, pattern",
            rows,
            lambda r: (r["framework"], r["disagg"], r["pattern"]),
        ),
        ("By month, pattern", rows, lambda r: (r["date"][:7], r["pattern"])),
        ("By hardware, pattern", rows, lambda r: (r["hardware"], r["pattern"])),
        (
            "Aggregated vLLM by router, pattern",
            aggregated_vllm,
            lambda r: (r["router"] or "no router", r["pattern"]),
        ),
    ):
        print_counts(title, group, key)
    print_counts(
        "Disaggregated rows with worker hosts: decode workers / decode hosts, generation ratio",
        [r for r in rows if r["disagg"] and r["decode_hosts"]],
        lambda r: (
            r["framework"],
            f"{r['decode_workers']}/{r['decode_hosts']}",
            f"{r['ratio_generation']:.2f}",
        ),
    )

    valid = [r for r in rows if r["power_valid"]]
    print(
        f"\nPower-valid rows: {len(valid)}; stored J metric x client-record denominator / stored energy"
    )
    for metric, _, _ in ENERGY_CHECKS:
        checks = [r["energy_checks"][metric] for r in valid if metric in r["energy_checks"]]
        print(f"  {metric}: {len(checks)} rows, min {min(checks):.4f}  max {max(checks):.4f}")
    off = [r for r in rows if abs(r["throughput_check"] - 1) > 1e-3]
    print(
        f"input_tput_tps x duration_seconds / client prompt tokens: within 0.1% on {len(rows) - len(off)} rows, "
        f"off on {len(off)} {dict(Counter((r['hardware'], r['power_valid']) for r in off))}"
    )
    fallback = [r for r in rows if r["input_share_fallback"]]
    print(f"rows where the app reads the token totals for the input share: {len(fallback)}")

    print("\nMismatched power-valid rows in the latest snapshot")
    for r in mismatched:
        if r["power_valid"] and r["snapshot"] == "latest":
            print(
                f"  {r['id']}  {r['date']}  {r['hardware']:12s} {r['framework']:14s} {r['model']:16s}"
                f" conc {r['conc']:<6d} prompt {r['ratio_prompt']:.3f}  generation {r['ratio_generation']:.3f}"
                f"  {r['pattern']}"
            )

    write_csv("rows/a4_mismatched_rows", mismatched, CSV_COLUMNS)
    plot(rows)


if __name__ == "__main__":
    main()
