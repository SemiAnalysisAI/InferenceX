"""Distinct experts per rank and rows per expert, from a routing dump.

Reads the ``.npz`` written by ``ergo_router_dump.py`` and answers the two
questions the MoE timing needs:

- how many distinct experts each rank actually reads per layer per step, with
  the busiest rank and the tail, and
- how many rows land on each expert, so an imbalance can be told apart from a
  uniform load.

Expert placement is the published EP8 layout: rank ``r`` owns the contiguous
block of expert ids ``[r * E / R, (r + 1) * E / R)``. Rows are the rows the
engine forwarded, including rejected draft rows, because those load experts
too. Use ``--accepted-only`` to reproduce the old, understated view.

Usage:
    python3 distinct_experts.py dump.npz [--ranks 8] [--experts 256]
                                        [--accepted-only] [--json]
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def _percentiles(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(values, 50)), float(np.percentile(values, 90)))


def summarise(path: str, ranks: int, experts: int, accepted_only: bool) -> dict:
    data = np.load(path, allow_pickle=False)
    ids = data["expert_ids"]
    row_mask = data["row_mask"].astype(bool)
    if accepted_only:
        row_mask = row_mask & data["row_accepted"].astype(bool)

    steps, layers = ids.shape[0], ids.shape[1]
    per_rank = experts // ranks
    blocked = ranks > 1 and per_rank * ranks == experts

    distinct = np.zeros((steps, ranks), dtype=np.int32)
    rows_per_expert = np.zeros((steps, experts), dtype=np.int32)
    step_rows = np.zeros(steps, dtype=np.int32)

    for step in range(steps):
        live = row_mask[step]
        step_rows[step] = int(live.sum())
        if not live.any():
            continue
        ids_step = ids[step][:, live, :].reshape(layers, -1)
        counts = np.bincount(ids_step.reshape(-1), minlength=experts)
        rows_per_expert[step] = counts
        if blocked:
            for rank in range(ranks):
                lo, hi = rank * per_rank, (rank + 1) * per_rank
                local = ids_step - lo
                in_block = (local >= 0) & (local < per_rank)
                # distinct local experts present in each layer, averaged over layers
                per_layer = [
                    np.unique(local[layer][in_block[layer]]).size for layer in range(layers)
                ]
                distinct[step, rank] = int(round(float(np.mean(per_layer))))
        else:
            # no expert parallelism: every rank reads every expert
            distinct[step] = int(np.unique(ids_step).size)

    live_steps = step_rows > 0
    mean_per_rank = distinct[live_steps].mean(axis=0) if live_steps.any() else np.zeros(ranks)
    busiest = int(np.argmax(mean_per_rank)) if ranks else 0
    busiest_series = distinct[live_steps, busiest] if live_steps.any() else np.array([])
    p50, p90 = _percentiles(busiest_series.astype(float))

    # rows per expert, per rank, over the steps that carried rows
    rank_rows = rows_per_expert[live_steps]
    rank_stats = []
    for rank in range(ranks):
        if blocked:
            lo, hi = rank * per_rank, (rank + 1) * per_rank
        else:
            lo, hi = 0, experts
        block = rank_rows[:, lo:hi]
        if block.size == 0:
            rank_stats.append({"rank": rank, "p50": 0.0, "p90": 0.0, "max": 0})
            continue
        flat = block.reshape(-1).astype(float)
        q50, q90 = _percentiles(flat)
        rank_stats.append(
            {"rank": rank, "p50": q50, "p90": q90, "max": int(block.max())}
        )

    return {
        "path": path,
        "steps": steps,
        "layers": layers,
        "top_k": int(ids.shape[-1]),
        "ranks": ranks,
        "experts": experts,
        "accepted_only": accepted_only,
        "step_rows_mean": float(step_rows[live_steps].mean()) if live_steps.any() else 0.0,
        "step_rows_max": int(step_rows.max()),
        "distinct_mean_per_rank": [round(float(v), 2) for v in mean_per_rank],
        "busiest_rank": busiest,
        "busiest_distinct_p50": round(p50, 2),
        "busiest_distinct_p90": round(p90, 2),
        "distinct_max_any_rank": int(distinct.max()) if distinct.size else 0,
        "rows_per_expert": rank_stats,
        "prefill_steps": int(np.asarray(data["prefill_steps"]).item())
        if "prefill_steps" in data
        else None,
        "case": str(np.asarray(data["case"]).item()) if "case" in data else None,
        "conc": int(np.asarray(data["conc"]).item()) if "conc" in data else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump")
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--accepted-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    out = summarise(args.dump, args.ranks, args.experts, args.accepted_only)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0

    print(f"{out['case']} conc={out['conc']} steps={out['steps']} layers={out['layers']}")
    print(
        f"rows/step mean {out['step_rows_mean']:.1f} max {out['step_rows_max']}"
        f"  prefill steps skipped {out['prefill_steps']}"
    )
    print("distinct experts per rank per layer, mean over steps:")
    print("  " + " ".join(f"r{r}={v:.1f}" for r, v in enumerate(out["distinct_mean_per_rank"])))
    print(
        f"busiest rank {out['busiest_rank']}: p50 {out['busiest_distinct_p50']}"
        f" p90 {out['busiest_distinct_p90']} max {out['distinct_max_any_rank']}"
    )
    print("rows per expert within rank: p50 / p90 / max")
    for row in out["rows_per_expert"]:
        print(f"  r{row['rank']}: {row['p50']:.1f} / {row['p90']:.1f} / {row['max']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
