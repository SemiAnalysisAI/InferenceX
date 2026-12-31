"""Check a captured Ergo routed-expert dump against the invariants it must hold.

    python3 utils/validate_ergo_router_dump.py /logs/router/ergo-router-dump-c8.npz

Checks, per case file:

- 63 MoE layers and 8 expert ids per row;
- the 8 ids of an unmasked row are distinct;
- every unmasked id is in 0..255 (padding rows carry 255 and must be masked);
- ids are global expert ids, not a rank's local slice: they must not all fall
  inside one contiguous ``num_experts / ranks`` block, and the dump must touch
  a wide set of them;
- a step holds 9 rows per request and 1..conc requests, per real traffic;
- ``accepted_rows - 1`` is the accepted draft-token count, never negative and
  never above the rows forwarded, so acceptance per step is real;
- the step's row mask, draft positions and request index agree;
- the mean acceptance length is close to the published real-acceptance value.

The acceptance check takes an expected mean and tolerance, because the point of
the dump is a specific load, not a benchmark result:

    --expect-accept 4.2 --accept-tol 1.0
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def _block_checks(data, failures: list[str]) -> None:
    """Row layout and step grouping: one contiguous block per request per step."""
    mask = data["row_mask"]
    row_request = data["row_request"]
    draft_position = data["draft_position"]
    for step in range(mask.shape[0]):
        valid = mask[step]
        indices = row_request[step][valid]
        # Each request's rows are one contiguous run starting at draft position 0.
        if indices.size == 0:
            continue
        boundaries = np.flatnonzero(np.diff(indices) != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [indices.size]))
        if len(np.unique(indices[starts])) != len(starts):
            failures.append(f"step {step} has a request in two blocks")
            return
        for start, end in zip(starts, ends):
            if draft_position[step][valid][start:end].tolist() != list(range(end - start)):
                failures.append(f"step {step} block {start} draft positions broken")
                return


def _token_start_checks(data, failures: list[str]) -> None:
    """token_start must advance by exactly the rows accepted in the previous step."""
    present = data["request_present"]
    token_start = data["token_start"]
    accepted = data["accepted_rows"]
    tokens = len(data["request_ids"])
    for request in range(tokens):
        steps = np.flatnonzero(present[:, request])
        for first, second in zip(steps[:-1], steps[1:], strict=True):
            if second != first + 1:
                continue
            expected = int(token_start[first, request]) + int(accepted[first, request])
            if int(token_start[second, request]) != expected:
                failures.append(
                    f"request {request} step {first}->{second}: token_start "
                    f"{int(token_start[second, request])} != {expected}"
                )
                return


def _expert_id_scope_checks(
    data, failures: list[str], max_expert_id: int, rank_count: int
) -> None:
    """Expert ids must be global ids, not per-rank local indices.

    A hidden expert-parallel layout would show up as ids confined to one
    ``num_experts / rank_count`` slice, or as the same small id set on every rank.
    """
    if rank_count <= 0:
        return
    mask = data["row_mask"]
    ids = data["expert_ids"].transpose(2, 0, 1, 3)[mask.transpose(1, 0)]
    if ids.size == 0:
        return
    experts = max_expert_id + 1
    slice_width = -(-experts // rank_count)
    distinct = np.unique(ids)
    if int(distinct.size) and int(distinct.max()) < slice_width:
        failures.append(
            f"expert ids top out at {int(distinct.max())}, inside one rank's "
            f"{slice_width}-id slice of {experts}; these look like per-rank ids"
        )
        return
    # Global ids over a long capture cover most of the table; a per-rank dump
    # would repeat one slice and stay far below it.
    if distinct.size < experts // 2:
        failures.append(
            f"only {distinct.size} distinct expert ids over the dump; a global "
            f"routing dump should reach most of 0..{max_expert_id}"
        )


def check(
    path: str,
    expect_accept: float | None,
    accept_tol: float,
    log_mean_al: float | None = None,
    first_moe_layer: int | None = None,
    expect_layers: int = 63,
    top_k_expected: int = 8,
    max_expert_id: int = 255,
    pad_id: int | None = None,
    layer_note: str = "",
    rank_count: int = 8,
) -> int:
    failures: list[str] = []
    data = np.load(path)
    layers = int(data["meta_num_layers"])
    top_k = int(data["meta_top_k"])
    block = int(data["meta_block"])
    conc = int(data["meta_conc"])
    steps = int(data["meta_num_steps"])

    if layers != expect_layers:
        failures.append(f"layers {layers} != {expect_layers}")
    if top_k != top_k_expected:
        failures.append(f"top_k {top_k} != {top_k_expected}")
    expert_ids = data["expert_ids"]
    mask = data["row_mask"]
    if expert_ids.shape != (steps, layers, block * conc, top_k):
        failures.append(f"expert_ids shape {expert_ids.shape}")

    if pad_id is None:
        pad_id = int(data["meta_pad_expert_id"]) if "meta_pad_expert_id" in data else 255
    real = expert_ids.transpose(2, 0, 1, 3)[mask.transpose(1, 0)]
    padded = expert_ids.transpose(2, 0, 1, 3)[~mask.transpose(1, 0)]
    # Padding rows repeat the dtype's pad value and are masked out, so a pad value that is
    # also a valid expert id (255 for a 256-expert model) costs nothing.
    if padded.size and (padded != pad_id).any():
        failures.append(f"masked rows hold an id other than the pad value {pad_id}")
    if real.size:
        if int(real.max()) > max_expert_id:
            failures.append(f"expert id {int(real.max())} above {max_expert_id}")
        rows = real.reshape(-1, top_k)
        sorted_rows = np.sort(rows, axis=1)
        duplicated = (np.diff(sorted_rows, axis=1) == 0).any(axis=1)
        if duplicated.any():
            failures.append(f"{int(duplicated.sum())} rows repeat an expert id")
        _expert_id_scope_checks(data, failures, max_expert_id, rank_count)

    full = data["step_full"]
    step_rows = data["step_rows"]
    if (step_rows[full] != block * conc).any():
        failures.append("a full step does not hold block*conc rows")
    if (step_rows[~full] > block * conc).any():
        failures.append("a step holds more than block*conc rows")

    present = data["request_present"]
    active = data["step_active"]
    if (present.sum(axis=1) != active).any():
        failures.append("step_active disagrees with the requests marked present")
    if (active < 1).any() or (active > conc).any():
        failures.append("a step holds more than conc requests or none")
    sum_rows = np.where(present, data["rows_per_request"], 0).sum(axis=1)
    if (step_rows != sum_rows).any():
        failures.append("step_rows is not the sum of the rows its requests forwarded")
    rows_per_request = data["rows_per_request"][present]
    accepted = data["accepted_rows"][present]
    drafts = data["accepted_draft_tokens"][present]
    if (rows_per_request < 1).any() or (rows_per_request > block).any():
        failures.append("rows_per_request outside 1..block")
    if (accepted < 1).any():
        failures.append("accepted_rows below 1")
    if (accepted > rows_per_request).any():
        failures.append("accepted_rows above the rows forwarded")
    if not np.array_equal(drafts, np.maximum(accepted - 1, 0)):
        failures.append("accepted_draft_tokens is not accepted_rows - 1")

    # Row-level agreement: draft position is the row's place in the block, and
    # every unmasked row belongs to a present request with enough rows.
    draft_position = data["draft_position"]
    row_request = data["row_request"]
    if (draft_position[mask] < 0).any() or (row_request[mask] < 0).any():
        failures.append("unmasked rows carry a padding position or request")
    if ((~mask) & ((draft_position != -1) | (row_request != -1))).any():
        failures.append("masked rows are not marked with -1")
    for step in range(steps):
        for index in np.unique(row_request[step][mask[step]]):
            rows = np.flatnonzero(row_request[step] == index)
            if draft_position[step, rows].tolist() != list(range(len(rows))):
                failures.append(f"step {step} request {index} draft positions are not 0..n")
                break

    if "row_accepted" in data and "row_offset" in data:
        row_accepted = data["row_accepted"]
        row_offset = data["row_offset"]
        if (row_accepted & ~mask).any():
            failures.append("a masked-out row is marked accepted")
        for step in range(steps):
            for index in np.unique(row_request[step][mask[step]]):
                rows = np.flatnonzero(row_request[step] == index)
                kept = int(data["accepted_rows"][step, index])
                if int(row_offset[step, index]) != int(rows[0]):
                    failures.append(f"step {step} request {index} row_offset is not its first row")
                    break
                if not row_accepted[step, rows[:kept]].all():
                    failures.append(f"step {step} request {index} accepted rows are not marked")
                    break
                if row_accepted[step, rows[kept:]].any():
                    failures.append(f"step {step} request {index} marks a rejected draft as accepted")
                    break
        if (row_offset[~present] != -1).any():
            failures.append("a request absent from a step carries a row offset")
    else:
        failures.append("row_accepted or row_offset missing; regenerate with the current hook")

    _block_checks(data, failures)
    _token_start_checks(data, failures)

    mean_accept = float(accepted.mean()) if accepted.size else float("nan")
    mean_drafts = float(drafts.mean()) if drafts.size else float("nan")
    if expect_accept is not None and not (
        expect_accept - accept_tol <= mean_accept <= expect_accept + accept_tol
    ):
        failures.append(
            f"mean acceptance {mean_accept:.2f} away from {expect_accept:.2f} +- {accept_tol:.2f}"
        )

    meta = {
        key: str(data[f"meta_{key}"])
        for key in (
            "case",
            "image",
            "engine_commit",
            "checkpoint_revision",
            "backend",
            "acceptance",
            "acceptance_mode",
            "warmup_steps_skipped",
            "candidate_steps",
            "rejected_steps",
            "full_steps",
            "vllm_version",
        )
        if f"meta_{key}" in data
    }
    print(f"{path}")
    print(
        f"  steps {steps} ({int(full.sum())} full), layers {layers}, top_k {top_k}, "
        f"conc {conc}, block {block}, requests {len(data['request_ids'])}"
    )
    print(f"  rows per step {int(step_rows.min())}..{int(step_rows.max())}, "
          f"rows per request {int(rows_per_request.min())}..{int(rows_per_request.max())}")
    if "step_active" in data:
        counts = np.bincount(active, minlength=conc + 1)
        histogram = ", ".join(f"{n} reqs: {int(counts[n])}" for n in range(1, conc + 1) if counts[n])
        share = float((active <= 2).mean()) * 100
        print(f"  requests per step: {histogram} ({share:.0f}% of steps hold 1-2)")
    if "meta_prefill_steps" in data:
        print(f"  prefill steps dropped: {int(data['meta_prefill_steps'])}")
    print(f"  accepted rows mean {mean_accept:.2f}, accepted drafts mean {mean_drafts:.2f}")
    if real.size:
        distinct = np.unique(real)
        print(
            f"  expert ids {int(distinct.min())}..{int(distinct.max())}, "
            f"{distinct.size} distinct over {layers} layers (global ids, not per-rank)"
        )
    if log_mean_al is not None:
        delta = (mean_accept - log_mean_al) / log_mean_al * 100 if log_mean_al else float("inf")
        print(f"  server log mean acceptance length {log_mean_al:.2f}, dump {mean_accept:.2f}, "
              f"delta {delta:+.2f}%")
        if abs(delta) > 3.0:
            failures.append(
                f"mean acceptance {mean_accept:.2f} is {delta:+.2f}% from the run log's "
                f"{log_mean_al:.2f} (3% allowed)"
            )
    if layer_note:
        print(f"  layer axis: {layer_note}")
    if first_moe_layer is not None:
        last = first_moe_layer + layers - 1
        print(f"  layer axis 0..{layers - 1} = model layers {first_moe_layer}..{last} "
              f"(is_moe_layer: layer_id >= num_dense_blocks, configs.py:71-72)")
    mode = meta.get("acceptance_mode", "unlabelled")
    if mode == "synthetic":
        print("  acceptance_mode: synthetic -- later tokens follow drafts the model would "
              "have rejected, so expert load can differ from real traffic")
    elif mode != "real":
        print(f"  acceptance_mode: {mode} -- real acceptance is not proven for this dump")
    for key, value in meta.items():
        print(f"  {key}: {value}")
    if failures:
        print("  FAIL")
        for failure in failures:
            print(f"    - {failure}")
        return 1
    print("  ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--expect-accept", type=float, default=None)
    parser.add_argument("--accept-tol", type=float, default=1.0)
    parser.add_argument("--expect-layers", type=int, default=63)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--max-expert-id",
        type=int,
        default=255,
        help="Highest valid logical expert id, 255 for 256 experts.",
    )
    parser.add_argument(
        "--pad-id",
        type=int,
        default=None,
        help="Padding value in expert_ids; defaults to the file's meta_pad_expert_id.",
    )
    parser.add_argument(
        "--rank-count",
        type=int,
        default=8,
        help="Ranks an expert table would be sliced across; 0 skips the global-id check.",
    )
    parser.add_argument(
        "--layer-note",
        default="",
        help="How to read the layer axis, printed with the report.",
    )
    parser.add_argument(
        "--log-mean-al",
        type=float,
        default=None,
        help="Mean acceptance length from the same run's SpecDecoding metrics lines.",
    )
    parser.add_argument(
        "--first-moe-layer",
        type=int,
        default=None,
        help="First MoE layer id (num_dense_blocks); prints the layer-axis mapping.",
    )
    args = parser.parse_args()
    status = 0
    for path in args.paths:
        status |= check(
            path,
            args.expect_accept,
            args.accept_tol,
            args.log_mean_al,
            args.first_moe_layer,
            args.expect_layers,
            args.top_k,
            args.max_expert_id,
            args.pad_id,
            args.layer_note,
            args.rank_count,
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
