#!/usr/bin/env python3
"""The EP sweep driver: case identity, the sampling passes and the result document."""
from __future__ import annotations

import argparse
import datetime as _dt
from dataclasses import dataclass, field
import json
import math
import os
import re
import statistics

from ep_oracle import (
    MODE_ALLOWED_SEMANTICS,
    ORACLE_CHECKS,
    ORACLE_MODELED_CONTRACTS,
    chain_output_matches,
    run_expert_oracle,
)
import gpu_clocks

_CASE_ID = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
_NON_SLUG = re.compile(r"[^a-z0-9]+")


def is_case_id(value) -> bool:
    return bool(isinstance(value, str) and _CASE_ID.fullmatch(value))


def slug_id(parts) -> str:
    values = [_NON_SLUG.sub("-", str(part).lower()).strip("-") for part in parts]
    if not all(values):
        raise ValueError("case ID contains an empty factor")
    return "-".join(values)


def case_id(sku: str, case: dict) -> str:
    return slug_id((
        sku, case["backend"], case["workload"], case["mode"], case["phase"],
        f"ep{int(case['ep'])}", case["routing"], case["precision"],
    ))


# Workload and timing values arrive from configs/sweep.json through the matrix.
CONDITIONING_ROUNDS_PER_SHAPE = 8


def logical_byte_provenance(logical_copies: int, hidden: int, value_bytes: int = 2,
                            scale_bytes_per_copy: int = 0) -> dict[str, int]:
    """Comparable logical activation bytes for one direction. BF16 moves 2 bytes/value with no
    scales; FP8 moves 1 byte/value plus per-128-block FP32 scales (every FP8 codec here). Combine
    is always BF16."""
    if logical_copies < 0 or hidden < 0:
        raise ValueError("logical byte dimensions must be non-negative")
    if value_bytes <= 0 or scale_bytes_per_copy < 0:
        raise ValueError("value_bytes must be positive and scale bytes non-negative")
    activation_data_bytes = logical_copies * hidden * value_bytes
    scale_bytes = logical_copies * scale_bytes_per_copy
    return {
        "activation_data_bytes": activation_data_bytes,
        "scale_bytes": scale_bytes,
        "total_logical_bytes": activation_data_bytes + scale_bytes,
    }


def format_collective_version(raw) -> str:
    """Normalize PyTorch's tuple or packed NCCL/RCCL version representation."""
    if isinstance(raw, int):
        if raw < 10_000:
            return f"{raw // 1000}.{raw // 100 % 10}.{raw % 100}"
        return f"{raw // 10_000}.{raw // 100 % 100}.{raw % 100}"
    if isinstance(raw, (tuple, list)):
        return ".".join(map(str, raw))
    return str(raw) if raw not in (None, "") else "unknown"


def add_common_args(ap: argparse.ArgumentParser) -> None:
    """Add the varying v1 inputs; fixed profile values are not CLI axes."""
    ap.add_argument("--mode", required=True, choices=["normal", "low-latency"])
    ap.add_argument("--precision", required=True, choices=["bf16", "fp8"],
                    help="dispatch payload precision; combine is always BF16")
    ap.add_argument("--phase", required=True, choices=["decode", "prefill"],
                    help="token-size regime label: decode (small T) / prefill (large T)")
    ap.add_argument("--tokens-ladder", required=True,
                    help="space/comma-separated source-tokens-per-rank sweep from configs/sweep.json")
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--topk", type=int, required=True)
    ap.add_argument("--experts", type=int, required=True,
                    help="TOTAL experts (fixed across EP degrees)")
    ap.add_argument("--routing", required=True, choices=["uniform", "speedbench-coding"])
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--workload-name", required=True)
    ap.add_argument("--seed", type=int, required=True,
                    help="seed for activations and gate weights. Trace replay takes expert indices "
                         "from the pinned phase table. The keyed counter's 4:3 weight range keeps "
                         "top-16 gates above the combine oracle's magnitude floor.")
    ap.add_argument("--version", type=int, required=True,
                    help="iterable benchmark version copied verbatim into the emitted result")
    # The single cross-SKU timing profile (configs/sweep.json `timing:`), baked in by the matrix.
    ap.add_argument("--warmup", type=int, required=True,
                    help="untimed full roundtrips before each trial/point")
    ap.add_argument("--iters", type=int, required=True, help="timed iterations per trial")
    ap.add_argument("--trials", type=int, required=True, help="timed trials")
    ap.add_argument("--chain-iters", type=int, default=128,
                    help="free-running dispatch->combine pairs per chain trial")
    # No default: the pair period is the median trial, and the count differs by phase.
    ap.add_argument("--chain-trials", type=int, required=True,
                    help="chain trials per ladder point (configs/sweep.json: 16 decode, 4 prefill)")
    ap.add_argument("--chain-drop", type=int, default=16,
                    help="head pairs discarded per chain trial (pipeline fill, not period)")
    ap.add_argument("--runner", required=True)
    ap.add_argument("--topology-class", required=True)
    ap.add_argument("--transport", required=True)
    ap.add_argument("--scope", required=True, choices=["scale-up", "scale-out"])
    ap.add_argument("--scale-up-transport", required=True)
    ap.add_argument("--scale-out-transport", required=True)
    ap.add_argument("--gpus-per-node", type=int, required=True)
    ap.add_argument("--scale-up-domain", type=int, required=True)
    ap.add_argument("--out", required=True)


def trial_order(values: list, trial_index: int) -> list:
    """Rotate and reverse values so each occupies every timing position."""
    if not values or len(values) != len(set(values)):
        raise ValueError("trial order requires non-empty unique values")
    if type(trial_index) is not int or trial_index < 0:
        raise ValueError("trial_index must be a non-negative integer")
    cycle, offset = divmod(trial_index, len(values))
    base = list(values) if cycle % 2 == 0 else list(reversed(values))
    return base[offset:] + base[:offset]


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))]


def _pcts(xs):
    return ({"p50": percentile(xs, 50), "p90": percentile(xs, 90),
             "p95": percentile(xs, 95), "p99": percentile(xs, 99)} if xs else None)


def _error_for_max(value):
    """An error magnitude for a MAX reduction: NaN would vanish from one, so it reads as infinity."""
    return 0.0 if value is None else value if math.isfinite(value) else math.inf


def _recorded_error(value):
    """JSON has no infinity: an error that is not finite is written as null beside its failed verdict."""
    return value if value is None or math.isfinite(value) else None


# The period's p50 is the median across trials of the span chain's time per pair; its tails are
# the pair windows of the trials whose two chains agreed (chain_period).
CHAIN_PERIOD_ORIGIN = "chained-span-trial-median"
# A trial's pair windows read above its span chain by the event overhead, which a row's trials
# share. A trial whose difference sits further than this from the row's median difference ran its
# two chains at different levels, and its windows cannot be placed on its span: 5% of the trial's
# span level, at least 2 us.
CHAIN_SIBLING_TOLERANCE, CHAIN_SIBLING_TOLERANCE_FLOOR_US = 0.05, 2.0
# Trials whose span levels range over more than this share of their median are flagged multimodal.
CHAIN_MULTIMODAL_RANGE = 0.10
CHAIN_FLOOR_ORIGIN = "chained-cross-rank-min"
CUDA_GRAPH_ORIGIN = "cuda-graph-replay"


def chain_period(spans, windows):
    """The published pair period of one row from its trials' raw chains.

    `spans` holds each trial's span level (time per pair with no event between pairs) and
    `windows` each trial's event-windowed pairs, both already reduced across ranks. A chain
    settles on one level per run of it, so the trials are the independent observations: p50 is
    the median of the span levels (the mean of the middle two for an even count). The tails pool
    each trial's windows shifted so their p50 sits on that trial's own span, but only for trials
    whose two chains agreed (CHAIN_SIBLING_TOLERANCE); the others are counted and left out,
    since shifting them would report a level change as event overhead. Tails are withheld unless
    more than half the trials qualify (the row's median difference is the event overhead only
    while most trials agree with it) and the pooled tails reach the published p50.

    Returns (percentiles, kept-pair count, per-trial summary); (None, 0, None) without trials.
    """
    if not spans:
        return None, 0, None
    centers = [_pcts(trial)["p50"] for trial in windows]
    deltas = [center - span for center, span in zip(centers, spans)]
    typical = statistics.median(deltas)
    excluded = [
        abs(delta - typical) > max(CHAIN_SIBLING_TOLERANCE * span, CHAIN_SIBLING_TOLERANCE_FLOOR_US)
        for delta, span in zip(deltas, spans)
    ]
    pooled = [value - delta
              for trial, delta, out in zip(windows, deltas, excluded) if not out
              for value in trial]
    p50 = statistics.median(spans)
    tails = _pcts(pooled)
    if 2 * sum(excluded) >= len(spans) or tails["p90"] < p50:
        tails = dict.fromkeys(("p90", "p95", "p99"))
    low, high = min(spans), max(spans)
    spread = (high - low) / p50 if p50 > 0 else None
    summary = {
        "count": len(spans),
        # Per trial, in execution order.
        "span_us": list(spans),
        "window_p50_us": centers,
        "window_minus_span_us": deltas,
        "tail_excluded": excluded,
        "tail_excluded_count": sum(excluded),
        "tail_sample_count": len(pooled),
        "level_us": {"min": low, "median": p50, "max": high},
        "level_range_fraction": spread,
        "multimodal": spread is not None and spread > CHAIN_MULTIMODAL_RANGE,
    }
    percentiles = {"p50": p50, **{key: tails[key] for key in ("p90", "p95", "p99")}}
    return percentiles, sum(map(len, windows)), summary


def _published_tails(percentiles, suspect_fraction=0.0):
    """Fresh-entry tails are withheld once the suspect samples, those whose alignment may have
    failed or whose host stalled inside the window, could fill everything above them: p99 at 1% of
    samples, p95 at 5%, p90 at 10%. Graphed rows pass through the same gate: a replay call that
    outlasted the captured spin counts as missed, as an eager sample's late enqueue does."""
    if percentiles is None:
        return None
    return {key: (None if key != "p50" and 100 * suspect_fraction >= 100 - int(key[1:]) else value)
            for key, value in percentiles.items()}


def _component(percentiles, count, *, derived=False, origin=None):
    """One component block. `origin` names the reduction wherever it is not the default
    per-iteration cross-rank MAX, so a consumer never infers it from the field name."""
    if percentiles is None:
        return {"availability": "unavailable", "origin": None, "percentiles_us": None, "sample_count": 0}
    return {
        "availability": "derived" if derived else "measured",
        "origin": origin or ("derived-percentile-sum" if derived else "measured"),
        "percentiles_us": percentiles,
        "sample_count": 0 if derived else count,
    }


# The routing fields each row publishes: a whitelist so a new stat never leaks in unreviewed.
_ROUTING_FIELDS = (
    "empty_expert_count", "empty_rank_count", "expert_assignment_rank_cv",
    "expert_assignments_per_rank", "expert_load_cv", "expert_load_max",
    "expert_load_mean", "expert_load_min", "fanout_histogram", "fanout_max",
    "fanout_mean", "fanout_min", "hotspot_ratio", "locality",
    "payload_copies_per_rank", "payload_rank_cv", "routed_copies",
)


def _write_json_atomic(path: str, value) -> None:
    payload = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        with open(temporary, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def kernel_generation(backend) -> str:
    """Identify the kernel family and the rank-alignment regime it was timed under."""
    # An FP8 row names the quantizer its dispatch times, so a quantizer change never pools.
    family = (backend.kernel_generation or "n-a") + getattr(backend, "fp8_quantizer_suffix", "")
    if backend.cuda_graph_enabled:
        return f"{family}-cudagraph-spin-ar"
    return f"{family}-eager-spin-ar"


class _Collectives:
    """The cross-rank reductions the sweep publishes, over one torch.distributed group."""

    def __init__(self, torch, dist, device):
        self.torch, self.dist, self.device = torch, dist, device

    def vec(self, vals, op):
        t = self.torch.tensor(vals, device=self.device, dtype=self.torch.float64)
        self.dist.all_reduce(t, op=op)
        return [float(x) for x in t.tolist()]

    def median_spread(self, vals):
        """Per-element cross-rank (MEDIAN, MAX-MIN) from one all_gather. The pair period is a rate:
        MAX would publish whichever rank hiccuped, while the median is the agreed cadence and a
        large spread marks a paced rank. Rank-ordered, so every rank writes the same artifact. The
        true median: torch.median returns the lower middle value, and EP sizes are even."""
        stacked = self.torch.stack(self._gather(self.torch.tensor(vals, device=self.device, dtype=self.torch.float64)))
        median = stacked.quantile(0.5, dim=0)
        spread = stacked.max(dim=0).values - stacked.min(dim=0).values
        return [float(x) for x in median.tolist()], [float(x) for x in spread.tolist()]

    def scalars(self, val):
        """Every rank's copy of one per-rank scalar, in rank order."""
        return [float(g.item()) for g in self._gather(
            self.torch.tensor([float(val)], device=self.device, dtype=self.torch.float64))]

    def rows(self, vals):
        """Every rank's copy of one per-rank vector, in rank order."""
        return [[float(x) for x in g.tolist()] for g in self._gather(
            self.torch.tensor(vals, device=self.device, dtype=self.torch.float64))]

    def integer(self, v, op) -> int:
        t = self.torch.tensor([int(v)], device=self.device, dtype=self.torch.int64)
        self.dist.all_reduce(t, op=op)
        return int(t.item())

    def all(self, flag) -> bool:
        return bool(self.integer(int(bool(flag)), self.dist.ReduceOp.MIN))

    def _gather(self, local):
        gathered = [self.torch.empty_like(local) for _ in range(self.dist.get_world_size())]
        self.dist.all_gather(gathered, local)
        return gathered


def _same_tensors_across_ranks(torch, dist, device, *tensors) -> bool:
    matches = True
    for tensor in tensors:
        observed = tensor.to(device=device, non_blocking=False)
        reference = observed.clone() if dist.get_rank() == 0 else torch.empty_like(observed)
        dist.broadcast(reference, src=0)
        matches = matches and bool(torch.equal(observed, reference))
    result = torch.tensor([int(matches)], device=device, dtype=torch.int64)
    dist.all_reduce(result, op=dist.ReduceOp.MIN)
    return bool(result.item())


class CaseError(Exception):
    """A case the harness refuses to run: rank 0 prints it and the leg exits 2."""


@dataclass
class Point:
    """One ladder point: its problem and trace, every sample series, and every correctness verdict.

    Fresh-entry series carry one value per timed iteration pooled across trials: MAX-reduced for
    the published latencies, MIN-reduced (`_min`) for the skew-excluded companions, `spread` the
    roundtrip's max-min, and `missed` counts each series' samples that some rank entered after its
    alignment spin ran out (eager: its enqueue; graphed: its replay call). For series whose dispatch
    waits on the host, `host_held`
    counts the samples whose start some rank held until its throttled host recovered, and
    `host_stalled` the samples some rank's host ran throttled around anyway; `suspect` counts the
    samples that were missed or stalled, once. The chained family runs on its own trials:
    `chain_spread` is per-iteration, `chain_windows` one list of pair windows per trial, and
    `chain_span`, `gap`, `settle` and `window_overhead` one scalar per trial;
    `chain_host_retries` and `chain_host_stalled` count, for a dispatch that waits on the host, the
    chain siblings restarted for a throttled host and the trials still throttled after the last
    restart (None elsewhere).
    """

    T: int
    problem: object
    global_idx: object
    global_weights: object
    snapshot: tuple
    rstats: dict
    oracle_pre: dict
    pre_input_unchanged: bool
    oracle_chain: "dict | None" = None
    oracle_post: "dict | None" = None
    # Chained output vs a drained pair, ANDed across chain trials; the worst error is kept even
    # when passing, since a magnitude creeping toward the tolerance is the early warning.
    chain_output_ok: bool = True
    chain_output_error: float = 0.0
    graph_output_ok: bool = True
    graph_output_error: float = 0.0
    graph_output_rewritten: bool = True
    dispatch: list = field(default_factory=list)
    stage: list = field(default_factory=list)
    combine: list = field(default_factory=list)
    roundtrip: list = field(default_factory=list)
    spread: list = field(default_factory=list)
    dispatch_min: list = field(default_factory=list)
    combine_min: list = field(default_factory=list)
    roundtrip_min: list = field(default_factory=list)
    chain_span: list = field(default_factory=list)
    chain_windows: list = field(default_factory=list)
    chain_spread: list = field(default_factory=list)
    dispatch_floor: list = field(default_factory=list)
    combine_floor: list = field(default_factory=list)
    gap: list = field(default_factory=list)
    settle: list = field(default_factory=list)
    window_overhead: list = field(default_factory=list)
    missed: dict = field(default_factory=dict)
    host_held: dict = field(default_factory=dict)
    host_stalled: dict = field(default_factory=dict)
    suspect: dict = field(default_factory=dict)
    chain_host_retries: "int | None" = None
    chain_host_stalled: "int | None" = None

    def inputs_unchanged(self, torch):
        x, idx, weights = self.snapshot
        p = self.problem
        return torch.equal(p.x, x) and torch.equal(p.topk_idx, idx) and torch.equal(p.topk_weights, weights)


class Sweep:
    """Drive the source-tokens-per-rank sweep for one fully specified case.

    Pass 1 warms each shape and runs the expert oracle; Pass 2 samples the fresh-entry components;
    graph mode then value-checks a poisoned replay; Pass 2b samples the chained family and gates
    its final state; Pass 3 proves the inputs were immutable and repeats the oracle; the rows and
    document follow. Every collective runs in the same order on every rank.
    """

    def __init__(self, args, backend, torch, dist, device, rank: int, world_size: int):
        self.args, self.backend = args, backend
        self.torch, self.dist, self.device = torch, dist, device
        self.rank, self.world_size = rank, world_size

    def run(self) -> int:
        try:
            self._validate()
        except CaseError as error:
            if self.rank == 0:
                print(f"ERROR: {error}")
            return 2
        spec = self.backend.make_inputs(self.args)
        if not spec.ok:
            if self.rank == 0:
                print(f"ERROR: {spec.message}")
            return spec.rc
        self.cap, self.ladder, self.dropped = spec.cap, spec.ladder, spec.dropped
        if self.rank == 0 and self.dropped:
            print(f"NOTE: dropped tokens/rank {self.dropped} — exceed {self.backend.name} buffer cap "
                  f"{self.cap} (hidden={self.args.hidden}); not silently truncated.")
        self.graph = self.backend.cuda_graph_enabled
        self.backend.create_buffer(spec)
        # create_buffer may set the reduction (FlashInfer picks it by wheel version), so resolve the
        # oracle's combine model here: a bad declaration fails on every rank before any dispatch,
        # not inside the oracle with one in flight.
        try:
            self.backend.combine_model
        except ValueError as error:
            if self.rank == 0:
                print(f"ERROR: {error}")
            return 2
        # The chained-output A/B is defined only when each pair stages its own input: under the
        # hoist (every FP8 adapter by default) the staged stand-in matches neither pair's dispatch,
        # so chained and drained are two differently mismatched pairs (h100 deepep-v2 EP8: hoisted
        # error 31..93, per-pair 0.0).
        self.chain_output_applicable = not self.backend.stage_excluded_from_roundtrip
        self.reduce = _Collectives(self.torch, self.dist, self.device)
        prepared = [self._prepare(spec.points[T], T) for T in self.ladder]
        self.points = [point for point, _ in prepared]
        # status=valid also requires a proven-identical routing trace across ranks.
        self.routing_consistent = all([consistent for _, consistent in prepared])
        # Clocks over the timed passes only; reads land between bursts, never inside a window.
        self.clocks = gpu_clocks.ClockMonitor(self.torch, self.device)
        self.clocks.start()
        self._sample_fresh()
        if self.graph:
            self._check_graph_replay()
        self._sample_chain()
        self.clocks.finish()
        self.gpu_clocks = gpu_clocks.summarize(self.reduce.rows(self.clocks.vector()), self.clocks.reason)
        for point in self.points:
            self._final_oracle(point)
        rows = [self._row(point) for point in self.points]
        all_ok = bool(rows) and all(r["correctness"]["passed"] for r in rows) and self.routing_consistent
        doc = self._document(rows, all_ok)
        if self.rank == 0:
            _write_json_atomic(f"{self.args.out}.pending" if all_ok else self.args.out, doc)
            self._print_summary(rows, doc)
        # The return code is the only success signal (the doc is written regardless), so a captured
        # `invalid` outcome must fail the leg; agreed across ranks so the case fails as one.
        return 0 if self.reduce.all(all_ok) else 3

    def _validate(self):
        args, backend = self.args, self.backend
        if args.mode not in MODE_ALLOWED_SEMANTICS:
            raise CaseError(f"unknown CollectiveX case mode {args.mode!r}")
        if min(args.iters, args.trials, args.warmup) <= 0:
            raise CaseError(f"iters/trials/warmup must be positive; got "
                            f"{args.iters}:{args.trials}:{args.warmup}")
        # Two kept pairs, or `pair_period` publishes degenerate and the health scalars vanish.
        if (min(args.chain_iters, args.chain_trials) <= 0
                or not 0 <= args.chain_drop <= args.chain_iters - 2):
            raise CaseError(f"chain iters/trials must be positive and 0 <= drop <= iters - 2; got "
                            f"{args.chain_iters}:{args.chain_trials}:{args.chain_drop}")
        import routing  # torch-based; imported lazily so the module byte-compiles without torch

        self.routing = routing
        if args.experts % self.world_size != 0:
            raise CaseError(f"experts ({args.experts}) must divide ep_size ({self.world_size})")
        self.experts_per_rank = args.experts // self.world_size
        if backend.mode != args.mode:
            raise CaseError(f"backend mode {backend.mode!r} != {args.mode!r}")
        allowed = MODE_ALLOWED_SEMANTICS[args.mode]
        if backend.combine_weight_semantics not in allowed:
            raise CaseError(f"{args.mode} requires combine semantics in {sorted(allowed)}; "
                            f"backend declares {backend.combine_weight_semantics!r}")
        contract = (backend.receive_layout, backend.combine_weight_semantics)
        if contract not in ORACLE_MODELED_CONTRACTS:
            raise CaseError("no correctness oracle models receive_layout="
                            f"{contract[0]!r} with combine semantics {contract[1]!r}")
        # A non-control precision must realize a non-BF16 wire, or the artifact is mislabeled.
        if args.precision != "bf16" and backend.dispatch_dtype == "bf16":
            raise CaseError(f"precision {args.precision!r} did not realize a non-BF16 dispatch "
                            f"dtype (backend reports {backend.dispatch_dtype!r})")

    def _oracle(self, point):
        return run_expert_oracle(
            self.torch, self.routing, self.backend, point.problem, point.global_idx,
            point.global_weights, self.rank, self.experts_per_rank, self.args.scale_up_domain,
            self.args.seed, point.snapshot[0],
        )

    def _prepare(self, inputs, T):
        """Pass 1, ascending: warm untimed so clocks and fabric settle, prove the routing trace is
        identical across ranks, then run the expert oracle."""
        torch, args = self.torch, self.args
        problem = self.backend.make_problem(
            T, inputs.topk_idx.to(self.device, copy=True),
            inputs.topk_weights.to(self.device, copy=True), inputs.activations,
        )
        snapshot = (problem.x.clone(), problem.topk_idx.clone(), problem.topk_weights.clone())
        self.backend.warm(problem, CONDITIONING_ROUNDS_PER_SHAPE)
        torch.cuda.synchronize()
        idx_g, w_g = inputs.global_idx, inputs.global_weights
        rstats = self.routing.routing_stats(idx_g, args.experts, self.experts_per_rank)
        rstats["locality"] = self.routing.routing_locality(
            idx_g, self.experts_per_rank, self.world_size, max(1, T), args.gpus_per_node,
            args.scale_up_domain,
        )
        consistent = _same_tensors_across_ranks(torch, self.dist, self.device, idx_g, w_g)
        point = Point(
            T=T, problem=problem, global_idx=idx_g, global_weights=w_g,
            snapshot=snapshot,
            rstats=rstats, oracle_pre=None, pre_input_unchanged=False,
        )
        point.pre_input_unchanged = point.inputs_unchanged(torch)
        point.oracle_pre = self._oracle(point)
        point.pre_input_unchanged &= point.inputs_unchanged(torch)
        return point, consistent

    def _sample_fresh(self):
        """Pass 2: fresh-entry components in a rotated point and component order, reduced per
        iteration across ranks. The spread (max-min) marks skew-inflated points: when ranks enter
        together every rank measures nearly the same duration."""
        MAX, MIN = self.dist.ReduceOp.MAX, self.dist.ReduceOp.MIN
        by_T = {point.T: point for point in self.points}
        for trial_index in range(self.args.trials):
            for T in trial_order(list(self.ladder), trial_index):
                point = by_T[T]
                measured = {name: [] for name in ("dispatch", "stage", "combine", "roundtrip")}
                for name in trial_order(self.backend.timed_components(), trial_index):
                    measured[name] = self.backend.benchmark_component(
                        name, point.problem, self.args.warmup, self.args.iters
                    )
                    missed = self.backend.alignment_misses()
                    if missed is not None:
                        # A sample is misaligned when any rank entered it late and, where the
                        # dispatch waits on the host, held or host-stalled when any rank's was.
                        # One MAX reduction carries the three per-sample flags end to end.
                        held, stalled = self.backend.host_holds(), self.backend.host_stalls()
                        gated = stalled is not None
                        flags = self.reduce.vec(missed + (held + stalled if gated else []), MAX)
                        count = len(missed)
                        suspect = flags[:count]
                        point.missed[name] = point.missed.get(name, 0) + int(sum(suspect))
                        if gated:
                            waited, slow = flags[count:2 * count], flags[2 * count:]
                            point.host_held[name] = point.host_held.get(name, 0) + int(sum(waited))
                            point.host_stalled[name] = point.host_stalled.get(name, 0) + int(sum(slow))
                            suspect = [max(late, stall) for late, stall in zip(suspect, slow)]
                        point.suspect[name] = point.suspect.get(name, 0) + int(sum(suspect))
                # The GPU has just run this point's bursts, so its clock is the one they ran at.
                self.clocks.sample()
                if measured["dispatch"]:
                    point.dispatch += self.reduce.vec(measured["dispatch"], MAX)
                    point.combine += self.reduce.vec(measured["combine"], MAX)
                if measured["stage"]:
                    point.stage += self.reduce.vec(measured["stage"], MAX)
                rt_max = self.reduce.vec(measured["roundtrip"], MAX)
                point.roundtrip += rt_max
                rt_min = self.reduce.vec(measured["roundtrip"], MIN)
                point.spread += [hi - lo for hi, lo in zip(rt_max, rt_min)]
                point.roundtrip_min += rt_min
                if measured["dispatch"]:
                    point.dispatch_min += self.reduce.vec(measured["dispatch"], MIN)
                    point.combine_min += self.reduce.vec(measured["combine"], MIN)

    def _check_graph_replay(self):
        """The timed replays must have rewritten their poisoned output, and a poisoned replay with
        staging inside the capture must match a drained pair. Untimed, in ladder order."""
        for point in self.points:
            point.graph_output_rewritten &= bool(getattr(point.problem, "_cuda_graph_output_rewritten", False))
            replayed = self.backend.graph_replay_output(point.problem)
            # The replay ran on rescaled inputs; so does this drained reference, then they come back.
            drained = self.backend.run_roundtrip(point.problem)
            self.torch.cuda.synchronize()
            self.backend.graph_replay_restore(point.problem)
            ok, error = chain_output_matches(replayed, drained)
            # Outputs the combined result does not depend on (DeepEP's globalized receive IDs).
            ok = ok and bool(getattr(point.problem, "_replay_outputs_rewritten", True))
            point.graph_output_ok &= ok
            point.graph_output_error = max(point.graph_output_error, error)

    def _sample_chain(self):
        """Pass 2b: the chained family on its own trial count, then the chained oracle against the
        state each point's last chain left behind. The drained reference pair is collective and
        runs in the same (trial, T) order on every rank even where the A/B does not apply."""
        MIN = self.dist.ReduceOp.MIN
        by_T = {point.T: point for point in self.points}
        for trial_index in range(self.args.chain_trials):
            final = trial_index == self.args.chain_trials - 1
            for T in trial_order(list(self.ladder), trial_index):
                point = by_T[T]
                chained = self.backend.benchmark_chain(
                    point.problem, self.args.warmup, self.args.chain_iters, self.args.chain_drop
                )
                self.clocks.sample(temperature=True)
                drained = self.backend.run_roundtrip(point.problem)
                self.torch.cuda.synchronize()
                if self.chain_output_applicable:
                    ok, error = chain_output_matches(chained["combined"], drained)
                    point.chain_output_ok &= ok
                    point.chain_output_error = max(point.chain_output_error, error)
                pair = chained["pair"]
                median, spread = self.reduce.median_spread(pair)
                # An event node costs device time, so a window around each pair reads above the
                # pairs of the span chain, which has no event between them. Both are kept raw per
                # trial: the two chains can settle on different levels (chain_period).
                level = statistics.median(self.reduce.scalars(chained["span"]))
                point.chain_span.append(level)
                point.chain_windows.append(median)
                point.chain_spread += spread
                point.window_overhead.append(_pcts(median)["p50"] - level)
                # Per-op floors: cross-rank MIN only, since chained windows park each rank's wait.
                point.dispatch_floor += self.reduce.vec(chained["dispatch"], MIN)
                point.combine_floor += self.reduce.vec(chained["combine"], MIN)
                # Health, one scalar per trial: the per-pair cost outside the window (median across
                # ranks), and the late-minus-early-half drift (signed max magnitude).
                gaps = self.reduce.scalars(_pcts(chained["start_to_start"])["p50"] - _pcts(pair)["p50"])
                point.gap.append(_pcts(gaps)["p50"])
                half = len(pair) // 2
                drifts = self.reduce.scalars(_pcts(pair[half:])["p50"] - _pcts(pair[:half])["p50"])
                point.settle.append(max(drifts, key=abs))
                if chained.get("host_retries") is not None:
                    point.chain_host_retries = (point.chain_host_retries or 0) + chained["host_retries"]
                    point.chain_host_stalled = (point.chain_host_stalled or 0) + int(chained["host_stalled"])
                if final:
                    point.oracle_chain = self._oracle(point)

    def _final_oracle(self, point):
        """Pass 3: the inputs were never written, and the full oracle still passes."""
        point.input_unchanged = point.pre_input_unchanged and point.inputs_unchanged(self.torch)
        point.oracle_post = self._oracle(point)
        point.input_unchanged &= point.inputs_unchanged(self.torch)
        assert point.oracle_chain is not None, "chained oracle missing despite a validated budget"
        point.chain_ok = bool(point.oracle_chain["passed"])
        point.graph_ok = point.graph_output_rewritten and (point.graph_output_ok or not self.graph)
        point.local_ok = (
            point.oracle_pre["passed"] and point.oracle_post["passed"] and point.chain_ok
            and point.input_unchanged
            and (point.chain_output_ok or not self.chain_output_applicable)
            and point.graph_ok
        )
        point.max_rel = max(
            _error_for_max(report["max_elementwise_relative_error"])
            for report in (point.oracle_pre, point.oracle_post, point.oracle_chain)
        )

    def _bytes(self, copies, wire=False):
        """(dispatch, combine, roundtrip) byte blocks for `copies` logical copies. `wire` counts the
        columns the kernels move where a backend pads the model's (DeepEP and UCCL-EP low-latency
        send vLLM's rounded-up width); the logical blocks stay at the model's width."""
        backend, hidden = self.backend, self.args.hidden
        scale_bytes = backend.dispatch_scale_bytes_per_copy
        if wire:
            hidden = getattr(backend, "transport_hidden", hidden)
            scale_bytes = getattr(backend, "transport_scale_bytes_per_copy", scale_bytes)
        dispatch = logical_byte_provenance(copies, hidden, backend.dispatch_value_bytes, scale_bytes)
        combine = logical_byte_provenance(copies, hidden)
        return dispatch, combine, {key: dispatch[key] + combine[key] for key in dispatch}

    def _correctness(self, point):
        """The correctness block, every verdict agreed across ranks (MIN, or MAX for magnitudes)."""
        reduce, MAX = self.reduce, self.dist.ReduceOp.MAX
        oracle_passed, oracle_failed_checks = {}, {}
        for name, report in (("pre", point.oracle_pre), ("chained", point.oracle_chain),
                             ("post", point.oracle_post)):
            oracle_passed[name] = reduce.all(report["passed"])
            oracle_failed_checks[name] = [
                check for check in ORACLE_CHECKS if not reduce.all(report["checks"][check])
            ]
        post_chain_state_passed = reduce.all(point.chain_ok)
        # Reduced on every rank to keep collectives aligned; null where the A/B does not apply, so
        # "not asked" never reads as a failed comparison.
        chain_passed = reduce.all(point.chain_output_ok)
        chain_error = reduce.vec([point.chain_output_error], MAX)[0]
        if not self.chain_output_applicable:
            chain_passed = chain_error = None
        graph_rewritten = graph_passed = graph_error = None
        if self.graph:
            graph_rewritten = reduce.all(point.graph_output_rewritten)
            graph_passed = reduce.all(point.graph_output_ok)
            graph_error = reduce.vec([point.graph_output_error], MAX)[0]
        return {
            # The chain's own final output vs a drained pair: proves the last pair of each chain,
            # never the interior ones. Read beside the error, never alone.
            "chain_last_output_passed": chain_passed,
            "chain_last_output_error": _recorded_error(chain_error),
            # The full oracle against the state the chain left behind (a fresh pair afterwards).
            "post_chain_state_passed": post_chain_state_passed,
            "cuda_graph_output_rewritten": graph_rewritten,
            "cuda_graph_last_output_passed": graph_passed,
            "cuda_graph_last_output_error": _recorded_error(graph_error),
            "max_relative_error": None,  # filled after `passed` below keeps collective order
            "oracle_passed": oracle_passed,
            "oracle_failed_checks": oracle_failed_checks,
            "passed": None,
        }

    def _row(self, point):
        reduce, ops = self.reduce, self.dist.ReduceOp
        T, rstats, graph = point.T, point.rstats, self.graph
        global_tokens = T * self.world_size
        dp, sp, cp, rtp = _pcts(point.dispatch), _pcts(point.stage), _pcts(point.combine), _pcts(point.roundtrip)
        chainp, chain_count, chain_trials = chain_period(point.chain_span, point.chain_windows)
        if point.chain_host_stalled and chainp is not None:
            # A trial still throttled after its restarts: its pairs may carry the host's pace.
            chainp = {key: (value if key == "p50" else None) for key, value in chainp.items()}
        origin = CUDA_GRAPH_ORIGIN if graph else None
        # Stage is local work, so only the cross-rank series gate the tails.
        def largest_share(counts):
            return max((counts.get(name, 0) / len(samples)
                        for name, samples in (("roundtrip", point.roundtrip),
                                              ("dispatch", point.dispatch),
                                              ("combine", point.combine)) if samples),
                       default=0.0)

        missed_fraction = largest_share(point.missed)
        stalled_fraction = largest_share(point.host_stalled) if point.host_stalled else None
        held_fraction = largest_share(point.host_held) if point.host_held else None

        def pub(pcts):
            return _published_tails(pcts, largest_share(point.suspect))

        def measured(samples, pcts=None):
            return _component(pub(pcts or _pcts(samples)), len(samples), origin=origin)

        # isolated_sum adds the isolated dispatch and combine percentiles; not a measured chained
        # operation, never a throughput basis. Stage is reported apart and never summed in.
        isum = {key: dp[key] + cp[key] for key in dp} if dp and cp else None
        received = point.oracle_pre["receive_count"]
        recv_total = reduce.integer(received, ops.SUM)
        recv_max = reduce.integer(received, ops.MAX)
        recv_min = reduce.integer(received, ops.MIN)
        global_ok = reduce.integer(point.local_ok, ops.MIN)
        correctness = self._correctness(point)
        correctness["max_relative_error"] = _recorded_error(reduce.vec([point.max_rel], ops.MAX)[0])
        correctness["passed"] = point_ok = bool(global_ok) and recv_total > 0
        dispatch_bytes, combine_bytes, roundtrip_bytes = self._bytes(rstats["routed_copies"])
        # The wire basis is a property of the RECEIVE (MoRI's LL kernels deduplicate where the other
        # LL kernels do not). Bandwidth must divide the wire bytes; `byte_provenance` is the
        # comparable, rank-deduplicated basis and a lower bound for per-assignment receives.
        assignment_copies = int(sum(rstats["expert_assignments_per_rank"]))
        wire_basis = "per-assignment" if self.backend.receive_layout == "token-expert" else "rank-deduplicated"
        wire_copies = assignment_copies if wire_basis == "per-assignment" else int(rstats["routed_copies"])
        wire_dispatch, wire_combine, wire_roundtrip = self._bytes(wire_copies, wire=True)
        stage_bytes = dict.fromkeys(dispatch_bytes, 0)
        throughput = {name: (global_tokens / (latency * 1e-6) if latency is not None else None)
                      for name, latency in pub(rtp).items()}
        row = {
            "components": {
                "combine": measured(point.combine, cp),
                "dispatch": measured(point.dispatch, dp),
                "isolated_sum": _component(pub(isum), 0, derived=True),
                # What a decode loop pays per MoE layer: the steady-state period of back-to-back
                # pairs with no event between them, cross-rank median. Do not sum it.
                "pair_period": _component(chainp, chain_count, origin=CHAIN_PERIOD_ORIGIN),
                "roundtrip": measured(point.roundtrip, rtp),
                "stage": _component(sp, len(point.stage)),
            },
            # The last-entering rank's op windows from the floors chain. Each holds its events'
            # own cost, so the two can sum to more than the pair period.
            "chain_floor_us": {
                "combine": _component(_pcts(point.combine_floor), len(point.combine_floor), origin=CHAIN_FLOOR_ORIGIN),
                "dispatch": _component(_pcts(point.dispatch_floor), len(point.dispatch_floor), origin=CHAIN_FLOOR_ORIGIN),
            },
            # Whether the chain was the steady state the period claims.
            "chain_health": {
                "interpair_gap_us": _component(_pcts(point.gap), len(point.gap)),
                "pair_spread_us": _component(_pcts(point.chain_spread), len(point.chain_spread)),
                "settle_drift_us": _component(_pcts(point.settle), len(point.settle)),
                # What an event window around one pair adds: the windowed median minus the span
                # chain's time per pair, one per trial. A trial whose two chains ran at different
                # levels carries that difference here too; `trials` tells them apart.
                "window_overhead_us": _component(_pcts(point.window_overhead), len(point.window_overhead)),
                # Dispatch that waits on the host only (null elsewhere): siblings restarted for a
                # throttled host, and trials still throttled after the last restart.
                "host_retried_siblings": point.chain_host_retries,
                "host_stalled_trials": point.chain_host_stalled,
                # Each trial's raw span level and windowed p50, which trials gave tails, and
                # whether the trial levels spread over more than one mode (chain_period).
                "trials": chain_trials,
            },
            # Same iterations reduced by cross-rank MIN: how much of a point is rank stagger.
            "cross_rank_min_us": {
                "combine": measured(point.combine_min),
                "dispatch": measured(point.dispatch_min),
                "roundtrip": measured(point.roundtrip_min),
            },
            # Diagnostic, not a latency: large next to the roundtrip means skew-inflated.
            "cross_rank_spread_us": _component(_pcts(point.spread), len(point.spread)),
            # Per series, the samples some rank entered after its spin ran out (eager: the host
            # enqueue; graphed: the replay call) and, where the dispatch waits on the host (null
            # elsewhere), the samples whose start some rank held for its throttled host and the
            # samples some rank's host ran throttled around anyway, each with its largest
            # cross-rank series share. Held samples opened at speed; tails are withheld once the
            # missed or stalled samples could fill them.
            "rank_alignment": {
                "host_held_fraction": held_fraction,
                "host_held_samples": dict(sorted(point.host_held.items())) or None,
                "host_stalled_fraction": stalled_fraction,
                "host_stalled_samples": dict(sorted(point.host_stalled.items())) or None,
                "missed_fraction": missed_fraction,
                "missed_samples": dict(sorted(point.missed.items())),
            },
            "correctness": correctness,
            "global_tokens": global_tokens,
            "byte_provenance": {
                "combine": combine_bytes, "dispatch": dispatch_bytes,
                "roundtrip": roundtrip_bytes, "stage": stage_bytes,
            },
            "wire_byte_provenance": {
                "combine": wire_combine, "dispatch": wire_dispatch,
                "roundtrip": wire_roundtrip, "stage": stage_bytes,
            },
            "logical_copies": {
                "routed": int(rstats["routed_copies"]),
                "assignments": assignment_copies,
                "wire": wire_basis,
            },
            "receive": {"max": recv_max, "mean": recv_total / self.world_size, "min": recv_min, "total": recv_total},
            "routing": {key: rstats[key] for key in _ROUTING_FIELDS},
            "token_rate_at_latency_percentile": throughput,
            "tokens_per_rank": T,
        }
        if self.rank == 0:
            host_log = ("" if stalled_fraction is None
                        else f"held={held_fraction:.2%} stalled={stalled_fraction:.2%} ")
            component_log = (f"disp p50/p99={dp['p50']:7.1f}/{dp['p99']:7.1f} "
                             f"comb {cp['p50']:6.1f}/{cp['p99']:6.1f} " if dp and cp
                             else "components=unavailable ")
            period_log = "period=n/a "
            if chainp:
                level = chain_trials["level_us"]
                period_log = (f"period={chainp['p50']:7.1f}us "
                              f"trials[min/max]={level['min']:.1f}/{level['max']:.1f}"
                              f"{' MULTIMODAL' if chain_trials['multimodal'] else ''} ")
            print(f"  T={T:<5} {component_log}{period_log}"
                  f"RT p50/p99={rtp['p50']:7.1f}/{rtp['p99']:7.1f}us n={len(point.roundtrip)} "
                  f"fanout={rstats['fanout_mean']:.2f} "
                  f"recv[min/mean/max]={recv_min}/{recv_total // self.world_size}/{recv_max} "
                  f"missed={missed_fraction:.2%} "
                  f"{host_log}"
                  f"correct={point_ok}")
        return row

    def _document(self, rows, all_ok):
        args, backend = self.args, self.backend
        nodes = int(os.environ.get("SLURM_NNODES", "1"))
        transport = {
            "scale_up_domain": args.scale_up_domain,
            "scale_up_transport": args.scale_up_transport,
            "scale_out_transport": args.scale_out_transport or None,
            "scope": args.scope,
        }
        scheduled_case = {
            "backend": backend.name, "ep": self.world_size, "experts": args.experts,
            "gpus_per_node": args.gpus_per_node, "hidden": args.hidden,
            "ladder": " ".join(map(str, self.ladder)), "mode": args.mode, "nodes": nodes,
            "phase": args.phase, "precision": args.precision, "routing": args.routing,
            **transport, "suite": args.suite, "topk": args.topk,
            "topology_class": args.topology_class, "transport": args.transport,
            "workload": args.workload_name,
        }
        computed = case_id(args.runner, scheduled_case)
        if args.case_id != computed:
            raise ValueError(f"scheduled case ID does not match realized factors: {args.case_id} != {computed}")
        git_run = getattr(args, "git_run", None) or {}
        try:
            attempt_ordinal = int(os.environ.get("COLLX_ATTEMPT_ID", "1"))
        except ValueError:
            attempt_ordinal = 0
        if attempt_ordinal <= 0:
            raise ValueError("COLLX_ATTEMPT_ID must be a positive integer")
        return {
            "version": args.version,
            "record_type": "case-attempt",
            "generated_at": _dt.datetime.now().astimezone().isoformat(),
            "identity": {
                "allocation_factors": {key: git_run.get(key) for key in ("run_attempt", "run_id", "source_sha")},
                "attempt_ordinal": attempt_ordinal,
                "case_factors": {"case": scheduled_case, "sku": args.runner},
                "case_id": args.case_id,
            },
            "workload": {
                "cross_rank_consistent": self.routing_consistent,
                "ladder_measured": list(self.ladder),
                "ladder_dropped": list(self.dropped),
                "ladder_cap": self.cap,
            },
            "measurement": {
                "combine_dtype": backend.combine_dtype,
                "combine_semantics": "activation-only",
                "dispatch_dtype": backend.dispatch_dtype,
                "payload_unit": "token-rank",
                "rows": rows,
                "sampling": {
                    "iterations_per_trial": args.iters,
                    "samples_per_component": args.iters * args.trials,
                    "trials": args.trials,
                    "warmup_iterations": args.warmup,
                    # The chained family's own sampling: trials are its independent observations.
                    "chain_drop": args.chain_drop,
                    "chain_iterations_per_trial": args.chain_iters,
                    "chain_trials": args.chain_trials,
                },
            },
            "implementation": {
                # What the library was realized with (SMs, QPs, launch configs, capacity,
                # zero-copy, scale format): the adapter's own report, null where it has none.
                "library_config": {
                    **backend.implementation_details(), **getattr(backend, "fp8_details", dict)(),
                } or None,
                "fp8_consume": backend.fp8_consume,
                "kernel_generation": kernel_generation(backend),
                "rank_alignment": backend.timing.alignment,
                # The reduction the oracle held the kernel to, and the library version it was
                # chosen from: a wheel bump must not silently change the arithmetic behind `passed`.
                "combine_reduction": backend.combine_reduction,
                "library_version": backend.library_version,
                "stage_excluded_from_roundtrip": bool(backend.stage_excluded_from_roundtrip),
                "chained_period": True,
                "cuda_graph_replay": self.graph,
                "cuda_graph_supported": bool(backend.cuda_graph_supported),
                # A "candidate" row measures the library, not a deployment (EPBackend.maturity).
                "maturity": backend.maturity or "unknown",
                "name": backend.name,
            },
            "topology": {
                "device_product": getattr(args, "runtime_device_product", None),
                "gpus_per_node": args.gpus_per_node,
                "nodes": nodes,
                "placement": "packed",
                **{key: transport[key] for key in ("scale_up_domain", "scale_up_transport", "scale_out_transport", "scope")},
                "topology_class": args.topology_class,
                "transport": args.transport,
                "world_size": self.world_size,
            },
            "runtime": {**getattr(args, "runtime", {}), "gpu_clocks": self.gpu_clocks},
            "provenance": {
                "image_digest": os.environ["COLLX_IMAGE_DIGEST"],
                "image": getattr(args, "image", "") or None,
                "source_sha": git_run.get("source_sha"),
                "source_dirty": git_run.get("source_dirty"),
            },
            "outcome": {
                "reasons": [] if all_ok else ["semantic correctness or routing identity failed"],
                "status": "success" if all_ok else "invalid",
            },
        }

    def _print_summary(self, rows, doc):
        # Ladder ends plus two interior points: one mid-ladder headline hides low-token behavior.
        summary_rows = []
        for tokens in (self.ladder[0], 8, 64, self.ladder[-1]):
            row = next((r for r in rows if r["tokens_per_rank"] == tokens), None)
            if row is not None and row not in summary_rows:
                summary_rows.append(row)

        def point_summary(row):
            period = row["components"]["pair_period"]["percentiles_us"]
            period_summary = f" period_p50={period['p50']:.1f}us" if period else ""
            percentiles = row["components"]["dispatch"]["percentiles_us"]
            if not percentiles:
                return f"T={row['tokens_per_rank']}:n/a{period_summary}"
            if percentiles.get("p99") is None:
                return f"T={row['tokens_per_rank']}:disp_p50={percentiles['p50']:.1f}us{period_summary}"
            return f"T={row['tokens_per_rank']}:disp_p99={percentiles['p99']:.1f}us{period_summary}"

        print(f"{self.backend.name} ep-dispatch-combine [{self.args.phase}/{self.args.mode}]: "
              f"status={doc['outcome']['status']} {len(rows)} pts, routing_consistent={self.routing_consistent}, "
              f"{' '.join(point_summary(row) for row in summary_rows)} "
              f"-> {self.args.out}")
        warning = gpu_clocks.slow_gpu_warning(doc["runtime"].get("gpu_clocks"))
        if warning:
            print(warning)


def run_sweep(args, backend, torch, dist, device, rank: int, world_size: int) -> int:
    """Drive the source-tokens-per-rank sweep for one fully-specified line."""
    return Sweep(args, backend, torch, dist, device, rank, world_size).run()
