#!/usr/bin/env python3
"""Deterministic platform-independent MoE routing and activations."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import torch

_MASK64 = (1 << 64) - 1

SOURCE_ID_BITS = 32
WEIGHT_FLOOR, WEIGHT_SPAN = 49152, 16384
SOURCE_ID_COLUMNS = SOURCE_ID_BITS


# Captured routing traces, by routing name: (file under traces/, sha256). A trace is real expert
# choices recorded from the workload's model; see traces/README.md for how each was captured.
TRACE_DIR = Path(__file__).resolve().parent / "traces"
TRACES = {
    "speedbench-coding": ("kimi-k3.1-pro-speedbench-coding.npz", "53b9d43006a036d76445cff0d5cb4d111bc6a75563cd159ee467b38d60ea0fa8"),
}
ROUTINGS = ("uniform", *TRACES)


def load_trace(routing: str, phase: str, experts: int, topk: int):
    """Return the captured [rows, topk] expert choices for one phase, checked against the pin."""
    import numpy

    name, digest = TRACES[routing]
    path = TRACE_DIR / name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError(f"routing trace {name} has sha256 {actual}, not the pinned {digest}")
    with numpy.load(path) as archive:
        if phase not in archive.files:
            raise ValueError(f"routing trace {name} has no {phase!r} rows")
        rows = archive[phase]
        trace_experts = int(archive["experts"])
    if rows.ndim != 2 or rows.shape[1] != topk or trace_experts != experts:
        raise ValueError(
            f"routing trace {name} is {trace_experts} experts, top-{rows.shape[-1]}; "
            f"the workload is {experts} experts, top-{topk}"
        )
    return torch.from_numpy(rows.astype("int64"))


def build_global_routing(global_tokens: int, experts: int, topk: int, routing: str, seed: int,
                         phase: str | None = None):
    """Return one byte-stable routing window on CPU: counter-generated, or a captured trace."""
    if routing not in ROUTINGS:
        raise ValueError(f"unknown routing {routing!r} ({', '.join(ROUTINGS)})")
    if global_tokens <= 0 or experts <= 0 or topk <= 0 or topk > experts:
        raise ValueError("global_tokens/experts/topk must be positive and topk <= experts")
    lightest = WEIGHT_FLOOR / (WEIGHT_FLOOR + (int(topk) - 1) * (WEIGHT_FLOOR + WEIGHT_SPAN - 1))
    if lightest <= 1.5 / 32:
        raise ValueError(f"top-{topk} leaves a gate weight of {lightest:.3f}, too close to the "
                         "oracle's 1/32 tolerance to prove every expert's contribution")

    # Keyed BLAKE2b as a deterministic random oracle over the coordinate tuple:
    # stdlib, byte-stable on every runtime, and uniform by construction.
    key = (int(seed) & _MASK64).to_bytes(8, "little")

    def counter(token: int, slot: int, attempt: int, stream: int) -> int:
        message = struct.pack("<4Q", token, slot, attempt, stream)
        return int.from_bytes(
            hashlib.blake2b(message, key=key, digest_size=8).digest(), "little"
        )

    # A trace supplies the expert choices; the gate weights stay counter-generated either way,
    # since the capture records which experts a token went to and not their weights. The window
    # is the trace's first global_tokens rows, repeated from the start if the trace is shorter.
    trace = load_trace(routing, phase, int(experts), int(topk)) if routing in TRACES else None
    indices, weights = [], []
    for token in range(int(global_tokens)):
        selected, used = [], set()
        for slot in range(int(topk) if trace is None else 0):
            attempt = 0
            while True:
                expert = counter(token, slot, attempt, 0) % int(experts)
                if expert not in used:
                    used.add(expert)
                    selected.append(expert)
                    break
                attempt += 1
        if trace is not None:
            selected = trace[token % trace.shape[0]].tolist()
        # Gate weights stay within a 4:3 ratio of each other, so every expert carries a share of
        # the combined output well above the oracle's tolerance (at top-16 at least 4.7% against
        # 3.125%). A wider range let a dropped or doubled low-weight expert pass unnoticed.
        raw = [WEIGHT_FLOOR + counter(token, slot, 0, 1) % WEIGHT_SPAN for slot in range(int(topk))]
        denominator = float(sum(raw))
        indices.append(selected)
        weights.append([value / denominator for value in raw])
    return (
        torch.tensor(indices, dtype=torch.int64),
        torch.tensor(weights, dtype=torch.float32),
    )


def rank_slice(idx, weights, rank: int, tokens_per_rank: int):
    lo = rank * tokens_per_rank
    return idx[lo:lo + tokens_per_rank].contiguous(), weights[lo:lo + tokens_per_rank].contiguous()


def rank_activations(tokens: int, hidden: int, seed: int, rank: int, device,
                     dtype=torch.bfloat16):
    """Exact counter-derived inputs with a quantization-safe source-token prefix."""
    source = torch.arange(tokens, device=device, dtype=torch.int64) + rank * tokens
    return activations_for_source_ids(source, hidden, seed, dtype)


def activations_for_source_ids(source, hidden: int, seed: int, dtype=torch.bfloat16):
    """Materialize canonical activations for arbitrary global source-token IDs."""
    if hidden < SOURCE_ID_COLUMNS:
        raise ValueError(f"hidden must be at least {SOURCE_ID_COLUMNS}")
    source = source.to(torch.int64)
    column = torch.arange(hidden, device=source.device, dtype=torch.int64)
    # Integer lattice, frozen (the oracle regenerates these exact bytes):
    # 131/17/19 are odd multipliers coprime to the prime modulus 257, so  distinct (source, column, seed)
    # land on distinct residues and corruption cannot alias into a correct-looking pattern; %257-128 yields k in
    # [-128, 128] and k/64 is exactly representable in bfloat16, so the oracle's bit-exact payload compare sees 
    # transport corruption, never representation error.
    values = (source[:, None] * 131 + column[None, :] * 17 + int(seed) * 19) % 257 - 128
    output = values.to(dtype).mul_(1 / 64)
    if bool((source < 0).any().item()) or bool((source >= (1 << SOURCE_ID_BITS)).any().item()):
        raise ValueError("source token ID is outside the bounded identity contract")
    source_columns = torch.arange(SOURCE_ID_BITS, device=source.device, dtype=torch.int64)
    source_bits = ((source[:, None] >> source_columns[None, :]) & 1) * 2 - 1
    # Magnitude one sits inside the ordinary [-2, 2] activation range, so the identity cannot set
    # an FP8 block scale. Decode depends only on sign and remains stable after dequantization.
    output[:, :SOURCE_ID_BITS] = source_bits.to(dtype)
    return output


def decode_source_ids(payload):
    """Decode and validate source IDs carried by rank_activations."""
    if payload.ndim != 2 or payload.shape[1] < SOURCE_ID_COLUMNS:
        raise ValueError("received payload cannot carry the source-token prefix")
    prefix = payload[:, :SOURCE_ID_COLUMNS].float()
    if not bool(torch.isfinite(prefix).all().item()) or bool((prefix.abs() < 0.25).any().item()):
        raise ValueError("received source-token prefix is not quantization-stable")
    bits = prefix >= 0
    powers = 1 << torch.arange(SOURCE_ID_BITS, device=payload.device, dtype=torch.int64)
    source = (bits[:, :SOURCE_ID_BITS].to(torch.int64) * powers).sum(dim=1)
    return source


def routing_locality(idx, experts_per_rank: int, ep_size: int, tokens_per_rank: int,
                     gpus_per_node: int, scale_up_domain: int = None) -> dict:
    """Locality of rank-deduplicated payload copies under packed placement."""
    gt = idx.shape[0]
    assignments = (idx // experts_per_rank).clamp(max=ep_size - 1)
    destinations = torch.zeros((gt, ep_size), dtype=torch.bool)
    destinations.scatter_(1, assignments, True)
    token, dest = destinations.nonzero(as_tuple=True)
    src = (token // max(1, tokens_per_rank)).clamp(max=ep_size - 1)
    sud = scale_up_domain or (gpus_per_node * ep_size)                  # default: all one domain
    phys = torch.arange(ep_size, dtype=torch.int64)
    pd, ps = phys[dest], phys[src]
    local = (dest == src)
    same_node = (pd // gpus_per_node) == (ps // gpus_per_node)
    same_dom = (pd // sud) == (ps // sud)
    n = dest.numel()
    return {
        "placement": "packed",
        "local_rank_fraction": float(local.float().mean()),
        "same_node_fraction": float(same_node.float().mean()),
        "same_scaleup_domain_fraction": float(same_dom.float().mean()),
        "cross_node_fraction": float((~same_node).float().mean()),
        "cross_domain_fraction": float((~same_dom).float().mean()),
        "gpus_per_node": gpus_per_node, "scale_up_domain": sud, "copies": int(n),
    }


def routing_stats(idx, experts: int, experts_per_rank: int) -> dict:
    """Realized routing properties for the GLOBAL trace — published per point so the
    fan-out / load can never be silently misread. idx is the global [gt, topk] tensor;
    """
    ep = max(1, experts // max(1, experts_per_rank))
    ranks = (idx // experts_per_rank)                       # [gt, topk] destination rank per assignment
    # unique destination ranks per token (fan-out)
    onehot = torch.zeros(idx.shape[0], ep, dtype=torch.bool)
    onehot.scatter_(1, ranks.clamp(max=ep - 1), True)
    fanout = onehot.sum(dim=1)                              # [gt]
    hist = torch.bincount(fanout, minlength=ep + 1)[1:ep + 1].tolist()  # counts for fan-out 1..ep
    load = torch.bincount(idx.reshape(-1), minlength=experts).float()
    # Keep expert assignments (compute load) separate from rank-deduplicated payload copies
    # (network load). Conflating them overstates traffic when two experts share a rank.
    assignment_load = torch.bincount(
        ranks.reshape(-1).clamp(max=ep - 1), minlength=ep
    ).float()
    payload_load = onehot.sum(dim=0).float()
    # One-number imbalance summaries so a row is self-describing for the distribution-sensitivity
    # suite (no need to read the full histograms): CV = std/mean of the load; hotspot_ratio =
    # worst expert load over the mean.
    def _cv(t):
        m = float(t.mean())
        return float(t.std(unbiased=False) / m) if m > 0 else 0.0
    expert_load_cv = _cv(load)
    assignment_rank_cv = _cv(assignment_load)
    payload_rank_cv = _cv(payload_load)
    hotspot_ratio = float(load.max() / load.mean()) if float(load.mean()) > 0 else 0.0
    # Empty experts capture compute skew; empty destination ranks capture network skew.
    empty_expert_count = int((load == 0).sum())
    empty_rank_count = int((payload_load == 0).sum())
    return {
        "fanout_mean": float(fanout.float().mean()),
        "fanout_min": int(fanout.min()), "fanout_max": int(fanout.max()),
        "fanout_histogram": hist,                          # index k-1 = #tokens with fan-out k
        "expert_assignments_per_rank": [int(x) for x in assignment_load.tolist()],
        "payload_copies_per_rank": [int(x) for x in payload_load.tolist()],
        "routed_copies": int(fanout.sum()),                # total (token, dest-rank) pairs
        "expert_load_min": int(load.min()), "expert_load_max": int(load.max()),
        "expert_load_mean": float(load.mean()), "expert_load_cv": expert_load_cv,
        "expert_assignment_rank_cv": assignment_rank_cv,
        "payload_rank_cv": payload_rank_cv, "hotspot_ratio": hotspot_ratio,
        "empty_expert_count": empty_expert_count, "empty_rank_count": empty_rank_count,
    }
