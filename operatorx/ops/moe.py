from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from operatorx.core import parallel
from operatorx.core.op import OpSpec
from operatorx.core.op_registry import register
from operatorx.ops.gemm import ELEMENT_DTYPES, check_operand

SCORING = {"softmax", "sigmoid", "sqrtsoftplus"}
ACTIVATIONS = {"silu", "gelu", "gelu_tanh", "swigluoai", "situ", "swiglustep"}
GATE_DTYPES = {"bf16", "fp32"}
DISTRIBUTIONS = {"natural", "balanced", "single_hot"}
# vLLM's FusedMoEQuantConfig slots
EXPERT_OPERANDS = ("a1", "w1", "w2", "a2")
SHARED_OPERANDS = ("a1", "w1", "w2")


def _keys(d: Any, where: str, required: set[str], optional: set[str] = frozenset()) -> None:
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be a dict, got {d!r}")
    missing, extra = required - set(d), set(d) - required - set(optional)
    if missing or extra:
        raise ValueError(f"{where}: missing {sorted(missing)}, unknown {sorted(extra)}")


def _pos_int(v: Any, where: str) -> None:
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        raise ValueError(f"{where} must be a positive int, got {v!r}")


def _number(v: Any, where: str) -> None:
    if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool)):
        raise ValueError(f"{where} must be a number or null, got {v!r}")


def _check_operands(d: dict, where: str, operands: tuple[str, ...]) -> None:
    for name in operands:
        check_operand(d[name], f"{where}.{name}")


def _check_experts(e: Any) -> None:
    _keys(e, "experts", {"num", "top_k", "inter", *EXPERT_OPERANDS}, {"bias", "latent", "latent_norm", "zero"})
    for k in ("num", "top_k", "inter"):
        _pos_int(e[k], f"experts.{k}")
    if e["top_k"] > e["num"]:
        raise ValueError("experts.top_k exceeds experts.num")
    if e.get("latent") is not None:
        _pos_int(e["latent"], "experts.latent")
    if not isinstance(e.get("zero", 0), int) or e.get("zero", 0) < 0:
        raise ValueError("experts.zero must be a non-negative int")
    for k in ("bias", "latent_norm"):
        if not isinstance(e.get(k, False), bool):
            raise ValueError(f"experts.{k} must be a bool")
    if e.get("latent_norm") and not e.get("latent"):
        raise ValueError("experts.latent_norm needs experts.latent")
    _check_operands(e, "experts", EXPERT_OPERANDS)


def _check_router(r: Any, num_experts: int) -> None:
    _keys(r, "router", {"gate", "scoring", "select"}, {"bias", "renormalize", "scale", "weight_on_input"})
    _keys(r["gate"], "router.gate", {"dtype"}, {"logits"})
    for k in ("dtype", "logits"):
        if r["gate"].get(k, "bf16") not in GATE_DTYPES:
            raise ValueError(f"router.gate.{k} must be one of {sorted(GATE_DTYPES)}")
    if r["scoring"] not in SCORING:
        raise ValueError(f"router.scoring must be one of {sorted(SCORING)}")
    s = r["select"]
    kind = s.get("kind") if isinstance(s, dict) else None
    if kind == "topk":
        _keys(s, "router.select", {"kind"})
    elif kind == "grouped_topk":
        _keys(s, "router.select", {"kind", "groups", "topk_groups"})
        _pos_int(s["groups"], "router.select.groups")
        _pos_int(s["topk_groups"], "router.select.topk_groups")
        if num_experts % s["groups"] or s["topk_groups"] > s["groups"]:
            raise ValueError("router.select: groups must divide experts.num and topk_groups <= groups")
    elif kind == "hash":
        _keys(s, "router.select", {"kind", "vocab"})
        _pos_int(s["vocab"], "router.select.vocab")
    else:
        raise ValueError(f"router.select.kind must be topk, grouped_topk or hash, got {s!r}")
    for k in ("bias", "renormalize", "weight_on_input"):
        if not isinstance(r.get(k, False), bool):
            raise ValueError(f"router.{k} must be a bool")
    _number(r.get("scale"), "router.scale")


def _check_activation(a: Any) -> None:
    _keys(a, "activation", {"kind"}, {"gated", "interleaved", "limit", "alpha", "beta"})
    if a["kind"] not in ACTIVATIONS:
        raise ValueError(f"activation.kind must be one of {sorted(ACTIVATIONS)}")
    for k, default in (("gated", True), ("interleaved", False)):
        if not isinstance(a.get(k, default), bool):
            raise ValueError(f"activation.{k} must be a bool")
    for k in ("limit", "alpha", "beta"):
        _number(a.get(k), f"activation.{k}")


def _check_shared(s: Any) -> None:
    _keys(s, "shared", {"count", "inter", *SHARED_OPERANDS}, {"gate"})
    _pos_int(s["count"], "shared.count")
    _pos_int(s["inter"], "shared.inter")
    if s.get("gate") not in (None, "sigmoid"):
        raise ValueError("shared.gate must be null or 'sigmoid'")
    _check_operands(s, "shared", SHARED_OPERANDS)


def _check_routing(r: Any) -> None:
    _keys(r, "routing", {"distribution", "seed"})
    d = r["distribution"]
    if isinstance(d, dict):
        _keys(d, "routing.distribution", {"kind", "s"})
        if d["kind"] != "zipf":
            raise ValueError("routing.distribution dict must be {'kind': 'zipf', 's': ...}")
        _number(d["s"], "routing.distribution.s")
    elif d not in DISTRIBUTIONS:
        raise ValueError(f"routing.distribution must be one of {sorted(DISTRIBUTIONS)} or a zipf dict")
    if not isinstance(r["seed"], int) or isinstance(r["seed"], bool):
        raise ValueError("routing.seed must be an int")


@dataclass(frozen=True)
class MoeArgs:
    """y[T,H] = shared(x) + sum over the selected experts e of w_e * expert_e(x).

    From the router GEMM on normed x [T, H] to the combined output (residual/norms outside).
    Operands are gemm operand descriptors.

    experts: {"num": E, "top_k": K, "inter": I, "a1", "w1", "w2", "a2",
              "bias"?: bool, "latent"?: L, "latent_norm"?: bool, "zero"?: n}
      a1 expert input, w1 fused gate/up [2I, H], w2 down [H, I], a2 intermediate activation.
      latent: experts at width L with bf16 H->L / L->H projections (latent_norm: RMSNorm
      before L->H). zero: identity experts.
    router: {"gate": {"dtype", "logits"?}, "scoring": softmax|sigmoid|sqrtsoftplus,
             "select": {"kind": "topk"} | {"kind": "grouped_topk", "groups", "topk_groups"}
                       | {"kind": "hash", "vocab"},
             "bias"?: score-correction bias, "renormalize"?, "scale"?: routed scaling factor,
             "weight_on_input"?: router weight applied to the expert input}
      gate.dtype: router weight dtype; gate.logits: logits dtype (default gate.dtype).
    activation: {"kind", "gated"?: default true, "interleaved"?: gate/up rows interleaved
                 in w1 (default false: [gate; up]), "limit"?, "alpha"?, "beta"?}
      swigluoai: alpha scales the gate sigmoid, beta offsets up, limit clamps. situ: alpha and beta
      soft-cap the gate and up halves (alpha*tanh(g/alpha)*sigmoid(g) * beta*tanh(u/beta)).
    shared: null | {"count", "inter", "a1", "w1", "w2", "gate"?: null|"sigmoid"}
    routing: {"distribution": "natural" | "balanced" | "single_hot" | {"kind": "zipf", "s"}, "seed"}
      natural: the router's own choice on seeded random inputs; otherwise forced: balanced
      evenly, zipf p ~ 1/rank^s, single_hot expert 0 + top_k-1 random. Weights stay the router's.
    parallel: {"tp", "dp", "ep"} - tokens is each dp group's batch; hidden/experts the full layer.
    """
    tokens: int
    hidden: int
    experts: dict
    router: dict
    activation: dict
    shared: dict | None = None
    routing: dict | None = None
    out: str = "bf16"

    def __post_init__(self):
        _pos_int(self.tokens, "tokens")
        _pos_int(self.hidden, "hidden")
        _check_experts(self.experts)
        _check_router(self.router, self.experts["num"])
        _check_activation(self.activation)
        if self.shared is not None:
            _check_shared(self.shared)
        _check_routing(self.routing if self.routing is not None else {"distribution": "natural", "seed": 0})
        if self.out not in ELEMENT_DTYPES:
            raise ValueError(f"out {self.out!r} not in {sorted(ELEMENT_DTYPES)}")


# relative output error an operand quantized inside the op may add (as ops/gemm.py)
_QUANTIZED_IN_OP = {"e4m3": 0.1, "e5m2": 0.2, "int8": 0.1, "e2m1": 0.35, "int4": 0.35}


def _stored(prefix: str, operand: dict) -> dict:
    return {prefix + ("_" + k if k else ""): v for k, v in operand.items()}


def _operand(data: dict, prefix: str) -> dict:
    return {k[len(prefix):].lstrip("_"): v for k, v in data.items() if k == prefix or k.startswith(prefix + "_")}


def _one_group(args: dict) -> None:
    if (args.get("parallel") or {}).get("dp", 1) > 1:
        raise NotImplementedError("reference data for several data-parallel groups")
    if args["experts"].get("zero"):
        raise NotImplementedError("reference for identity experts")
    if not args["activation"].get("gated", True):
        raise NotImplementedError("reference for ungated expert activations")
    if args["activation"]["kind"] not in ("silu", "swigluoai", "situ", "gelu", "gelu_tanh"):
        raise NotImplementedError(f"reference for activation {args['activation']['kind']!r}")


def forced_ids(distribution, tokens: int, experts: int, top_k: int, seed: int):
    """[tokens, top_k] expert ids with the requested expert-load distribution."""
    import torch
    g = torch.Generator().manual_seed(seed)
    if distribution == "balanced":  # round-robin: every expert gets tokens * top_k / experts
        ids = (torch.arange(tokens * top_k) % experts).view(tokens, top_k)
        return ids[:, torch.randperm(top_k, generator=g)]
    if distribution == "single_hot":  # expert 0 in every token, the rest random
        rest = torch.stack([torch.randperm(experts - 1, generator=g)[: top_k - 1] + 1 for _ in range(tokens)])
        return torch.cat([torch.zeros(tokens, 1, dtype=torch.long), rest], dim=1)
    p = 1.0 / torch.arange(1, experts + 1, dtype=torch.float64) ** distribution["s"]  # zipf over expert rank
    ranked = torch.randperm(experts, generator=g)
    return ranked[torch.multinomial(p.expand(tokens, -1), top_k, replacement=False, generator=g)]


def weights(args: dict, device: str = "cpu") -> dict:
    """The layer's weights, seeded by routing.seed, each N(0, 1/fan-in):
    "router" [E, H] (+ "router_bias" [E]); "w1" [E * 2I, W] and "w2" [E * W, I], every expert's
    rows stacked and stored as their descriptors say (ops/quant.py; W = latent or hidden), with
    "b1" [E, 2I] / "b2" [E, W] when experts.bias; "latent_down" [L, H], "latent_up" [H, L] and
    "latent_norm" [L]; "shared_w1" [2S, H], "shared_w2" [H, S] (S = shared inter x count) and
    "shared_gate" [1, H]; "tid2eid" [vocab, top_k] for hash selection."""
    import torch

    from operatorx.ops import quant
    _one_group(args)
    ex, rt, sh, hidden = args["experts"], args["router"], args.get("shared"), args["hidden"]
    seed = (args.get("routing") or {}).get("seed", 0)
    g = torch.Generator(device=device).manual_seed(seed)
    count, inter, width = ex["num"], ex["inter"], ex.get("latent") or hidden

    def normal(*shape, fan_in):
        return torch.randn(*shape, generator=g, device=device) * fan_in ** -0.5

    out = {"router": quant.codes(normal(count, hidden, fan_in=hidden), rt["gate"]["dtype"])}
    if rt.get("bias"):
        out["router_bias"] = normal(count, fan_in=100.0)
    for name, shape, d in (("w1", (count * 2 * inter, width), ex["w1"]), ("w2", (count * width, inter), ex["w2"])):
        if "scale" in d and (d["scale"]["group"][0] == -1 or shape[0] // count % d["scale"]["group"][0]):
            raise NotImplementedError("a scale group spanning experts")
        out.update(_stored(name, quant.weight(shape, d, g, shape[1] ** -0.5)))
    if ex.get("bias"):
        out.update(b1=normal(count, 2 * inter, fan_in=100.0), b2=normal(count, width, fan_in=100.0))
    if ex.get("latent"):
        out["latent_down"] = normal(width, hidden, fan_in=hidden).to(torch.bfloat16)
        out["latent_up"] = normal(hidden, width, fan_in=width).to(torch.bfloat16)
        if ex.get("latent_norm"):
            out["latent_norm"] = torch.ones(width, device=device, dtype=torch.bfloat16)
    if sh is not None:
        total = sh["inter"] * sh["count"]
        out.update(_stored("shared_w1", quant.weight((2 * total, hidden), sh["w1"], g, hidden ** -0.5)))
        out.update(_stored("shared_w2", quant.weight((hidden, total), sh["w2"], g, total ** -0.5)))
        if sh.get("gate") == "sigmoid":
            out["shared_gate"] = normal(1, hidden, fan_in=hidden).to(torch.bfloat16)
    if rt["select"]["kind"] == "hash":
        vocab = rt["select"]["vocab"]
        out["tid2eid"] = torch.rand(vocab, count, generator=g, device=device).topk(ex["top_k"]).indices
    return out


def inputs(args: dict, device: str = "cpu") -> dict:
    """{"x": [T, H]} bf16 N(0, 1), seeded; "input_ids" [T] for hash selection; "expert_ids"
    [T, top_k] when routing forces the expert choice."""
    import torch
    _one_group(args)
    tokens, ex, rt = args["tokens"], args["experts"], args["router"]
    routing = args.get("routing") or {"distribution": "natural", "seed": 0}
    g = torch.Generator(device=device).manual_seed(routing["seed"] * 1000003 + tokens)
    out = {"x": torch.randn(tokens, args["hidden"], generator=g, device=device).to(torch.bfloat16)}
    if rt["select"]["kind"] == "hash":
        out["input_ids"] = torch.randint(0, rt["select"]["vocab"], (tokens,), generator=g, device=device)
    if routing["distribution"] != "natural":
        out["expert_ids"] = forced_ids(routing["distribution"], tokens, ex["num"], ex["top_k"],
                                       routing["seed"]).to(device)
    return out


def _activate(h, act: dict):
    """A gated expert activation on [.., 2I] -> [.., I]: w1's output holds a gate and an up half."""
    import torch
    inter = h.shape[-1] // 2
    gate, up = (h[..., 0::2], h[..., 1::2]) if act.get("interleaved") else (h[..., :inter], h[..., inter:])
    kind, limit = act["kind"], act.get("limit")
    if kind == "situ":
        alpha, beta = act.get("alpha", 1.0), act.get("beta", 1.0)
        return alpha * torch.tanh(gate / alpha) * torch.sigmoid(gate) * beta * torch.tanh(up / beta)
    if limit is not None:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    if kind == "swigluoai":
        return gate * torch.sigmoid(act.get("alpha", 1.702) * gate) * (up + (act.get("beta") or 0.0))
    if kind == "silu":
        return torch.nn.functional.silu(gate) * up
    return torch.nn.functional.gelu(gate, approximate="tanh" if kind == "gelu_tanh" else "none") * up


def _route(args: dict, data: dict, x, rows):
    """(expert ids, weights) [R, top_k] of the given tokens: the router's own choice, or the one
    hash selection or forced routing fixes, weighted by the router's scores either way."""
    import torch
    ex, rt = args["experts"], args["router"]
    logits = x @ data["router"].float().T
    scores = {"softmax": lambda v: torch.softmax(v, dim=-1), "sigmoid": torch.sigmoid,
              "sqrtsoftplus": lambda v: torch.sqrt(torch.nn.functional.softplus(v))}[rt["scoring"]](logits)
    if "expert_ids" in data:
        ids = data["expert_ids"][rows]
    elif rt["select"]["kind"] == "hash":
        ids = data["tid2eid"][data["input_ids"][rows]]
    else:
        choice = scores + data["router_bias"] if "router_bias" in data else scores
        if rt["select"]["kind"] == "grouped_topk":  # keep the groups with the largest top-2 sums
            groups, keep = rt["select"]["groups"], rt["select"]["topk_groups"]
            grouped = choice.view(choice.shape[0], groups, -1)
            top = grouped.topk(min(2, grouped.shape[-1]), dim=-1).values.sum(-1).topk(keep, dim=-1).indices
            mask = torch.zeros_like(grouped, dtype=torch.bool).scatter_(
                1, top[..., None].expand(-1, -1, grouped.shape[-1]), True).view_as(choice)
            choice = choice.masked_fill(~mask, float("-inf"))
        ids = choice.topk(ex["top_k"], dim=-1).indices
    weight = scores.gather(1, ids)
    if rt.get("renormalize"):
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-20)
    return ids, weight * (rt.get("scale") or 1.0)


def reference(args: dict, data: dict, rows=None):
    """The op's output (its given tokens), fp32, on the data's device."""
    import torch

    from operatorx.ops import quant
    ex, rt, sh, act = args["experts"], args["router"], args.get("shared"), args["activation"]
    inter, width = ex["inter"], ex.get("latent") or args["hidden"]
    index = torch.arange(data["x"].shape[0], device=data["x"].device)
    index = index if rows is None else index[rows]
    x = data["x"][index].float()
    ids, weight = _route(args, data, x, index)
    h = x @ data["latent_down"].float().T if "latent_down" in data else x
    w1, w2 = _operand(data, "w1"), _operand(data, "w2")
    routed = torch.zeros(len(index), width, device=x.device)
    for e in ids.unique().tolist():  # one expert's weights at a time
        token, slot = (ids == e).nonzero(as_tuple=True)
        share = weight[token, slot][:, None]
        own = h[token] * share if rt.get("weight_on_input") else h[token]
        mid = own @ quant.value(w1, ex["w1"], slice(e * 2 * inter, (e + 1) * 2 * inter)).T
        if "b1" in data:
            mid = mid + data["b1"][e].float()
        y = _activate(mid, act) @ quant.value(w2, ex["w2"], slice(e * width, (e + 1) * width)).T
        if "b2" in data:
            y = y + data["b2"][e].float()
        routed.index_add_(0, token, y if rt.get("weight_on_input") else y * share)
    if "latent_up" in data:
        if "latent_norm" in data:
            routed = routed * torch.rsqrt(routed.pow(2).mean(-1, keepdim=True) + 1e-6) * data["latent_norm"].float()
        routed = routed @ data["latent_up"].float().T
    if sh is None:
        return routed
    shared = _activate(x @ quant.value(_operand(data, "shared_w1"), sh["w1"]).T, act) \
        @ quant.value(_operand(data, "shared_w2"), sh["w2"]).T
    if "shared_gate" in data:
        shared = shared * torch.sigmoid(x @ data["shared_gate"].float().T)
    return routed + shared


def tolerance(args: dict) -> float:
    ex, sh = args["experts"], args.get("shared") or {}
    in_op = [d["dtype"] for d in (ex["a1"], ex["a2"], sh.get("a1", {"dtype": "bf16"})) if "scale" in d]
    return min(0.6, max(0.02, sum(_QUANTIZED_IN_OP.get(t, 0.0) ** 2 for t in in_op) ** 0.5))


MOE = OpSpec(
    type="moe",
    arg_schema=MoeArgs,
    description="y = shared(x) + sum_{e in topk(route(x))} w_e * expert_e(x)",
    parallel_axes=parallel.MOE_AXES,
    sweep="tokens",
    weights=weights,
    inputs=inputs,
    reference=reference,
    tolerance=tolerance,
)

register(MOE)
