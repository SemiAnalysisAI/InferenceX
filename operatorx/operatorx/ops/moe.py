from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from operatorx.core import parallel
from operatorx.core.op import OpSpec
from operatorx.core.op_registry import register
from operatorx.ops.gemm import ELEMENT_DTYPES, check_operand, error_budget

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





def _one_group(args: dict) -> None:
    if args["experts"].get("zero"):
        raise NotImplementedError("reference for identity experts")
    if not args["activation"].get("gated", True):
        raise NotImplementedError("reference for ungated expert activations")
    if args["activation"]["kind"] not in ("silu", "swigluoai", "situ", "gelu", "gelu_tanh"):
        raise NotImplementedError(f"reference for activation {args['activation']['kind']!r}")


def forced_ids(distribution, tokens: int, experts: int, top_k: int, seed: int, group: int = 0):
    """[tokens, top_k] expert ids with the requested expert-load distribution. Data-parallel groups
    draw their own tokens from one distribution over all of them (group 0 as a single group does)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    own = g if group == 0 else torch.Generator().manual_seed(seed * 1000 + group)
    if distribution == "balanced":  # round-robin over every group's slots: equal load on every expert
        ids = ((torch.arange(tokens * top_k) + group * tokens * top_k) % experts).view(tokens, top_k)
        return ids[:, torch.randperm(top_k, generator=own)]
    if distribution == "single_hot":  # expert 0 in every token of every group, the rest random
        rest = torch.stack([torch.randperm(experts - 1, generator=own)[: top_k - 1] + 1 for _ in range(tokens)])
        return torch.cat([torch.zeros(tokens, 1, dtype=torch.long), rest], dim=1)
    p = 1.0 / torch.arange(1, experts + 1, dtype=torch.float64) ** distribution["s"]  # zipf over expert rank
    ranked = torch.randperm(experts, generator=g)  # the same ranking in every group
    return ranked[torch.multinomial(p.expand(tokens, -1), top_k, replacement=False, generator=own)]


def data(args: dict, device: str = "cpu", group: int = 0) -> dict:
    """The case's tensors, seeded by routing.seed; a data-parallel group's activations, token ids and
    forced expert ids also by its number. Activations: "x" [T, H] bf16 N(0, 1);
    "input_ids" [T] for hash selection; "expert_ids" [T, top_k] when routing forces the expert
    choice. Weights, each N(0, 1/fan-in):
    "router" [E, H] (+ "router_bias" [E]); "w1" [E * 2I, W] and "w2" [E * W, I], every expert's
    rows stacked (W = latent or hidden), in their element type when that is a float type and in
    bf16 when it is a quantized one (quantizing is the implementation's job), with
    "b1" [E, 2I] / "b2" [E, W] when experts.bias; "latent_down" [L, H], "latent_up" [H, L] and
    "latent_norm" [L]; "shared_w1" [2S, H], "shared_w2" [H, S] (S = shared inter x count) and
    "shared_gate" [1, H]; "tid2eid" [vocab, top_k] for hash selection."""
    import torch

    from operatorx.ops import tensors
    _one_group(args)
    ex, rt, sh, hidden = args["experts"], args["router"], args.get("shared"), args["hidden"]
    seed = (args.get("routing") or {}).get("seed", 0)
    g = torch.Generator(device=device).manual_seed(seed)
    count, inter, width = ex["num"], ex["inter"], ex.get("latent") or hidden

    def normal(*shape, fan_in):
        return torch.randn(*shape, generator=g, device=device) * fan_in ** -0.5

    out = {"router": normal(count, hidden, fan_in=hidden).to(tensors.plain(rt["gate"]["dtype"]))}
    if rt.get("bias"):
        out["router_bias"] = normal(count, fan_in=100.0)
    for name, shape, d in (("w1", (count * 2 * inter, width), ex["w1"]), ("w2", (count * width, inter), ex["w2"])):
        out[name] = tensors.normal(shape, g, shape[1] ** -0.5, tensors.plain(d["dtype"]))
    if ex.get("bias"):
        out.update(b1=normal(count, 2 * inter, fan_in=100.0), b2=normal(count, width, fan_in=100.0))
    if ex.get("latent"):
        out["latent_down"] = normal(width, hidden, fan_in=hidden).to(torch.bfloat16)
        out["latent_up"] = normal(hidden, width, fan_in=width).to(torch.bfloat16)
        if ex.get("latent_norm"):
            out["latent_norm"] = torch.ones(width, device=device, dtype=torch.bfloat16)
    if sh is not None:
        total = sh["inter"] * sh["count"]
        out["shared_w1"] = tensors.normal((2 * total, hidden), g, hidden ** -0.5, tensors.plain(sh["w1"]["dtype"]))
        out["shared_w2"] = tensors.normal((hidden, total), g, total ** -0.5, tensors.plain(sh["w2"]["dtype"]))
        if sh.get("gate") == "sigmoid":
            out["shared_gate"] = normal(1, hidden, fan_in=hidden).to(torch.bfloat16)
    if rt["select"]["kind"] == "hash":
        vocab = rt["select"]["vocab"]
        out["tid2eid"] = torch.rand(vocab, count, generator=g, device=device).topk(ex["top_k"]).indices
    tokens = args["tokens"]
    routing = args.get("routing") or {"distribution": "natural", "seed": 0}
    g = torch.Generator(device=device).manual_seed(routing["seed"] * 1000003 + tokens + 15485863 * group)
    out["x"] = torch.randn(tokens, hidden, generator=g, device=device).to(torch.bfloat16)
    if rt["select"]["kind"] == "hash":
        out["input_ids"] = torch.randint(0, rt["select"]["vocab"], (tokens,), generator=g, device=device)
    if routing["distribution"] != "natural":
        out["expert_ids"] = forced_ids(routing["distribution"], tokens, ex["num"], ex["top_k"],
                                       routing["seed"], group).to(device)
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


# how far a router's logit may sit from the reference's, as a fraction of itself: two units in the
# last place of the type the router produces it in
_LOGIT_SLACK = {"bf16": 2.0 ** -7, "fp32": 2.0 ** -22}


def _logits(args: dict, data: dict, x):
    """The router's logits [R, experts], in the type the router produces them in."""
    from operatorx.ops import tensors
    gate = args["router"]["gate"]
    return (x @ data["router"].float().T).to(tensors.plain(gate.get("logits", gate["dtype"]))).float()


def _scores(scoring: str, logits, slack=None):
    """The routing scores of the logits; with slack, of the logits moved by it (softmax: against
    the unmoved normalizer)."""
    import torch
    if scoring == "softmax":
        scores = torch.softmax(logits, dim=-1)
        return scores if slack is None else scores * torch.exp(slack)
    moved = logits if slack is None else logits + slack
    return torch.sigmoid(moved) if scoring == "sigmoid" else torch.sqrt(torch.nn.functional.softplus(moved))


def _select(args: dict, data: dict, logits, slack=None):
    """(expert ids [R, top_k], settled [R]) of the router's own choice. settled: no rounding of the
    logits within slack of themselves changes the set, so every member's lowest score is above
    every other expert's highest (and so for the groups a grouped selection keeps)."""
    import torch
    ex, rt = args["experts"], args["router"]
    bias = data.get("router_bias", 0.0)
    choice = _scores(rt["scoring"], logits) + bias
    low = high = choice
    if slack is not None:
        low, high = (_scores(rt["scoring"], logits, s * logits.abs() * slack) + bias for s in (-1, 1))
    settled = torch.ones(choice.shape[0], dtype=torch.bool, device=choice.device)
    if rt["select"]["kind"] == "grouped_topk":  # keep the groups with the largest top-2 sums
        groups, keep = rt["select"]["groups"], rt["select"]["topk_groups"]

        def top2(v):
            g = v.view(v.shape[0], groups, -1)
            return g.topk(min(2, g.shape[-1]), dim=-1).values.sum(-1)

        kept = torch.zeros(choice.shape[0], groups, dtype=torch.bool, device=choice.device).scatter_(
            1, top2(choice).topk(keep, dim=-1).indices, True)
        if keep < groups:
            settled &= (top2(low).masked_fill(~kept, float("inf")).amin(-1)
                        > top2(high).masked_fill(kept, float("-inf")).amax(-1))
        mask = kept[..., None].expand(-1, -1, choice.shape[1] // groups).reshape(choice.shape)
        choice, low, high = (v.masked_fill(~mask, float("-inf")) for v in (choice, low, high))
    ids = choice.topk(ex["top_k"], dim=-1).indices
    member = torch.zeros_like(choice, dtype=torch.bool).scatter_(1, ids, True)
    settled &= low.masked_fill(~member, float("inf")).amin(-1) > high.masked_fill(member, float("-inf")).amax(-1)
    return ids, settled


def decided(args: dict, data: dict):
    """[tokens] bool: the tokens whose expert set the reference determines. A router that picks its
    own experts rounds its logits, and where the last expert in and the first one out are within
    that rounding either set is right; hash selection and forced routing leave nothing open."""
    import torch
    rt, x = args["router"], data["x"]
    if "expert_ids" in data or rt["select"]["kind"] == "hash":
        return torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    slack = _LOGIT_SLACK[rt["gate"].get("logits", rt["gate"]["dtype"])]
    return torch.cat([_select(args, data, _logits(args, data, piece.float()), slack)[1] for piece in x.split(4096)])


def _route(args: dict, data: dict, x, rows):
    """(expert ids, weights) [R, top_k] of the given tokens: the router's own choice, or the one
    hash selection or forced routing fixes, weighted by the router's scores either way."""
    rt = args["router"]
    logits = _logits(args, data, x)
    scores = _scores(rt["scoring"], logits)
    if "expert_ids" in data:
        ids = data["expert_ids"][rows]
    elif rt["select"]["kind"] == "hash":
        ids = data["tid2eid"][data["input_ids"][rows]]
    else:
        ids = _select(args, data, logits)[0]
    weight = scores.gather(1, ids)
    if rt.get("renormalize"):
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-20)
    return ids, weight * (rt.get("scale") or 1.0)


def reference(args: dict, data: dict, rows=None):
    """The op's output (its given tokens) on the unquantized tensors, fp32, on the data's device."""
    import torch
    ex, rt, sh, act = args["experts"], args["router"], args.get("shared"), args["activation"]
    inter, width = ex["inter"], ex.get("latent") or args["hidden"]
    index = torch.arange(data["x"].shape[0], device=data["x"].device)
    index = index if rows is None else index[rows]
    x = data["x"][index].float()
    ids, weight = _route(args, data, x, index)
    h = x @ data["latent_down"].float().T if "latent_down" in data else x
    w1, w2 = data["w1"], data["w2"]
    routed = torch.zeros(len(index), width, device=x.device)
    for e in ids.unique().tolist():  # one expert's weights at a time
        token, slot = (ids == e).nonzero(as_tuple=True)
        share = weight[token, slot][:, None]
        own = h[token] * share if rt.get("weight_on_input") else h[token]
        mid = own @ w1[e * 2 * inter:(e + 1) * 2 * inter].float().T
        if "b1" in data:
            mid = mid + data["b1"][e].float()
        y = _activate(mid, act) @ w2[e * width:(e + 1) * width].float().T
        if "b2" in data:
            y = y + data["b2"][e].float()
        routed.index_add_(0, token, y if rt.get("weight_on_input") else y * share)
    if "latent_up" in data:
        if "latent_norm" in data:
            routed = routed * torch.rsqrt(routed.pow(2).mean(-1, keepdim=True) + 1e-6) * data["latent_norm"].float()
        routed = routed @ data["latent_up"].float().T
    if sh is None:
        return routed
    shared = _activate(x @ data["shared_w1"].float().T, act) @ data["shared_w2"].float().T
    if "shared_gate" in data:
        shared = shared * torch.sigmoid(x @ data["shared_gate"].float().T)
    return routed + shared


def tolerance(args: dict) -> float:
    ex, sh = args["experts"], args.get("shared")
    operands = [ex[k] for k in EXPERT_OPERANDS] + ([sh[k] for k in SHARED_OPERANDS] if sh else [])
    return min(0.6, max(0.02, error_budget(operands)))


MOE = OpSpec(
    type="moe",
    arg_schema=MoeArgs,
    description="y = shared(x) + sum_{e in topk(route(x))} w_e * expert_e(x)",
    parallel_axes=parallel.MOE_AXES,
    data=data,
    reference=reference,
    tolerance=tolerance,
    decided=decided,
)

register(MOE)
