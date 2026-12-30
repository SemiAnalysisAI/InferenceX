import argparse
import json
import mmap
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

EXPERTS, TOPK, HIDDEN, INTER, PADDED = 384, 6, 5120, 576, 640
LAYERS = (5, 14, 25, 37)
ROWS = (48, 60, 96, 144, 156)
SWEEP_ROWS = 256
ROUTINGS = ("gate", "skew")


class Checkpoint:
    def __init__(self, snapshot: Path):
        self.snapshot = snapshot
        self.files = json.loads((snapshot / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.open = {}

    def raw(self, name: str) -> torch.Tensor:
        """Return a tensor's bytes as uint8 with a trailing byte dimension folded in."""
        file = self.files[name]
        if file not in self.open:
            with (self.snapshot / file).open("rb") as handle:
                data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY)
            size = struct.unpack("<Q", data[:8])[0]
            self.open[file] = (data, 8 + size, json.loads(data[8 : 8 + size]))
        data, base, header = self.open[file]
        entry = header[name]
        begin, end = entry["data_offsets"]
        flat = torch.frombuffer(data, dtype=torch.uint8, count=end - begin, offset=base + begin)
        return flat.view(*entry["shape"][:-1], -1), entry["dtype"], entry["shape"]

    def tensor(self, name: str, dtype: str, shape: list[int]) -> torch.Tensor:
        raw, found, found_shape = self.raw(name)
        if found != dtype or found_shape != shape:
            raise RuntimeError(f"{name} is {found} {found_shape}, expected {dtype} {shape}")
        return raw


def real_layer(ckpt: Checkpoint, layer: int) -> dict:
    """Return TP rank 0 of 4 of a layer's routed experts, padded the way vLLM loads them."""
    out = {
        "w13": torch.zeros(EXPERTS, 2 * PADDED, HIDDEN // 2, dtype=torch.uint8),
        "w13_s": torch.zeros(EXPERTS, 2 * PADDED, HIDDEN // 32, dtype=torch.uint8),
        "w2": torch.zeros(EXPERTS, HIDDEN, PADDED // 2, dtype=torch.uint8),
        "w2_s": torch.zeros(EXPERTS, HIDDEN, PADDED // 32, dtype=torch.uint8),
    }
    prefix = f"layers.{layer}.ffn"
    wide = 4 * INTER

    def load(expert: int) -> None:
        name = f"{prefix}.experts.{expert}"
        for part, row in (("w1", 0), ("w3", PADDED)):
            weight = ckpt.tensor(f"{name}.{part}.weight", "I8", [wide, HIDDEN // 2])
            scale = ckpt.tensor(f"{name}.{part}.scale", "F8_E8M0", [wide, HIDDEN // 32])
            out["w13"][expert, row : row + INTER] = weight[:INTER]
            out["w13_s"][expert, row : row + INTER] = scale[:INTER]
        weight = ckpt.tensor(f"{name}.w2.weight", "I8", [HIDDEN, wide // 2])
        scale = ckpt.tensor(f"{name}.w2.scale", "F8_E8M0", [HIDDEN, wide // 32])
        out["w2"][expert, :, : INTER // 2] = weight[:, : INTER // 2]
        out["w2_s"][expert, :, : INTER // 32] = scale[:, : INTER // 32]

    load(0)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(load, range(1, EXPERTS)))
    gate = ckpt.tensor(f"{prefix}.gate.weight", "BF16", [EXPERTS, HIDDEN])
    bias = ckpt.tensor(f"{prefix}.gate.bias", "F32", [EXPERTS])
    sink = ckpt.tensor(f"layers.{layer}.attn.attn_sink", "F32", [64])
    out["gate"] = gate.clone().view(torch.bfloat16)
    out["bias"] = bias.clone().view(torch.float32)
    out["sink"] = sink.clone().view(torch.float32)[:16].clone()
    return out


def synthetic_layer(g: torch.Generator) -> dict:
    def draw(low: int, high: int, *shape: int) -> torch.Tensor:
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=g)

    out = {
        "w13": draw(0, 256, EXPERTS, 2 * PADDED, HIDDEN // 2),
        "w13_s": draw(119, 125, EXPERTS, 2 * PADDED, HIDDEN // 32),
        "w2": draw(0, 256, EXPERTS, HIDDEN, PADDED // 2),
        "w2_s": draw(119, 125, EXPERTS, HIDDEN, PADDED // 32),
        "gate": (torch.randn(EXPERTS, HIDDEN, generator=g) * 0.02).bfloat16(),
        "bias": torch.randn(EXPERTS, generator=g) * 0.1,
        "sink": torch.randn(16, generator=g),
    }
    out["w13"][:, INTER:PADDED] = 0
    out["w13"][:, PADDED + INTER :] = 0
    out["w2"][:, :, INTER // 2 :] = 0
    return out


def route(kind: str, x: torch.Tensor, layer: dict, g: torch.Generator):
    """Return the picked experts and their weights. A token never picks an expert twice."""
    rows = x.shape[0]
    if kind == "gate":
        scores = torch.nn.functional.softplus(x.float() @ layer["gate"].float().T).sqrt()
        ids = torch.topk(scores + layer["bias"], TOPK, dim=-1).indices
        weights = scores.gather(1, ids)
    else:
        odds = 1.0 / torch.arange(1, EXPERTS, dtype=torch.float64) ** 1.1
        other = torch.multinomial(odds.expand(rows, -1), TOPK - 1, generator=g)
        ids = torch.cat([torch.full((rows, 1), 5), other + (other >= 5)], 1)
        weights = torch.rand(rows, TOPK, generator=g) + 0.1
    return ids, weights / weights.sum(-1, keepdim=True) * 1.5


def moe_inputs(layer: dict, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    out = {}
    for rows in (*ROWS, SWEEP_ROWS):
        for kind in ROUTINGS if rows != SWEEP_ROWS else ("gate",):
            x = (torch.randn(rows, HIDDEN, generator=g) * 0.5).bfloat16()
            ids, weights = route(kind, x, layer, g)
            out[f"{kind}/{rows}"] = {"x": x, "ids": ids, "weights": weights}
    return out


def main_snapshot(snapshots: Path) -> Path | None:
    """Return the snapshot the server loads (revision main), or None if nothing is mounted."""
    if not any(snapshots.glob("*/model.safetensors.index.json")):
        return None
    snapshot = snapshots / (snapshots.parent / "refs" / "main").read_text().strip()
    if not (snapshot / "model.safetensors.index.json").exists():
        raise RuntimeError(f"revision main points to {snapshot}, which has no checkpoint index")
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    snapshot = main_snapshot(args.snapshots)
    ckpt = Checkpoint(snapshot) if snapshot else None
    routing = {}
    for index, number in enumerate(LAYERS):
        started = time.time()
        if ckpt:
            layer = real_layer(ckpt, number)
        else:
            layer = synthetic_layer(torch.Generator().manual_seed(1000 + index))
        layer["inputs"] = moe_inputs(layer, 2000 + index)
        for key, case in layer["inputs"].items():
            counts = torch.bincount(case["ids"].view(-1), minlength=EXPERTS)
            routing[f"layer{number}/{key}"] = {
                "experts_used": int((counts > 0).sum()),
                "most_picks_of_one_expert": int(counts.max()),
            }
        torch.save(layer, args.out / f"layer{index}.pt")
        print(f"layer {number}: {time.time() - started:.1f} s", flush=True)
    real = "real, TP4 rank 0 share" if ckpt else "SYNTHETIC, the checkpoint is not mounted"
    (args.out / "sources.json").write_text(
        json.dumps(
            {
                "checkpoint": str(ckpt.snapshot) if ckpt else None,
                "layers": list(LAYERS),
                "inputs": {
                    "MoE expert weights and scales": real,
                    "MoE router weight and bias": real.split(",")[0],
                    "attention sink values": real.split(",")[0],
                    "MoE activations": "synthetic, normal with scale 0.5",
                    "routing 'gate'": "the router above applied to synthetic activations",
                    "routing 'skew'": "synthetic, expert 5 in every row and a power law",
                    "attention queries, KV cache, token indices, positions, rotary table": (
                        "synthetic"
                    ),
                },
                "routing": routing,
            }
        )
    )


if __name__ == "__main__":
    main()
