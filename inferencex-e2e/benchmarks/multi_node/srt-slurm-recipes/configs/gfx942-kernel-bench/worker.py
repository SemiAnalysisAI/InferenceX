import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from arms import BLOBS, file_hashes
from prepare import INTER, LAYERS, ROUTINGS, ROWS, SWEEP_ROWS, TOPK

DEVICE = "cuda"
TP = 4
HEADS, HEAD_DIM, NOPE, ROPE = 16, 512, 448, 64
WINDOW, SPARSE_TOPK, BLOCK = 128, 512, 256
# Rows one request decodes per step: one token and five drafts.
STEP = 6
# Enough separate pools that a replay reads more than the GPU's 256 MB last-level cache.
POOLS = 16
REQUEST_SLOTS = 8192
SORT_REPEATS = 8


def digest(tensor: torch.Tensor) -> str:
    """Order-sensitive checksum of a tensor's bytes, computed where the tensor lives."""
    data = tensor.contiguous().view(torch.uint8).view(-1)
    total = 0
    for part, chunk in enumerate(data.split(1 << 26)):
        weight = torch.arange(1, 2 * chunk.numel(), 2, device=chunk.device)
        total = (total * 1000003 + part + int((chunk.long() * weight).sum())) % (1 << 64)
    return f"{total:016x}"


class Case:
    """Work captured once in a CUDA graph, and what to compare after a replay."""

    def __init__(self, calls: int, run, outputs, check=None):
        self.calls, self.outputs = calls, outputs
        self.timed = self.capture(run)
        self.check = self.capture(check) if check else self.timed

    @staticmethod
    def capture(run):
        # The eager calls compile the kernels before the capture.
        run()
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        return graph

    def time(self, replays: int) -> list[float]:
        torch.cuda.synchronize()
        until = time.perf_counter() + 0.03
        while time.perf_counter() < until:
            for _ in range(3):
                self.timed.replay()
            torch.cuda.synchronize()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(replays)
        ]
        for start, end in events:
            start.record()
            self.timed.replay()
            end.record()
        torch.cuda.synchronize()
        return [start.elapsed_time(end) * 1000 / self.calls for start, end in events]

    def result(self) -> dict:
        self.check.replay()
        torch.cuda.synchronize()
        return {name: tensor.cpu().clone() for name, tensor in self.outputs().items()}


def moe_cases(inputs: Path, digests: dict) -> tuple[dict, object]:
    from vllm.models.deepseek_v41.amd.largestep.moe import LargeStepMoE, _Scratch
    from vllm.models.deepseek_v41.amd.mono.weights942 import moe_copies
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    device = torch.device(DEVICE)
    blocks, steps = [], []
    for index in range(len(LAYERS)):
        layer = torch.load(inputs / f"layer{index}.pt", mmap=True)
        plain = [layer[name].to(device) for name in ("w13", "w13_s", "w2", "w2_s")]
        for name, tensor in zip(("w13", "w13_s", "w2", "w2_s"), plain, strict=True):
            digests[f"layer{index}/{name}"] = digest(tensor)
        copies = moe_copies(*plain, INTER)
        blocks.append(LargeStepMoE(SimpleNamespace(mono942=copies), TP, device))
        steps.append(
            {
                key: {name: value.to(device) for name, value in case.items()}
                for key, case in layer["inputs"].items()
            }
        )
        for key, case in steps[index].items():
            for name, value in case.items():
                digests[f"layer{index}/{key}/{name}"] = digest(value)

    def build(key: str, rows: int) -> dict:
        picks = rows * TOPK
        layers = []
        for block, step in zip(blocks, steps, strict=True):
            own = _Scratch(TP, device)
            layers.append(
                SimpleNamespace(
                    block=block,
                    x=step[key]["x"],
                    ids=step[key]["ids"],
                    ids32=step[key]["ids"].to(torch.int32).contiguous(),
                    weights=step[key]["weights"],
                    flat=step[key]["weights"].float().reshape(-1).contiguous(),
                    own=own,
                    routed=torch.zeros_like(step[key]["x"]),
                )
            )

        def sort(at):
            own, stream = at.own, torch.cuda.current_stream()
            ids, table, count = (t.data_ptr() for t in (at.ids32, own.table, own.count))
            _run_compiled(at.block.sort, ids, picks, table, count, stream)

        def ug(at):
            own, block = at.own, at.block
            tensors = (block.w13, block.w13_s, own.xb, own.xs, own.table, own.count, own.h)
            _run_compiled(block.ug, *(t.data_ptr() for t in tensors), torch.cuda.current_stream())

        def down(at):
            own, block = at.own, at.block
            tensors = (block.w2, block.w2_s, own.hq, own.hqs, at.flat, own.table, own.count, own.y)
            _run_compiled(block.down, *(t.data_ptr() for t in tensors), torch.cuda.current_stream())

        # Fill each stage's inputs with this arm's own earlier stages. They are compared too.
        for at in layers:
            own, block, stream = at.own, at.block, torch.cuda.current_stream()
            sort(at)
            pointers = (t.data_ptr() for t in (at.x, own.xb, own.xs))
            _run_compiled(block.qx, *pointers, rows, stream)
            ug(at)
            pointers = (t.data_ptr() for t in (own.h, own.hq, own.hqs))
            _run_compiled(block.qh, *pointers, picks * (INTER // 32), stream)
            down(at)

        def outputs(**slices):
            def read():
                found = {}
                for number, at in zip(LAYERS, layers, strict=True):
                    for name, take in slices.items():
                        found[f"layer{number}/{name}"] = take(at)
                return found

            return read

        def whole():
            for at in layers:
                at.block(at.x, at.ids, at.weights)

        def whole_kept():
            for at in layers:
                at.routed.copy_(at.block(at.x, at.ids, at.weights))

        def each(stage, repeats=1):
            def run():
                for _ in range(repeats):
                    for at in layers:
                        stage(at)

            return run

        count = len(layers)
        return {
            f"moe/sort/{key}": Case(
                count * SORT_REPEATS,
                each(sort, SORT_REPEATS),
                outputs(
                    table=lambda at: at.own.table[: int(at.own.count)],
                    count=lambda at: at.own.count,
                ),
            ),
            f"moe/ug/{key}": Case(
                count,
                each(ug),
                outputs(
                    x_bytes=lambda at: at.own.xb[:rows],
                    x_scales=lambda at: at.own.xs[:rows],
                    h=lambda at: at.own.h[:picks],
                ),
            ),
            f"moe/down/{key}": Case(
                count,
                each(down),
                outputs(
                    h_bytes=lambda at: at.own.hq[:picks],
                    h_scales=lambda at: at.own.hqs[:picks],
                    y=lambda at: at.own.y[:picks],
                ),
            ),
            f"moe/block/{key}": Case(
                count, whole, outputs(routed=lambda at: at.routed), check=whole_kept
            ),
        }

    cases = {}
    for rows in ROWS:
        for kind in ROUTINGS:
            cases |= build(f"{kind}/{rows}", rows)

    def sweep() -> dict:
        found = {}
        for number, block, step in zip(LAYERS[:2], blocks[:2], steps[:2], strict=True):
            case = step[f"gate/{SWEEP_ROWS}"]
            for rows in range(43, SWEEP_ROWS + 1):
                routed = block(case["x"][:rows], case["ids"][:rows], case["weights"][:rows])
                found[f"layer{number}/rows{rows}"] = routed.cpu().clone()
        return found

    return cases, sweep


def token_cache(slots: int, fnuz: bool, g: torch.Generator, poison: bool) -> torch.Tensor:
    """Return KV blocks of 448 e4m3 bytes, 64 bf16 values and 8 scale bytes per token."""
    blocks = -(-slots // BLOCK)
    shape = (blocks, BLOCK, NOPE)
    nope = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g, device=DEVICE)
    if not poison:
        # Clear the NaN encodings.
        invalid = nope == 0x80 if fnuz else (nope & 0x7F) == 0x7F
        nope[invalid] = 0
    rope = torch.randn(blocks, BLOCK, ROPE, generator=g, device=DEVICE).bfloat16()
    if poison:
        rope[::7, ::5, 0] = float("nan")
    # Codes far above these overflow to infinity and leave no finite output to compare.
    low, high = (100, 141) if poison else (116, 122)
    shape = (blocks, BLOCK, 8)
    scales = torch.randint(low, high, shape, dtype=torch.uint8, generator=g, device=DEVICE)
    tokens = torch.cat([nope, rope.view(torch.uint8)], -1)
    return torch.cat([tokens.view(blocks, -1), scales.view(blocks, -1)], 1).view(blocks, BLOCK, 584)


def ragged(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([row.numel() for row in rows], dtype=torch.int32)
    pointers = torch.cat([torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).int()])
    return torch.cat(rows).int().to(DEVICE), pointers.to(DEVICE), lengths.to(DEVICE)


def attention_cases(inputs: Path, digests: dict) -> dict:
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_sparse_attn_decode

    g = torch.Generator(DEVICE).manual_seed(3000)
    picks = torch.Generator().manual_seed(4000)
    requests = -(-max(ROWS) // STEP)
    sink = [
        torch.load(inputs / f"layer{i}.pt", mmap=True)["sink"].to(DEVICE)
        for i in range(len(LAYERS))
    ]
    angle = torch.randn(4096, ROPE // 2, generator=g, device=DEVICE)
    rotary = torch.cat((angle.cos(), angle.sin()), -1).contiguous()

    def pools(poison: bool) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            token_cache(requests * BLOCK, True, g, poison),
            token_cache(requests * REQUEST_SLOTS, False, g, poison),
        )

    def step(rows: int, index: int, main, extra, edge: bool) -> SimpleNamespace:
        window, sparse = [], []
        for row in range(rows):
            request, offset = divmod(row, STEP)
            # A sliding window of consecutive tokens, one later for each draft row.
            window.append(request * BLOCK + 50 + offset + torch.arange(WINDOW))
            sparse.append(
                request * REQUEST_SLOTS
                + torch.randperm(REQUEST_SLOTS, generator=picks)[:SPARSE_TOPK]
            )
            if edge:
                window[-1] = window[-1][: int(torch.randint(0, WINDOW + 1, (), generator=picks))]
                sparse[-1] = sparse[-1][: int(torch.randint(0, SPARSE_TOPK, (), generator=picks))]
                sparse[-1][::17] = -1
        case = SimpleNamespace(main=main, extra=extra, sink=sink[index % len(sink)])
        case.main_ids, case.main_ptr, case.main_len = ragged(window)
        case.extra_ids, case.extra_ptr, case.extra_len = ragged(sparse)
        case.q = torch.randn(rows, HEADS, HEAD_DIM, generator=g, device=DEVICE).bfloat16()
        case.positions = torch.randint(0, 4096, (rows,), generator=g, device=DEVICE)
        case.out = torch.zeros_like(case.q)
        return case

    def attend(case: SimpleNamespace) -> None:
        rocm_sparse_attn_decode(
            q=case.q,
            kv_cache=case.extra,
            swa_k_cache=case.main,
            swa_only=False,
            topk_indices=None,
            topk_lens=case.extra_len,
            # Only the row count is read when the ragged indices are given.
            swa_indices=case.main_ptr[:-1, None],
            swa_lens=case.main_len,
            swa_ragged_indices=case.main_ids,
            swa_ragged_indptr=case.main_ptr,
            topk_ragged_indices=case.extra_ids,
            topk_ragged_indptr=case.extra_ptr,
            attn_sink=case.sink,
            scale=HEAD_DIM**-0.5,
            head_dim=HEAD_DIM,
            nope_head_dim=NOPE,
            rope_head_dim=ROPE,
            output=case.out,
            inv_rope_positions=case.positions,
            inv_rope_cos_sin_cache=rotary,
        )

    def build(name: str, steps: list[SimpleNamespace]) -> Case:
        for index, case in enumerate(steps):
            for field, value in vars(case).items():
                if field not in ("out", "main", "extra"):
                    digests[f"{name}/{index}/{field}"] = digest(value)
        return Case(
            len(steps),
            lambda: [attend(case) for case in steps] and None,
            lambda: {f"pool{index}/out": case.out for index, case in enumerate(steps)},
        )

    timed = [pools(poison=False) for _ in range(POOLS)]
    poisoned = pools(poison=True)
    for index, (main, extra) in enumerate([*timed, poisoned]):
        digests[f"attention/pool{index}"] = digest(main) + digest(extra)
    digests["attention/rotary"] = digest(rotary)
    cases = {}
    for rows in ROWS:
        steps = [step(rows, i, *timed[i], edge=False) for i in range(POOLS)]
        cases[f"attention/decode/{rows}"] = build(f"attention/{rows}", steps)
    for rows in ROWS:
        name = f"check-only/attention-edge/{rows}"
        steps = [step(rows, 0, *timed[0], edge=True), step(rows, 1, *poisoned, edge=True)]
        cases[name] = build(name, steps)
    return cases


def loaded_files(arm_root: Path) -> dict:
    """Hash the kernel files this process imported. Any vllm module from elsewhere raises."""
    package = arm_root / "vllm"
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if path and (name == "vllm" or name.startswith("vllm.")):
            if not Path(path).resolve().is_relative_to(package.resolve()):
                raise RuntimeError(f"{name} was imported from {path}, outside {package}")
    modules = {file: file.removesuffix(".py").replace("/", ".") for file in BLOBS}
    return {
        file: file_hashes(Path(sys.modules[module].__file__)) for file, module in modules.items()
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--commands", type=int, required=True)
    parser.add_argument("--replies", type=int, required=True)
    args = parser.parse_args()
    replies = os.fdopen(args.replies, "w", buffering=1)
    digests: dict[str, str] = {}
    cases, sweep = moe_cases(args.inputs, digests)
    cases |= attention_cases(args.inputs, digests)
    everything = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    properties = torch.cuda.get_device_properties(0)
    ready = {
        "files": loaded_files(args.arm_root),
        "cases": list(cases),
        "inputs": digests,
        "inputs_sha256": everything,
        "gpu": properties.name,
        "gpu_arch": getattr(properties, "gcnArchName", None),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "caches": {k: os.environ[k] for k in ("FLYDSL_RUNTIME_CACHE_DIR", "TRITON_CACHE_DIR")},
        "memory_gb": round(torch.cuda.memory_reserved() / 1e9, 1),
    }
    replies.write(json.dumps(ready) + "\n")
    with os.fdopen(args.commands) as commands:
        for line in commands:
            command = json.loads(line)
            if command["do"] == "time":
                reply = cases[command["case"]].time(command["replays"])
            else:
                found = sweep() if command["do"] == "sweep" else cases[command["case"]].result()
                torch.save(found, command["path"])
                reply = len(found)
            replies.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
