# operatorx

Inference operator benchmarks: one op at a time, on NVIDIA and AMD.

This directory holds two things. [`operatorx/`](operatorx/) is the harness: the op schemas (`operatorx/ops/`) and the code that times an op on each hardware platform (`operatorx/platforms/`). [`submissions/`](submissions/) holds what it times: implementations of the ops, one folder per hardware and per implementation (`nvidia/vllm`, `amd/vllm`: the ops through vLLM's own layers), each with its own image. The shapes to run are in [`testlists/`](testlists/). Commands below run from the repository root with this directory on `PYTHONPATH`.

| Op type | Schema | What it is |
| --- | --- | --- |
| `gemm` | `operatorx/ops/gemm.py` | dense GEMM, quantized operands (`a` activation, `b` weight) |
| `moe` | `operatorx/ops/moe.py` | one MoE layer, router GEMM to combined output |
| `mla`, `mla_dsa`, `dsv4_attn`, `gqa`, `qsa`, `gdn`, `kda` | `operatorx/ops/attention.py` | whole attention modules, one op type each |

- Split over devices: each case's `parallel` arg (`{"tp", "dp", "ep", "dcp"}`), defined in `core/parallel.py`.
- Testlists: a list of entries `{"type", "args", "sources"}`. One arg of an entry may be a list of values where its schema takes a single one (`m`, `tokens`, `batch`): the entry is then one layer measured at each value, built once. `testlists/official/<op>_<model>.json` (ingested), `testlists/dev/` (harness checks) and `testlists/deprecated/` (models that get no new data); only runs of `official/` lists are ingested, and names are unique across all three. Every entry lists its `sources` (`<org>/<model>/<role>`); a shape from no model uses `operatorx/Synthetic-Shapes/m<M>_n<N>_k<K>` and lives in `gemm_synthetic` (except the `gemm_perf` squares). Dispatch `attn_*` testlists apart from gemm / moe ones.

## Running

Dispatch the **OperatorX Sweep** workflow ([CI.md](CI.md)). The same planner runs by hand on a login node:

```bash
PYTHONPATH=operatorx python3 -m operatorx.ci plan --platform-config operatorx/operatorx/platforms.json \
  --runner cluster:h200-dgxc --backends vllm --testlists gemm_kimi_k3 --world-sizes 1,2,4,8 \
  --chunk-size 500 --mode timing --run-id local --attempt 1 --source-sha "$(git rev-parse HEAD)" \
  --out manifest.json
```

Results: one JSON per run under `results/<platform>/<cluster>/`; in CI, the `operatorx-shard-*` artifacts, then ingested into the OperatorX database.

## How a case runs

`python -m operatorx` is a driver that holds no device. It starts one worker process per device of the case's split (`operatorx/worker.py`) and sends them each case. A worker:

1. offers the op's reference data, made on its device when asked for (`OpSpec.data`): plain float tensors, bf16 where the op's args name a quantized format,
2. asks the implementation to build the op on that data (`build(op, data) -> RunnableOp`),
3. times `RunnableOp.call` the platform's way (`operatorx/platforms/<platform>.py: measure`),
4. compares sampled rows of the output with the op's reference (`OpSpec.reference`: the op's math on those tensors, unquantized) within `OpSpec.tolerance`, which allows each quantized operand the error its element type adds; a mismatch is an `error` row that keeps its `metrics.check`. Rows the reference does not determine are left out of the sample (`OpSpec.decided`: a MoE token whose last expert in and first expert out score within the router's rounding of each other).

The driver replaces workers after a case that fails, crashes or hangs (a rank that has not answered two minutes after another rank's failure counts as hung), runs that case once more in fresh ones if they had run earlier cases, and stops running a testlist entry whose cases failed twice in fresh workers. With `--time-limit-s` it stops a case still running at the limit and records the cases after it as not run; a CI part passes its remaining time, so a hung case leaves its row and its workers' stacks before the scheduler ends the part.

`backends=reference` runs the reference itself as the implementation. A split does not change what is compared: tp, ep and dcp give the one-device output, and each data-parallel group gets its own inputs over shared weights (`data(args, device, group)`). An implementation that does not use the reference data gives rows without a check.

## Adding an implementation / platform / op

- Implementation: a package `submissions/<hardware>/<name>/`, selected with `backends=<name>` on a runner of that hardware (or the dotted path of a module kept elsewhere). It imports nothing from operatorx but `operatorx.core`, and what it does inside is its own. It provides:
  - `build(op, data) -> operatorx.core.RunnableOp`, or raises `UnsupportedOpError`. `RunnableOp.call()` runs the op once on this process's device and returns its output; `RunnableOp.info` holds facts kept with the row. An op whose call changes its own inputs (a recurrent state it advances) also gives `RunnableOp.reset()`, which puts them back as `build` loaded them; the worker runs it before the call whose output it checks.
  - `data()` returns the op's reference tensors on the platform's device (`None` in place of `data` for an op type with no reference; `UnsupportedOpError` when the reference has none for these args). An op built on them is checked; an implementation that never calls `data()`, or that sets `RunnableOp.unchecked` because it could not run on them, gets an unchecked row. Quantizing a tensor into the format the op's args name, in whatever layout the implementation runs, is the implementation's job.
  - `FreshProcessError` from `build` asks for worker processes that have built nothing yet; the case runs again in fresh ones.
  - On several devices each worker is one rank: `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` are set for it, and joining the ranks is the implementation's job. The CUDA platforms start the ranks' timed calls together over `torch.distributed`'s default process group, so an implementation that wants that initializes it (`env://`); without one each rank is timed on its own.
  - `versions() -> {package: version}` (optional) for the run header, and `config.yaml`: its image, the runners it runs on and the testlists it covers. An image is one reference or a `{runner: image}` map, for the implementation and for any testlist; a runner a testlist's map leaves out runs the implementation's image.
- Platform: `operatorx/platforms/<platform>.py` with `measure(op, runnable) -> metrics` (how the op is timed there), `collect()` (driver facts for the run header), `DEVICE`, `memory_used()` and `bind(local_rank)` (make a worker's own device its current one before it initializes any).
- Op: `operatorx/ops/<name>.py` calling `register(OpSpec(type=..., arg_schema=..., parallel_axes=...))`, with `data`, `reference` and `tolerance` in plain PyTorch: no quantized formats in the data or the reference.
- Shapes: `testlists/{official,dev,deprecated}/<name>.json`.

## Ascend reproduction harness

The [standalone Ascend GEMM harness](scripts/ascend/README.md) accepts these testlists for native unquantized and FP32-block-scale FP8 measurements with queued NPU timing, numerical checks, resumable journals and an installed-tiling L0A guard. It does not add an Ascend CI pool or change the NVIDIA/AMD runners.
