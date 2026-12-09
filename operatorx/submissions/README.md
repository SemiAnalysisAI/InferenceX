# OperatorX submissions

What OperatorX times. One folder per hardware, one folder per implementation inside it:

```
submissions/
  nvidia/
    vllm/
      __init__.py     build(op, data)
      config.yaml     image, runners, testlists
  amd/
    vllm/
    torch/
```

An implementation is self-contained: nothing is shared between folders, so two hardware folders may hold copies of the same implementation that then change independently. It imports nothing from the harness but `operatorx.core`.

## `__init__.py`

- `build(op, data) -> operatorx.core.RunnableOp`, or raises `UnsupportedOpError` for a case it does not implement. `op.type` and `op.args` say what to run; `data()` returns the op's reference tensors, to load into the implementation's own kernels (quantized as the args say). `RunnableOp.call()` runs the op once and returns its output. The full contract is in the [harness README](../README.md).
- `versions() -> {package: version}` (optional), kept in the run header.

The harness times `call()`, compares its output with the op's PyTorch reference and writes the row. A case built without calling `data()` gets an unchecked row.

## `config.yaml`

```yaml
image: vllm/vllm-openai:nightly-...@sha256:...
runners:
  - h100-dsxe
  - b200-nscale
testlists:
  gemm_qwen3_5:
  attn_deepseek_v4:
    image: vllm/vllm-openai:other-...@sha256:...
```

- `image`: the container every case runs in, pinned by digest.
- `runners`: the runner labels (`cluster:<label>` in `operatorx/platforms.json`) it runs on.
- `testlists`: the testlists it covers. An entry is empty unless that testlist needs an `image` or `runners` of its own.

A sweep runs only what the config lists: selecting an implementation for a runner or testlist it does not list fails at planning, before any node is allocated.

## Adding or changing an implementation

1. Add or edit `submissions/<hardware>/<name>/` with `build` and `config.yaml`. List the dev testlists too (`gemm_formats`, `moe_formats`, `attn_formats`, `smoke_parallel`) for the op types it implements.
2. Dispatch **OperatorX Sweep** ([CI.md](../CI.md)) with `backends=<name>`, the dev testlists, a runner from the config and `ingest=false`.
3. The run must have no `error` row, and every checked row must pass its reference check. `unsupported` rows carry their reason.
4. Open the PR with the run link. After merge, the official testlists run with `ingest=true`.
