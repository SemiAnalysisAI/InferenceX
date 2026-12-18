# MiniMax-M3.1-Flash TokenSpeed on AMD MI355X

[`agg-variants.yaml`](agg-variants.yaml) runs the public TokenSpeed packages through
InferenceX's existing srt-slurm launcher and AgentX client. The master key is
`minimaxm31flash-fp4-mi355x-tokenspeed-agentic-dspark`.

| Setting | Value |
| --- | --- |
| GPUs per worker | 4, TP4, EP1 |
| Concurrent sessions | 1, 2, 4, 8, 16 |
| Maximum running sequences | Twice the session concurrency |
| Model | `MiniMaxAI/MiniMax-M3.1-Flash`, pinned revision |
| Context limit | 1,048,576 tokens |
| Prefill chunk / token budget | 32,768 tokens |
| GPU memory utilization | 0.85 |
| Target KV / index cache | FP8 / public TokenSpeed's BF16 index cache |
| Prefix caching | Enabled on GPU; Host L2 disabled |
| Speculation | Shipped DSpark draft, 7 draft tokens + 1 verification token |
| Runtime | December 18 public ROCm wheels, SHA-256 pinned |
| Frontend | SMG `1.17.1.post20261217`, matching the runtime dependency |

The concurrency, TP, prefill budget, context limit and memory fraction match the
MiniMax MI355X vLLM GPU-cache curve. Engine-specific settings follow public
TokenSpeed. The `fp4` label identifies the checkpoint's routed-expert weights;
it does not imply that all runtime arithmetic is FP4. The checkpoint also
contains MXFP8 weights. TokenSpeed selects its shipped AMD kernels and keeps
the draft's default precision. This differs from the vLLM curve's Quark export
and NVFP4 target/index caches, so performance comparisons must retain those
configuration differences.

The client is the standard `benchmarks/srt_agentic.sh` entrypoint, which calls
`python3 -m infx.bench agentic`. The shared workload supplies the AgentX traces,
warmup and measurement policy. Throughput runs use the binder-selected MiniMax
DSpark golden acceptance curve; accuracy evaluation uses real verification.
The recipe does not set a synthetic acceptance value or a custom client.

To inspect all five fully bound recipes without launching a benchmark, run
from `inferencex-e2e` after initializing `utils/srt-slurm`:

```bash
uv run --extra recipes infx generate \
  --config-key minimaxm31flash-fp4-mi355x-tokenspeed-agentic-dspark \
  --output-dir /tmp/minimax-ts-recipes
```

The output directory must be new or empty. Benchmark execution follows the
normal [InferenceX sweep process](../../../../../../../../CONTRIBUTING.md#pr-review-flow).
