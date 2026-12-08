# Qwen3.8-Flash-Next FP8 on MI355X with TokenSpeed

The `agg-variants.yaml` bundle backs the
`qwen3.8next-fp8-mi355x-tokenspeed-agentic-mtp` matrix: one MI355X GPU per
point serving `Qwen/Qwen3.8-Flash-Next-FP8` (block-scaled FP8, 128 x 128, for
the experts and attention projections; FP8 PLE table) with TP1/EP1 and the
native AgentX client. It mirrors the MXFP4 bundle in `../../mi355x-fp4/agentx`
so that the two precisions share one serving configuration. Each concurrency
selects its own override:

| Concurrency | Maximum running requests | PLE table | Host KV store |
| ---: | ---: | --- | ---: |
| 1 | 1 | GPU | 200 GB |
| 2 | 2 | GPU | 200 GB |
| 4 | 4 | GPU | 200 GB |
| 8 | 2 | GPU | 200 GB |
| 20 | 6 | GPU | 200 GB |
| 36 | 12 | pinned host | 200 GB |
| 56 | 35 | pinned host | 200 GB |
| 80 | 72 | pinned host | 200 GB |
| 108 | 104 | pinned host | 300 GB |

Requests beyond the running limit wait for their first token, and decode
graphs capture up to the running limit. All points use a 262144-token
context, 16384-token prefill chunks, an FP8 E4M3 KV cache, BF16 SSM state,
three MTP steps and four verify tokens. Each MTP draft step runs its own QSA
indexer and top-k selection; `index_share_for_mtp_iteration` is not set.

Differences from the MXFP4 bundle:

- **No decode monokernel.** The monokernel runs MXFP4 or BF16 routed experts and
  per-channel FP8 projections. This checkpoint's experts and projections are
  block-scaled FP8, so every point runs the captured-graph decode path. The
  MXFP4 bundle's single-request points at concurrency 1 to 8 therefore become
  the running caps in the table above: the cap equals the concurrency up to 4,
  and concurrency 8 runs two requests, as in the B300 bundle. The MXFP4
  bundle's extra concurrency 4 and 8 points with a second running request are
  not repeated.
- **No `quantization` argument.** The checkpoint's metadata selects block-scaled
  FP8; the MXFP4 bundle sets `mxfp4` for its Quark checkpoint.
- **More HBM for weights.** The checkpoint is about 185 GB against 116 GB, so
  fewer KV pages fit at the same `gpu-memory-utilization`. The PLE table is the
  same 51.2 GB FP8 table in both checkpoints, so the host-memory budget in the
  master config, including the concurrency 108 point, is unchanged. The table
  moves to pinned host memory from concurrency 36, as in the MXFP4 bundle.
  The running caps at 56 and above are the MXFP4 bundle's; the sweep shows
  whether the smaller KV pool needs them lowered.

The prefill forward that spans the last prefix-page boundary before a long
prompt's tail also writes the recurrent state there
(`enable-state-checkpoint-in-forward`), and State checkpoints are evicted
by their own last use.

Host L2 uses kernel I/O and write-back, alongside a 4 GB retraction snapshot
pool. Its size, the snapshot pool and, from 36 up, the PLE table fit within
the GPU's share of host memory; the master config records the concurrency
108 budget.

The recipe installs the TokenSpeed `0.1.1.post20261130`, ROCm 7.2 kernel
`0.1.5.post20261130`, kernel-amd `0.1.4.post20261130` and engine
`0.1.1.post20261130` wheels by release URL and SHA256, all built from
`60509dc6a9b4945090c5b6097d72e03140a5866c`, with `tokenspeed-scheduler`
`0.1.58` and `tokenspeed-smg` `1.16.0.post20261121`.
The engine wheel links the scheduler it serves to the runtime. The runner
image, pinned by digest in the master config, provides ROCm torch;
`tokenspeed-nightly-rocm.sh` installs the pinned packages without replacing
it. The worker pins the checkpoint revision
`7fb48d708ca6cd8eeed8f4db0433be18af96984f`.

The pinned srt-slurm backend launches a headless TokenSpeed worker behind
SMG's ZMQ transport and scrapes the worker's HTTP metrics listener. The
gateway uses the `qwen3_thinking` reasoning parser, passthrough routing,
L0/L1 tokenizer caches and warn logging, with retries, the circuit breaker
and load monitoring disabled.

The golden-AL connector derives synthetic throughput acceptance from the
committed model curve and MTP step count and selects greedy sampling.
Eval-only runs remove synthetic acceptance and verify for real with the
recipe's `triton` sampler, since ROCm has no FlashInfer sampler. Acceptance
lengths are not stored in the recipe.

The full MI355X sweep and real-verification evals must qualify all nine
points before merging.
