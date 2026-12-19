# Qwen3.8-Flash-Next MXFP4 on MI355X with TokenSpeed

The `agg-variants.yaml` bundle backs the
`qwen3.8next-fp4-mi355x-tokenspeed-agentic-mtp` matrix: one MI355X GPU per
point serving `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` (MXFP4 MoE,
FP8 attention projections, FP8 PLE table) with TP1/EP1 and the native AgentX
client. Each concurrency selects its own override:

| Concurrency | Maximum running requests | Decode monokernel | PLE table | Host KV store |
| ---: | ---: | --- | --- | ---: |
| 1, 2, 4, 8 | 1 | on | GPU | 200 GB |
| 4, 8 | 2 | on | GPU | 200 GB |
| 20 | 6 | off | GPU | 200 GB |
| 36 | 12 | off | pinned host | 200 GB |
| 56 | 35 | off | pinned host | 200 GB |
| 80 | 72 | off | pinned host | 200 GB |
| 108 | 104 | off | pinned host | 300 GB |
| 1 (two MTP steps) | 2 | on | GPU | 200 GB |
| 2 (two MTP steps) | 4 | on | GPU | 200 GB |
| 8 | 16 | on | GPU | 200 GB |
| 16 | 32 | on | GPU | 200 GB |
| 36 | 72 | on | GPU | 200 GB |
| 48 | 96 | on | GPU | 200 GB |
| 63 | 104 | on | GPU | 200 GB |
| 14 | 4 | on | GPU | 200 GB |
| 26 | 8 | on | GPU | 200 GB |
| 42 | 15 | on | GPU | 200 GB |

Requests beyond the running limit wait for their first token, and decode
graphs capture up to the running limit. All points use a 262144-token
context, 16384-token prefill chunks, an FP8 E4M3 KV cache and BF16 SSM state.
Except for the two points noted in the table, they run three MTP steps and
four verify tokens. Each MTP draft step runs its own QSA
indexer and top-k selection; `index_share_for_mtp_iteration` is not set.

From concurrency 1 to 8 the running cap is 1 and `decode-monokernel` runs
each decoder layer's decode step as one persistent kernel launch, so every
decode step serves one request at the single-request rate and the other
sessions wait for their first token. Concurrency 4 and 8 also run with a
running cap of 2, two requests per monokernel launch: queued sessions reach
their first token sooner, at a lower per-user decode rate. The points with
`decode-monokernel` off from concurrency 36 up keep the 51.2 GB PLE table in
pinned host memory (`ple_offload_embedding`) so that HBM holds more KV cache.

Concurrency 1, 2, 8, 16, 36, 48 and 63 also run with a running cap of twice the
concurrency (104 at 63): overlapping requests decode together instead of
waiting for a running slot, and time to first token stays near the prefill
time. At concurrency 1 and 2 these points run two MTP steps and three verify
tokens, so two overlapping requests take six verify rows a decode step
instead of eight. Concurrency 14, 26 and 42 run with caps of 4, 8 and 15.
These ten points keep `decode-monokernel` on: it serves the decode steps of
up to eight verify rows, the regular kernels serve larger steps, and it
requires the PLE table on the GPU.

The prefill forward that spans the last prefix-page boundary before a long
prompt's tail also writes the recurrent state there
(`enable-state-checkpoint-in-forward`), and State checkpoints are evicted
by their own last use.

Host L2 uses kernel I/O and write-back, alongside a 4 GB retraction snapshot
pool. Its size, the snapshot pool and, where it is pinned on the host, the
PLE table fit within the GPU's share of host memory; the master config
records the concurrency 108 budget.

The recipe installs the TokenSpeed `0.1.1.post20261130`, ROCm 7.2 kernel
`0.1.5.post20261130`, kernel-amd `0.1.4.post20261130` and engine
`0.1.1.post20261130` wheels by release URL and SHA256, all built from
`60509dc6a9b4945090c5b6097d72e03140a5866c`, with `tokenspeed-scheduler`
`0.1.58` and `tokenspeed-smg` `1.16.0.post20261121`.
The engine wheel links the scheduler it serves to the runtime. The runner
image, pinned by digest in the master config, provides ROCm torch;
`tokenspeed-nightly-rocm.sh` installs the pinned packages without replacing
it. The worker pins the checkpoint revision
`bd6e49d9abfe0ce1da53a45593daaee83580035b`.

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

The MI355X sweep must qualify every point before merging, with the
real-verification eval at the concurrency the eval selection picks.
