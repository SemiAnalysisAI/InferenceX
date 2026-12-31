# GLM-5.3 MXFP4 on MI355X with TokenSpeed

The `agg-variants.yaml` bundle backs the
`glm5.3-fp4-mi355x-tokenspeed-agentic-mtp` matrix: one aggregated TokenSpeed
worker serving `amd/GLM-5.3-Quark-MXFP4-AttnFP8` (MXFP4 experts and dense
layers, FP8 128x128 block-scale attention projections) on four or eight
MI355X GPUs, with attention and MoE tensor-parallel and EP1. Each concurrency
selects its own override:

| GPUs | KV parallel | Concurrency | `max-num-seqs` | MTP drafts per step | Decode monokernel | Prefill graphs up to | Prefill all-reduce |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 4 | 1 | 4 | 8 | 3 | on | 2048 tokens | INT8 |
| 4 | 1 | 8 | 16 | 3 | on | 2048 tokens | INT8 |
| 4 | 1 | 10 | 20 | 3 | on | 2048 tokens | INT8 |
| 4 | 4 | 16 | 32 | 3 | off | 2048 tokens | INT8 |
| 4 | 4 | 24 | 48 | 3 | off | 2048 tokens | INT8 |
| 4 | 4 | 32 | 64 | 3 | off | 2048 tokens | INT8 |
| 4 | 4 | 40 | 80 | 3 | off | 2048 tokens | INT8 |
| 4 | 4 | 48 | 96 | 3 | off | 2048 tokens | INT8 |
| 8 | 1 | 1 | 2 | 5 | on | 8192 tokens | exact |
| 8 | 1 | 2 | 4 | 3 | on | 8192 tokens | exact |
| 8 | 1 | 4 | 8 | 3 | on | 8192 tokens | exact |

The running cap is twice the concurrency, because AgentX sub-agent branches
put more requests in flight than the session count, and decode graphs are
captured up to it. All points use the full 1,048,576-token context, 8192-token
prefill chunks, an FP8 KV cache with prefix caching, 0.95 of GPU memory, and
no Host L2 (`disable-kvstore`).

From concurrency 16 the four GPUs shard the KV cache (`kv-parallel-size: 4`,
`decode-context-parallel-size: 4`): each GPU stores one quarter of every
request's KV pages and decode attends its own shard. Under plain TP4 every rank
keeps a full copy of the latent KV, so sharding holds four times the tokens in
the same memory, which the long AgentX sessions need at these concurrencies.

Up to concurrency 10, `decode-monokernel` runs small decode steps as fused
launches: one persistent launch per GPU covers what the regular path runs as
several kernels and all-reduces, for each layer's attention and MoE FFN and for
the draft's FFN. They serve steps of one or two requests, which are most steps
at these concurrencies; larger steps use the regular kernels. The launches read
the whole KV history on every GPU, so the KV-sharded points leave them off.

The draft is the checkpoint's own NextN layer (`draft-model-path-use-base`),
loaded as it ships: FP8 block-scale attention projections and MXFP4 experts,
with its `eh_proj`, router gate and indexer `weights_proj` in BF16. Its KV
cache is one more layer of the target's FP8 KV pool. The verify window is the
draft count plus one, with one draft per position (`speculative-eagle-topk: 1`).

On four GPUs, prefill chunks of up to 2048 tokens replay captured graphs
(`prefill-graph-max-tokens`) instead of launching kernel by kernel, and
prefill all-reduces carry INT8 payloads (`allreduce-quantization: int8`,
`comm-fusion-max-num-tokens: 256`). Fused all-reduce + RMSNorm launches of more
than 256 rows, which are prefill chunks, send INT8 codes with an FP32 scale per
32 elements; forwards of up to 256 rows, every decode step among them, keep the
exact fused all-reduce. Every rank ends up with identical values. GLM-5.3 was
in the model support matrix at the integer all-reduce policy baseline, so it is
grandfathered under [`MODELS.md`](../../../../../../../docs/MODELS.md#all-reduce-policy).
On GSM8K (chat 5-shot, all 1319 problems, real MTP verification, TP4 with three
drafts and prefill graphs up to 2048 tokens), INT8 scored 97.42% on TokenSpeed
`8c66402f0` and exact all-reduce 97.80% on wheels built from `6d5025baa`, both
earlier commits of the pinned `main` line, within run-to-run noise.

On eight GPUs TokenSpeed's defaults hold: prefill graphs up to the 8192-token
chunk and exact all-reduces (`comm-fusion-max-num-tokens` 2048,
`allreduce-quantization` none). Forwards of up to 2048 rows, every decode step
among them, take the fused all-reduce + RMSNorm, and longer prefill chunks
reduce through RCCL.

The recipe installs the TokenSpeed `0.1.1.post20261231`, ROCm 7.2 kernel
`0.1.5.post20261231`, kernel-amd `0.1.4.post20261231` and engine
`0.1.1.post20261231` wheels by release URL and SHA256, all built from
`lightseekorg/tokenspeed@8ff27d78cd66d76095108ed1cb8a2326f32082a5`, with
`tokenspeed-scheduler` `0.1.58` and `tokenspeed-smg` `1.18.0.post20261224`,
the gateway that revision pins. The runner image, pinned by digest in the
master config, provides ROCm torch; `tokenspeed-nightly-rocm.sh` installs the
pinned packages without replacing it. The worker pins the checkpoint revision
`ff022d187ae21f34bee12b44a14f9155fcd1bba6`.

Workers launch headless behind SMG's ZMQ transport. srtctl runs SMG directly
with the `plain` reasoning and tool-call parsers (SMG's Symphony names; `plain`
passes the engine's text through unparsed, as the engine runs the passthrough
reasoning parser), passthrough routing, L0 and L1 tokenizer caches, warn
logging, and no retries, circuit breaker or load monitoring. The engine streams every token
(TokenSpeed's default stream interval of 1).

For synthetic throughput, the golden-AL connector derives acceptance from the
committed GLM-5.3 MTP curve at each override's draft count (2.94 at three
drafts, 3.48 at five) and selects the greedy sampler. Eval-only runs remove
synthetic acceptance and verify for real with the recipe's `triton` sampler,
since ROCm has no FlashInfer sampler. Acceptance lengths are not stored in the
recipe.
