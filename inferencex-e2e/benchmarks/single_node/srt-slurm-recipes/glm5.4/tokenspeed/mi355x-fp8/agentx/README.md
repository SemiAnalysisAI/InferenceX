# GLM-5.4 MXFP8 on MI355X with TokenSpeed

`agg-variants.yaml` backs the `glm5.4-fp8-mi355x-tokenspeed-agentic-mtp` matrix:
one aggregated TokenSpeed worker serving `zai-org/GLM-5.4` as released on eight
MI355X GPUs, with attention and MoE tensor-parallel and EP1. The settings start
from the AMD options of the TokenSpeed
[GLM-5.4 recipe](https://github.com/lightseekorg/tokenspeed/blob/main/docs/recipes/glm-5-4.md).

| Override | Concurrency | `max-num-seqs` | KV cache | Decode |
| --- | --- | ---: | --- | --- |
| `override_tp8` | 1 | 32 | full copy on every GPU | fused launches up to four requests |
| `override_tp8_c4` | 4 | 32 | full copy on every GPU | the same, with at least one decode round between two prefill chunks |
| `override_tp8_dcp8` | 16, 24, 32 | 32 | sharded over the eight GPUs | regular kernels |
| `override_tp8_dcp8_c48` | 48 | 48 | sharded, with a 128 GB Host L2 per GPU | regular kernels |

Requests over `max-num-seqs` wait in the queue. KV cache, loop window, draft
KV and attention query are BF16. The indexer K cache is FP8 with one FP32
scale per 128 values. All-reduces are not quantized. The draft is the
checkpoint's own MTP layer, loaded as it ships, with three drafts per step.
`--speculative-greedy-drafts` drafts the head's most likely token at each step.
The target still samples with each request's own parameters, so the output
distribution does not change.

The recipe installs the `20261229` nightly wheels by release URL and SHA256, all
built from `lightseekorg/tokenspeed@34850fb0eaafccbea7b048f4a1d6aaf47493cd52`,
and `tokenspeed-smg` `1.18.0.post20261224`, the gateway that revision pins. The
runner image, pinned by digest in the master config, provides ROCm torch.

For synthetic throughput the golden-AL connector takes the acceptance length
from the committed GLM-5.4 MTP curve and selects the greedy sampler. Eval-only
runs verify for real with the recipe's `triton` sampler. The connector derives
`draft_sample_method` from the sampler alone, so eval records say
`probabilistic` although the drafts are greedy.
