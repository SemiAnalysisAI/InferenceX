# GLM-5.3-Flash MXFP4 on MI355X with TokenSpeed

The `agg-variants.yaml` bundle backs the
`glm5.3flash-fp4-mi355x-tokenspeed-agentic-mtp` matrix: one aggregated
TokenSpeed worker serving AMD's Quark checkpoint
`amd/GLM-5.3-Flash-Quark-MXFP4` on four MI355X GPUs, with attention
and MoE tensor-parallel and EP1. Each concurrency selects its own override:

| TP | Concurrency | `max-num-seqs` | MTP drafts per step | Mixed batches | Monokernel and FP8 draft head |
| ---: | ---: | ---: | ---: | --- | --- |
| 4 | 1 | 2 | 5 | no | yes |
| 4 | 2 | 4 | 5 | no | yes |
| 4 | 8 | 16 | 5 | yes | yes |
| 4 | 16 | 32 | 4 | yes | yes |
| 4 | 24 | 48 | 3 | yes | no |
| 4 | 32 | 64 | 3 | yes | no |
| 4 | 40 | 80 | 3 | yes | no |
| 4 | 48 | 96 | 3 | yes | no |
| 4 | 56 | 112 | 3 | yes | no |
| 4 | 64 | 128 | 3 | yes | no |
| 4 | 72 | 144 | 3 | yes | no |

The checkpoint is served as it ships (`quantization: mxfp4` selects its Quark
scheme). The routed and shared experts of the 42 decoder MoE layers hold
MXFP4 weights with E8M0 scales per 32 elements and quantize their activations
to MXFP4 on the fly. The modules its `layer_quant_config` names (the dense
MLPs, the MLA `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa` and `o_proj`, and
the NextN layer's experts and projections) are FP8 E4M3 with 128x128 block
scales, and the modules its `exclude` list names (the Kimi Delta Attention
projections, the router gates, `kv_b_proj`, the indexer projections,
`eh_proj`, `lm_head` and the vision tower) stay BF16.

The running cap is twice the concurrency, because AgentX sub-agent branches
put more requests in flight than the session count, and decode graphs are
captured up to it. All points use the full 1,048,576-token context,
8192-token prefill chunks, an FP8 KV cache, 0.92 of GPU memory, and text-only
serving (`language-model-only`). Prefix caching runs with in-forward state
checkpoints: the prefill forward that crosses a prompt's last prefix-page
boundary also writes the Kimi Delta Attention (KDA) recurrent state there, so
a later turn that resends or extends the prompt resumes from it without an
extra prefill round. All-reduces are exact (`allreduce-quantization: none`,
TokenSpeed's default): GLM-5.3-Flash is not grandfathered under the integer
all-reduce policy in [`MODELS.md`](../../../../../../../docs/MODELS.md#all-reduce-policy).

Deeper drafting pays off while decode batches are small; as concurrency grows,
each draft adds a verify row per request to every decode step, so the draft
count falls from five to three. From concurrency 8, `enable-mixed-batch` runs a prefill
chunk in the same forward as the running requests' decode step instead of in
a separate round that stalls them, trading some time to first token for
steadier decode. No point uses a Host L2
(`disable-kvstore`).

Up to concurrency 16, two switches speed up decode. With
`decode-monokernel`, a decode step of one or two requests runs each MoE
layer's FFN half, from the attention output's all-reduce through the router,
the MXFP4 experts and the MoE all-reduce, as one persistent kernel launch per
GPU; larger steps keep the regular kernels. With
`speculative-draft-lm-head-quantization: fp8_weight_only`, the draft steps
project through an FP8 copy of the LM head (E4M3 rows with one FP32 scale per
vocabulary row, made at startup), while the target's verify keeps the BF16
head. From concurrency 24 the decode steps are too large for the monokernel,
and the FP8 draft head was not measured there, so those points run without
either.

The draft is the checkpoint's own NextN layer (`draft-model-path-use-base`),
loaded as it ships: FP8 E4M3 128x128 block-scale linears and experts, with
`eh_proj`, the router gate, `kv_b_proj` and the indexer projections in BF16.
Its KV cache uses the target's FP8 KV cache dtype. The verify window is the
draft count plus one, with one draft per position (`speculative-eagle-topk: 1`).

The recipe installs the TokenSpeed `0.1.1.post20261222`, ROCm 7.2 kernel
`0.1.5.post20261222`, kernel-amd `0.1.4.post20261222` and engine
`0.1.1.post20261222` wheels by release URL and SHA256, all built from
`lightseekorg/tokenspeed@06ff128ec677790826df403b7e161e75b75fde0e`, with `tokenspeed-scheduler`
`0.1.58` and `tokenspeed-smg` `1.17.1.post20261217`, the gateway that revision
pins. The runner image, pinned by digest in the master config, provides ROCm
torch; `tokenspeed-nightly-rocm.sh` installs the pinned packages without
replacing it. The worker pins the checkpoint revision
`b5688f25491202978c19c4d036eef579f61bbe07`.

Workers launch headless behind SMG's ZMQ transport. srtctl runs SMG directly,
so the recipe passes its settings: the plain reasoning and tool-call parsers
(SMG 1.17 takes Symphony parser names; plain passes the engine's text through
unparsed, as the engine runs the passthrough reasoning parser), passthrough
routing, L0 and L1 tokenizer caches, warn logging, and no retries, circuit
breaker or load monitoring.

For synthetic throughput, the golden-AL connector derives acceptance from the
committed GLM-5.3-Flash MTP curve at each override's draft count (3.00 at
three drafts, 3.35 at four, 3.60 at five) and selects the greedy sampler.
Eval-only runs remove synthetic acceptance and verify for real with the
recipe's `triton` sampler, since ROCm has no FlashInfer sampler. Acceptance
lengths are not stored in the recipe.
