# Kimi K3.1 Pro MXFP4 on TokenSpeed (MI355X)

The `agentic.yaml` recipe backs the
`kimik3.1-fp4-mi355x-tokenspeed-agentic-dspark` matrix: one TokenSpeed worker
on eight MI355X GPUs with attention and MoE TP8 and EP1, so every GPU holds all
experts. The released `Inferact/Kimi-K3.1-Pro-DSpark` draft, a five-layer GQA
stack attended through TokenSpeed's MHA drafter backend, proposes five or seven
tokens per step and is served as it ships, in BF16. The KV cache is FP8
with the MXFP4 DSA indexer key cache, and the KDA recurrent state stays in
TokenSpeed's default FP32, as the K3.1 week-1 precision policy requires. The
context is 1,048,560 tokens and prefill runs in 8K chunks. From concurrency 8,
the Host L2 KV store holds 128 GB per GPU (`kvstore-size: 128`); concurrency 1
and 4 run without it (`disable-kvstore`), since their GPU KV pool already holds
the sessions' prefixes. `HSA_USERPTR_FOR_PAGED_MEM=0` makes `hipHostMalloc`
take the pinned Host L2 from the amdgpu GTT pool instead of registering pageable
memory page by page, which on a node whose page cache holds the checkpoint can
take longer than the distributed startup timeout. The GTT pool is about half the
node's memory, so the eight GPUs' Host L2 stays well below it.

Each concurrency has its own override:

| Concurrency | KVP / DCP | `max-num-seqs` | DSpark drafts | `prefill-decode-interval` | `prefill-decode-min-interval` | Decode owed from / prefill rounds in a row | Other |
| ----------- | --------- | -------------- | ------------- | ------------------------- | ----------------------------- | ------------------------------------------ | ----- |
| 1           | 1         | 1              | 7             | 0                         | 0                             | -                                          | no prefill graphs, no Host L2 |
| 4           | 1         | 2              | 7             | 0                         | 0                             | -                                          | no prefill graphs, no Host L2 |
| 8           | 8         | 8              | 7             | 128                       | 8                             | 4 / 4                                      | short prefill first, padded eager prefill |
| 16          | 8         | 8              | 5             | 80                        | 24                            | 5 / 3                                      | short prefill first, padded eager prefill |
| 24          | 8         | 14             | 5             | 64                        | 32                            | 8 / 3                                      | short prefill first, padded eager prefill |
| 32          | 8         | 16             | 5             | 64                        | 24                            | -                                          | short prefill first, mixed batches |
| 48          | 8         | 48             | 5             | 80                        | 4                             | -                                          | mixed batches |

Decode graphs are captured up to `max-num-seqs`, and a cap below the
concurrency queues the extra sessions. From concurrency 8, each GPU stores one
eighth of every request's KV pages (KV parallel 8) and decode attends each
shard where it lives (DCP8). Those points also capture breakable prefill graphs
for chunks up to 3072 tokens.

With an interval of N, the scheduler runs up to N decode rounds after each
prefill chunk; the minimum interval keeps at least that many decode rounds
after every chunk, also for a prompt that has waited the full interval. At
concurrency 8, 16 and 24, decode is owed those rounds only while at least the
listed number of requests are ready to decode
(`prefill-interval-min-decoding`); with fewer, waiting prompts are prefilled at
once, up to the listed number of prefill rounds in a row
(`max-consecutive-prefill-rounds`), which shortens time to first token while
decode has little to do. Short prefill first
(`prefill-scheduling-policy: short-prefill-first`) admits prompts with less
uncached work first, padded eager prefill (`enable-eager-prefill-padding`)
pads a prefill that runs without a graph to whole row tiles as a graph replay
does, and mixed batches let prefill and decode share an iteration. The caps
keep decode batches small and the intervals keep prefill from interrupting
decode; both lower TPOT at the cost of time to first token.

`agentic.yaml` installs the December 30 TokenSpeed, kernel, kernel-amd and
engine wheels by release URL and SHA256, `tokenspeed-scheduler` `0.1.58` from
PyPI, and `tokenspeed-smg` `1.18.0.post20261224`, the gateway that TokenSpeed
revision pins. On gfx950 the December 30 kernels run each MoE layer's
post-attention work as one launch in decode steps that hold one request, and
with an eight-token verify each KDA layer's decode front as one launch in steps
of one or two requests. The runner image, pinned by digest in the master config,
provides ROCm torch; `tokenspeed-nightly-rocm.sh` installs the pinned packages
without replacing it and checks that torch is still a ROCm build. The worker
pins the checkpoint with `revision` and the draft with
`speculative-draft-model-revision`.

Workers launch through `python3 -m tokenspeed.cli serve --headless` with SMG's
ZMQ transport. srtctl runs SMG directly, so the recipe passes the gateway
settings `ts serve` applies: plain reasoning and tool-call parsers, which pass
the engine's text through unparsed, round-robin routing, L0 and L1 tokenizer
caches, warn logging, and no retries, circuit breaker or load monitoring. The
engine also receives the passthrough reasoning parser, as under `ts serve`.

For synthetic throughput, the golden-AL connector derives acceptance from the
committed Kimi K3.1 Pro DSpark curve (probabilistic draft, block verification)
at each override's draft count and selects the greedy sampler, which verifies
by exact match. Because the synthetic length is itself the rejection method,
the connector also removes the block-verification setting. Eval runs keep the
recipe's real verification: the triton sampler, which samples the drafts, with
block verification. This TokenSpeed has no `enable-speculative-sampling`; the
sampling backend decides whether drafts are sampled.

## DFlash

The `agentic-dflash.yaml` recipe backs the
`kimik3.1-fp4-mi355x-tokenspeed-agentic-dflash` matrix with the same worker,
KV cache, context, Host L2 and per-concurrency caps and intervals as
`agentic.yaml`, except at concurrency 8, 16 and 24: there it runs 8, 8 and 12
requests with intervals of 64, 80 and 64 and minimums of 0, 8 and 24, short
prefill first only at 24, and no prefill-round limits or eager prefill
padding. The draft is `RadixArk/Kimi-K3.1-Dflash2-Preview-v2` at
revision `b5459bb8`, the revision of the committed DFlash2 v2 golden curve: a
five-layer MLA stack attended through TokenSpeed's MLA drafter backend and
served as it ships, in BF16. It proposes five tokens per step, seven at
concurrency 1 and 4 and four at concurrency 32. The memory fraction is 0.92,
and 0.95 at concurrency 1 and 4, which run without Host L2.

The recipe installs the December 5 TokenSpeed, kernel, kernel-amd and engine
wheels by release URL and SHA256, the first nightly that serves the v2 draft on
gfx950 (lightseekorg/tokenspeed PR 4203), `tokenspeed-scheduler` `0.1.58` from
PyPI, and `tokenspeed-smg` `1.16.0.post20261204`, the gateway that TokenSpeed
revision pins.

For synthetic throughput, the golden-AL connector derives acceptance from the
DFlash2 v2 curve (block verification) at each override's draft count and, as
for DSpark, selects the greedy sampler and removes the speculative-sampling and
block-verification settings. Eval runs verify for real with the triton sampler,
speculative sampling and block verification.
