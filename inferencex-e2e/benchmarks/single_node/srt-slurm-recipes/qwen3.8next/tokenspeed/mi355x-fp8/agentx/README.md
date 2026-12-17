# Qwen3.8-Flash-Next FP8 on MI355X with TokenSpeed

The `agg-variants.yaml` bundle backs the
`qwen3.8next-fp8-mi355x-tokenspeed-agentic-mtp` matrix: one MI355X GPU per
point serving `Qwen/Qwen3.8-Flash-Next-FP8` with TP1/EP1 and the native AgentX
client. The checkpoint stores its routed experts as block-scaled FP8
(128 x 128 blocks) and its PLE table as FP8; the shared experts, attention
projections, mixers and LM head are BF16. Each concurrency selects its own
override:

| Concurrency | Maximum running requests | MTP steps | Decode monokernel | `prefill-decode-min-interval` | PLE table |
| ---: | ---: | ---: | --- | ---: | --- |
| 1 | 2 | 2 | up to 8 rows | 0 | GPU |
| 2 | 4 | 2 | up to 8 rows | 0 | GPU |
| 7 | 14 | 2 | up to 8 rows | 0 | GPU |
| 8 | 16 | 3 | up to 4 rows | 0 | GPU |
| 10 | 10 | 3 | up to 4 rows | 0 | GPU |
| 12 | 1 | 2 | up to 8 rows | 0 | GPU |
| 14 | 3 | 3 | up to 4 rows | 0 | GPU |
| 16 | 16 | 3 | up to 4 rows | 0 | GPU |
| 26 | 26 | 3 | off | 0 | GPU |
| 33 | 7 | 3 | off | 8 | GPU |
| 35 | 5 | 3 | off | 8 | GPU |
| 40 | 40 | 3 | off | 0 | pinned host |
| 44 | 14 | 3 | off | 8 | GPU |
| 48 | 48 | 3 | off | 0 | pinned host |
| 64 | 40 | 3 | off | 8 | pinned host |

Nine points do not queue requests (concurrency 1, 2, 7, 8, 10, 16, 26, 40 and
48): the running limit is at least the concurrency, and twice the concurrency
up to 8, because an AgentX session can have two requests in flight. The other
six (12, 14, 33, 35, 44 and 64) run fewer requests than they have sessions. A
request past the running limit waits for a slot, so decode batches stay small:
a running request decodes faster, at the cost of the time to its first token.
From concurrency 33 the queued points also keep a waiting prompt's prefill
chunks at least eight decode rounds apart (`prefill-decode-min-interval`).

Decode graphs capture up to the running limit. All points use a 262144-token
context, 16384-token prefill chunks, an FP8 E4M3 KV cache, BF16 SSM state and a
200 GB host KV store. Each MTP draft step runs its own QSA indexer and top-k
selection; `index_share_for_mtp_iteration` is not set.

## Decode monokernel and MTP steps

With `decode-monokernel`, a decode step whose verify rows fit the row limit
runs each layer as one kernel launch; larger batches run the regular
captured-graph path. From concurrency 26 nearly every step has more rows, and
the points leave the monokernel off, as do the queued points that run five
requests or more.

Concurrency 1, 2 and 7 run two MTP steps instead of three. A verify launch then
has three rows per request, the monokernel also takes two requests' rows (six,
under its default limit of eight), and the shorter step gains more than the
golden acceptance length loses (2.06 against 2.32). With three MTP steps, two
requests' eight rows are faster on the regular path, so concurrency 8, 10 and
16 set `TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS=4`: the monokernel keeps one
request's rows and the draft steps.

Concurrency 12 runs one request at a time with two MTP steps, so every decode
step is that request's three verify rows on the monokernel. Concurrency 14
runs three requests with three MTP steps and the row limit of 4: the
monokernel takes the steps in which one request is decoding.

The draft steps use the checkpoint's own MTP layer and the BF16 LM head, as
shipped.

## Memory

The checkpoint is 185.5 GB (174.5 GB of FP8 experts and PLE table, 11.0 GB of
BF16). At concurrency 40, 48 and 64, which run 40 requests or more, the 51.2
GB PLE table moves to pinned host memory, which frees HBM for KV. Concurrency
48 lowers `gpu-memory-utilization`
to 0.88: at 0.92, a running limit of 44 ran out of HBM outside the KV pool when
a long prompt's QSA block scores (up to 2 GB,
`TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB`) met a full decode batch.

Host L2 uses kernel I/O and write-back, alongside a 4 GB retraction snapshot
pool. Its 200 GB, the snapshot pool and the pinned PLE table fit within the
GPU's 384,924 MiB share of host memory.

The prefill forward that spans the last prefix-page boundary before a long
prompt's tail also writes the recurrent state there
(`enable-state-checkpoint-in-forward`), and State checkpoints are evicted by
their own last use.

## Wheels

The recipe installs TokenSpeed `0.1.1.post20261215+mk12`, ROCm 7.2 kernel
`0.1.5.post20261215+mk12` and kernel-amd `0.1.4.post20261215+mk12`, the
`20261215` nightly's wheels rebuilt with four open TokenSpeed pull requests
applied, and the unmodified engine `0.1.1.post20261215`, by release URL and
SHA256, with `tokenspeed-scheduler` `0.1.58` and `tokenspeed-smg`
`1.16.0.post20261205`. The nightly is built from
`lightseekorg/tokenspeed@d605479c1ff61fdcb6e51cfc77be43463033fc05`; the rebuilt
wheels are that nightly plus:

- [lightseekorg/tokenspeed#4630](https://github.com/lightseekorg/tokenspeed/pull/4630):
  block-FP8 experts aligned to 128 run the Gluon exact-MFMA MoE instead of the
  portable Triton MoE;
- [lightseekorg/tokenspeed#4631](https://github.com/lightseekorg/tokenspeed/pull/4631):
  the decode monokernel serves block-FP8 routed experts, which it refused;
- [lightseekorg/tokenspeed#4632](https://github.com/lightseekorg/tokenspeed/pull/4632):
  `TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS`;
- [lightseekorg/tokenspeed#4739](https://github.com/lightseekorg/tokenspeed/pull/4739):
  the exact-MFMA MoE picks its 16-row tile up to 24 routed rows per expert.

Their source is `chunfangamd/tokenspeed@8df576605` (branch `qwen38-fp8-mk12`),
and they differ from the nightly's wheels only in the files those pull
requests change. `docs/waiver/` records the patch and its removal: when the
four pull requests are in a nightly, the recipe pins that nightly's wheels.

The runner image, pinned by digest in the master config, provides ROCm torch;
`tokenspeed-nightly-rocm.sh` installs the pinned packages without replacing
it. The worker pins the checkpoint revision
`7fb48d708ca6cd8eeed8f4db0433be18af96984f`.

## Serving stack

The pinned srt-slurm backend launches a headless TokenSpeed worker behind
SMG's ZMQ transport and scrapes the worker's HTTP metrics listener. The
gateway uses the `qwen3_thinking` reasoning parser, passthrough routing,
L0/L1 tokenizer caches and warn logging, with retries, the circuit breaker
and load monitoring disabled.

The golden-AL connector derives synthetic throughput acceptance from the
committed model curve and each point's MTP step count and selects greedy
sampling. Eval-only runs remove synthetic acceptance and verify for real with
the recipe's `triton` sampler, since ROCm has no FlashInfer sampler.
Acceptance lengths are not stored in the recipe.
