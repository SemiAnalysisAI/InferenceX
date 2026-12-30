# Ergo B300 routed-expert dump: connector hook, format and run plan

Branch `dnm/b300-ergo-routing-dump`, rebuilt on the pinned-image branch
`dnm/b300-ergo-vllm-main-profile` (the older commit `a890441` patched the MoE block and could not
name a request or a draft position; it is superseded).

A data dump, never a performance result: the run uses the stock decode path, no profiler, and
`INFX_REAL_ACCEPTANCE=1`, so drafts are verified by the recipe's own rejection sampling.

## Where the data comes from

`InlineAuxOutputSchedulerConnector.take_output`
(`vllm/distributed/aux_output_connector/connector.py:530` at engine commit `ba7111d19`) is the only
place where a step's whole draft block and its acceptance are both in hand:

- `request_output.rows` holds every row the model forwarded for the request in that step, rejected
  draft rows included, one row per draft-block position.
- `local_end = request.num_tokens - 1 - request_output.token_start` is the number of rows whose
  tokens the request kept, so acceptance is known even for a request that finishes inside the step.
- The next line returns `request_output.rows[:local_end]`, i.e. the trim. The hook snapshots before
  it.

`configs/ergo-router-dump-b300.sh` copies the capture module to
`distributed/aux_output_connector/ergo_router_dump.py` in the image's vLLM package and inserts one
call before that return. The install is checked for a unique anchor, must compile, and the module is
imported once at setup, so a broken image fails at setup rather than during load. The hook is inert
unless `INFX_ERGO_DUMP_DIR` is set.

The files land on the node, so AgentX traffic is unchanged and needs no client patch. Rows are copied
on the CPU (9 x 63 x 8 bytes per request per step) with no GPU sync; the row counts and the warmup
window keep capture out of prefill. Two visible side effects: the server returns `routed_experts` in
its responses while the flag is on, and the capture costs a few hundred kilobytes per step. Neither
belongs in a timing run.

## Step selection

A step is captured when it holds exactly `INFX_ERGO_DUMP_CONC` requests and every request forwarded
between 1 and 9 rows, so a chunked-prefill step (thousands of rows for one request) is rejected and
counted. The first 200 qualifying steps are skipped as warmup, then 200 are captured, then the dump
stops and writes. Steps are grouped by request id: a repeat inside the window opens the next step,
which holds for async scheduling because the scheduler emits each request once per step.

## Format, one compressed `.npz` per case

- `expert_ids` uint8 `[step, layer, row, 8]`, 63 MoE layers of 256 experts, rows ordered by request
  then draft position. Padding rows hold 255 and are masked; every unmasked id is 0..255.
- `row_mask` bool `[step, row]`: true on real rows, false on the padding of a short step.
- `draft_position` int8 `[step, row]`: position in the draft block, 0 = last accepted token, -1 on
  padding.
- `row_request` int32 `[step, row]`, index into `request_ids` (`<U64`), -1 on padding.
- `request_present`, `rows_per_request`, `accepted_rows`, `accepted_draft_tokens`, `token_start`
  `[step, request]`: per step per request, -1 and false where absent.
  `accepted_draft_tokens = accepted_rows - 1`.
- `step_rows` int32, `step_full` bool, `step_time_unix` float64, `layer_ids` int16 `[layer]`
  (ascending visit order, inferred from `compact_layers`).
- `meta_*` scalars: case, block (9), conc, steps, layers, top_k, warmup skipped, candidate and
  rejected steps, full steps, image, engine commit, checkpoint revision, backend, acceptance,
  `vllm_version`.

## Real acceptance (switch, file:line)

The AgentX throughput planner rewrites `speculative-config` with `rejection_sample_method="synthetic"`
and a pinned acceptance length at `infx/srt_slurm/synthetic_acceptance.py:510` (`_vllm_overrides`),
reached from `:626` whenever `is_synthetic` (`:466-472`) sees `EVAL_ONLY != true`, `IS_AGENTIC` and
`SPEC_DECODING != none`.

- `infx/launch/drivers/srt/submit.py:233`: with `INFX_REAL_ACCEPTANCE=1` the driver calls `srtctl
  apply` directly, so the recipe's own `"rejection_sample_method":"block"`
  (`benchmarks/single_node/srt-slurm-recipes/ergo/vllm/b300-fp4-mtp/agentic.yaml`) stands and DSpark
  drafts are verified against the model.
- `.github/workflows/e2e-tests.yml:110` sets `INFX_REAL_ACCEPTANCE: '1'` for every run dispatched from
  this branch. Revert both with this branch.

## Recipe state

`agentic.yaml` on this branch: image
`vllm/vllm-openai:nightly-17d1fbeb2cf4119e04ab42efcc29406341dee1e8@sha256:1edba771363734a1cd9a5f17cd974605f863accfa675bc7f956e25a272e20f7d`
(engine `ba7111d19`, vllm#78632), TP8, EP off, `moe-backend: flashinfer_trtllm`, no
`additional-config` block: Ergo's specialized decode refuses routed-expert capture
(`vllm/models/ergo/nvidia/specialized_decode/decode.py:176-179`), so this branch keeps the stock
decode step. Cases c1, c8 and c32 add `setup_script: ergo-router-dump-b300.sh` at override level,
`enable-return-routed-experts: true`, `aux-output-config: '{"compact_layers":true}'` and the
`INFX_ERGO_DUMP_*` window.

Capture is bound by `bind_routed_experts_capturer`
(`vllm/model_executor/layers/fused_moe/routed_experts_capturer.py:278-330`) through the MoE router
(`router/base_router.py:284-285`), which records logical global ids before EPLB mapping. The startup
that proves it either binds 63 layers or raises
`Routed-experts capture is not supported with router ...` and fails the load.

## CPU checks before any launch

    python3 utils/test_ergo_router_dump.py
    python3 utils/validate_ergo_router_dump.py <file.npz> --log-mean-al 4.20 --first-moe-layer 1

`--log-mean-al` takes the mean acceptance length from the same run's own `SpecDecoding metrics:`
server lines inside the capture window (`vllm/v1/metrics/spec_decode.py`, the `Mean acceptance
length` field), and fails beyond 3%. `--first-moe-layer` prints the layer-axis mapping: the visit
list is the model's MoE layers, `layer_id >= num_dense_blocks`
(`vllm/models/ergo/configs.py:71-72`), which for a 64-layer checkpoint with one dense block is
1..63.

The unit test covers full steps, a short step, a request that ends inside a step, async scheduling
order, and the request-to-row mapping compared against the engine's token counts; it also runs the
patched `take_output` body against stubs to check that the call fires in the right place with the
right arguments, and that the setup script embeds the current module.

The validator checks 63 layers, 8 distinct ids per unmasked row, ids in 0..255, `block * conc` rows
on full steps, acceptance consistent with the rows forwarded, draft positions per request, and the
mean acceptance against the expected real-acceptance value.

## Cases and generator dry-run

c8 first, then c1 and c32, one 8-GPU node per case, 900 s. c1 captures 1,000 steps
(`INFX_ERGO_DUMP_STEPS`), because a step there holds one block.

    PYTHONPATH=$PWD uv run -q --no-project --python 3.12 --with pydantic --with pyyaml \
      python -P -m infx.matrix.revision generate "$PWD" test-config \
      --config-keys ergo-fp4-b300-vllm-agentic-dspark \
      --config-files configs/nvidia-master.yaml --runner-config configs/runners.yaml \
      --conc 8 --no-evals

Then the same with `--conc 1` and `--conc 32`. Launch command, after the dash shows three idle B300
nodes and no other team's B300 job queued:

    gh workflow run e2e-tests.yml --repo SemiAnalysisAI/InferenceX \
      --ref dnm/b300-ergo-routing-dump \
      -f test-name="ergo-fp4-b300-vllm-router-dump-c8" \
      -f ref=dnm/b300-ergo-routing-dump \
      -f background=true -f duration-override=900 \
      -f generate-cli-command="test-config --config-keys ergo-fp4-b300-vllm-agentic-dspark --config-files configs/nvidia-master.yaml --runner-config configs/runners.yaml --conc 8 --no-evals"

## GLM-5.4 on B300, same capture

Key `glm5.4-fp8-b300-vllm-router-dump`, recipe
`benchmarks/single_node/srt-slurm-recipes/glm5.4/vllm/b300-fp8-mtp/agentic-dump.yaml`, install script
`benchmarks/multi_node/srt-slurm-recipes/configs/glm54-router-dump-b300.sh`. It starts from the
published `agentic.yaml` (MTP with three speculative tokens, sparse MLA, fp8 KV cache, prefix caching)
and adds what routing capture needs: `tensor-parallel-size: 8`,
`aux-output-config: {"enable_return_routed_experts": true, "compact_layers": true}`,
`max-num-seqs: 32`, and the dump environment. Both keys sit in the config object, which is the form
the routed-experts page shows; the separate `--enable-return-routed-experts` flag sets the same field. It does
not enable `latency_specialized` decode; the capture runs the stock decode path.

The model loops. `zai-org/GLM-5.4` config: 78 layers as 26 prelude + 28 looped (run twice) + 24 coda,
`first_k_dense_replace: 3`, 256 routed experts, 8 per token, one shared expert. With `compact_layers`
the routing axis is one row per MoE layer visit, at 103 visits: 23 in the prelude after the three dense
layers, 56 for the looped block across both passes, 24 in the coda. The two passes of a looped layer are
separate rows in visit order, which the layer axis keeps as the engine reports it
(`layer_visit_ids`, prelude, core pass 0, core pass 1, coda). Expert ids stay in 0..255, so the array
stays `uint8` with pad 255; if a future checkpoint exceeds 256 experts the module switches to `uint16`
with pad 65535 and the validator takes `--max-expert-id`.

`INFX_ERGO_DUMP_EXPECT_LAYERS=103` makes the hook warn once if the engine visits a different number
of MoE layers. The engine logs the visits it captures at startup (`capturing layer visits [...]`); the
run log line should list 103 moe visits, and the capture refuses a configuration it cannot serve (it
needs the generate runner, parallel size 1, prefix caching on, and no adaptive speculative
verification; regular MTP is supported).

    PYTHONPATH=$PWD uv run -q --no-project --python 3.12 --with pydantic --with pyyaml \
      python -P -m infx.matrix.revision generate "$PWD" test-config \
      --config-keys glm5.4-fp8-b300-vllm-router-dump \
      --config-files configs/nvidia-master.yaml --runner-config configs/runners.yaml \
      --conc 8 --no-evals

Then `--conc 16`. Both cases take 200 steady decode steps, 200 warmup steps discarded, block 4.
Validate with:

    python3 utils/validate_ergo_router_dump.py <file.npz> --expect-layers 103 --top-k 8 \
      --max-expert-id 255 --pad-id 255 --log-mean-al <AL from the same run's SpecDecoding lines> \
      --layer-note "prelude 0..25, loop 26..53 pass 0, loop 26..53 pass 1, coda 54..77, MoE visits only"
