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

A step is captured when every request in it forwarded between 1 and 9 rows, and it holds any 1 to
`INFX_ERGO_DUMP_CONC` requests, because real AgentX sessions rarely decode in the same step: the c8
run 52872372940 peaked at "Running: 5 reqs" once and mostly held 1-2. A chunked-prefill step
(thousands of rows for one request) is rejected and counted in `prefill_steps`. `step_active` records
how many requests a step held, so kernel claims are made per rows per step, not per configured
concurrency; the rows of a rejected draft still load experts, so all 9 rows of every request count.

A step boundary is the scheduler's own: the setup script also inserts `observe_step()` at the top of
`Scheduler.update_from_output`, one call per model output. That stays exact under async scheduling,
where `build_connector_meta` for the next step runs before this step's outputs are processed; a repeat
request id inside a step still closes it as a safety net.

The first 200 qualifying steps are skipped as warmup, then 200 are captured (1,000 at c1), the file
is rewritten every 100 captured steps, and a progress line lands in the server log every 50. If rows
arrive but no step qualifies within `INFX_ERGO_DUMP_IDLE_TIMEOUT` (300 s), the hook logs an ERROR and
stops the engine, so a silent miss cannot burn another hour of startup.

## Format, one compressed `.npz` per case

- `expert_ids` uint8 `[step, layer, row, 8]`, 63 MoE layers of 256 experts, rows ordered by request
  then draft position. Padding rows hold 255 and are masked; every unmasked id is 0..255.
- `row_mask` bool `[step, row]`: true on real rows, false on the padding of a short step. A step
  holds `9 x step_active` real rows, so the rows of different steps have different counts.
- `draft_position` int8 `[step, row]`: the row's index inside its draft block, 0 = the block's first
  row, -1 on padding. The rows a request kept are its leading `accepted_rows` rows, so the last
  accepted token is `accepted_rows - 1` and every higher position is a rejected draft.
- `row_accepted` bool `[step, row]`: true where the row's token was kept, false on rejected drafts
  and padding. Rejected rows stay in the file and count for kernel load.
- `row_request` int32 `[step, row]`, index into `request_ids` (`<U64`), -1 on padding.
- `row_offset` int32 `[step, request]`: first row of the request's slice in the step, -1 where absent,
  so a reader slices steps whose row counts differ.
- `request_present`, `rows_per_request`, `accepted_rows`, `accepted_draft_tokens`, `token_start`
  `[step, request]`: per step per request, -1 and false where absent.
  `accepted_draft_tokens = accepted_rows - 1`.
- `step_rows` int32, `step_active` int16 (requests in the step), `step_full` bool (every session
  present, 9 rows each), `step_time_unix` float64, `layer_ids` int16 `[layer]` (ascending visit
  order, inferred from `compact_layers`).
- `meta_*` scalars: case, block (9), conc, steps, layers, top_k, warmup skipped, candidate and
  rejected steps, prefill steps, min/max active, active histogram, full steps, image, engine
  commit, checkpoint revision, backend, acceptance, `vllm_version`.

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

The validator checks 63 layers, 8 distinct ids per unmasked row, ids in 0..255, `step_rows` equal to
the rows its requests forwarded and `9 x step_active` at most, `step_active` equal to the requests
marked present, the accepted-row mask and row offsets, acceptance consistent with the rows
forwarded, and the mean acceptance against the same run's server log; it prints the active-request
histogram and the prefill steps dropped.

## Run configuration that the first c8 attempt needed

Two launch-side settings failed on run 52846447747 (c8, 21:49-23:49 UTC), neither of them the hook:

- The server never became healthy. Weights loaded in 36 minutes, then FlashInfer's autotune
  (`vllm/kernel_warmup.py:572`) profiled 21 `trtllm_fp4_block_scale_moe` tactics across the token
  buckets at about 100 s each, so the 7200 s health check expired at 8 of 21. The dump variants now
  pass `kernel-config: {"enable_flashinfer_autotune": false}`: these are data dumps, so the
  heuristic tactic is enough.
- The launched command carried `rejection_sample_method: synthetic, synthetic_acceptance_length:
  4.28`. `INFX_REAL_ACCEPTANCE=1` was set at workflow level in `e2e-tests.yml`, but the benchmark
  runs in the called `benchmark-tmpl.yml`, and a called workflow does not inherit the caller's
  `env`. The template now sets it, which takes the launch driver down the
  `srtctl apply` branch (`infx/launch/drivers/srt/submit.py:233`) instead of the golden-acceptance
  planner.

## Cases and generator dry-run

c8 and c32 together, one 8-GPU node each, 600 s of traffic; c1 after c8 validates, 600 s, capturing
1,000 steps (`INFX_ERGO_DUMP_STEPS`). Startup runs over 30 minutes, so sequential cases waste the
evening.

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
