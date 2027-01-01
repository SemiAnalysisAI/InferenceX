# Submit a VideoGenX deployment

Follow these steps to add or change a VideoGenX deployment, from choosing a
config to a published result. Every deployment must meet
[VideoGenX Standard v0.1](STANDARD.md); this guide covers the
mechanics. Each step links the section that holds its detail.
[Native video delivery](../inferencex-e2e/docs/video-generation.md) explains how the
sweep runs, what a result bundle contains, and how reuse is validated.

| Step | Owner |
| --- | --- |
| [1. Choose the deployment](#1-choose-the-deployment) | You |
| [2. Change the recipe and config row](#2-change-the-recipe-and-config-row) | You |
| [3. Check locally](#3-check-locally) | You |
| [4. Append the changelog entry](#4-append-the-changelog-entry) | You |
| [5. Open the PR and start the sweep](#5-open-the-pr-and-start-the-sweep) | You open the PR. A maintainer labels a fork PR. |
| [6. Confirm the run qualifies](#6-confirm-the-run-qualifies) | You |
| [7. Get review and sign-off](#7-get-review-and-sign-off) | One eligible CODEOWNER, then a core maintainer |
| [8. Reuse and merge](#8-reuse-and-merge) | An authorized maintainer |
| [9. Verify publication](#9-verify-publication) | Merge Ingest publishes. You verify. |

A vendor that measures on its own systems submits a labeled preview instead, which never
enters History: see [PREVIEW_SUBMITTING.md](PREVIEW_SUBMITTING.md).

## 1. Choose the deployment

The configured deployments are the `*-video` keys in
[`nvidia-master.yaml`](../inferencex-e2e/configs/nvidia-master.yaml) and
[`amd-master.yaml`](../inferencex-e2e/configs/amd-master.yaml). Each key names its
recipe directory under
[`srt-slurm-recipes/`](../inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/).

Start from an existing combination. Keep its frozen workload, model revision,
concurrency population, and measurement boundary. To change a deployment, edit its
row. To add a deployment that must stay separately selectable, copy the row under a
distinct key with its own recipe. A new model, engine API, topology, or model-view
format needs maintainer adapter validation before it can be a recipe-only
contribution.
A workload change adds the next `release-v<N>` set, or a new spec file when it changes the
model or a generation parameter ([specs/README.md](specs/README.md)).

## 2. Change the recipe and config row

Change the native recipe and the master config row. Do not add a launcher or modify
the Python client. Keep the native serve and client entrypoints and the telemetry
binding.

- Put the complete engine command after the `--` in `services[].args`.
- Put nonsecret process settings in `services[].env`.
  [Native video delivery](../inferencex-e2e/docs/video-generation.md)
  lists the placeholders the binder substitutes and the names it rejects.
- Set `services[].env.VIDEO_RUNTIME_REVISION` to the engine's 40-character commit.
  The binder rejects any other value, and the server records it as the engine
  revision.
- Set only the keys `_RECIPE_KEYS` in
  [`video.py`](../inferencex-e2e/infx/srt_slurm/video.py) lists, on the one `video-server`
  service; the binder rejects any other key, so a recipe cannot change the image, the node
  pool or the srun options.
- Pin the image by SHA256 digest, and use its real interpreter and architecture.
  Each row's current image is in its master config entry.

Name the recipe `<model-prefix>/<engine>/<gpu>-<precision>/video/agg-<layout>.yaml`, which
extends the [recipe naming convention](../inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/RECIPES.md#directory-and-filename-convention).
Matrix generation rejects any other video `srt-recipe`.

- `<layout>` lists each parallel degree above 1 in the order
  `tp pp ep dp pcp cfg ulysses ring`, for example `agg-cfg2-ulysses4.yaml`. vLLM-Omni's
  `--usp` is `ulysses`. A recipe whose degrees are all 1 is `agg-tp1.yaml`.
- A degree set to `{gpus_per_node}` has no number: one recipe that serves 1, 2, 4 and 8
  GPUs with Ulysses is `agg-ulysses.yaml`. Leave out settings that equal the GPU count,
  such as VAE patch parallelism and text-encoder TP.
- Set the recipe `name` to `<model-prefix>-<engine>-<file stem>`, for example
  `wan22-vllm-omni-agg-cfg2`.

A shared image does not qualify a different topology or SKU. Each selected
deployment qualifies through its own sweep. Maintainers stage model snapshots in the
runner's existing Hugging Face cache. Do not patch the cache or pass launch flags
outside the recipe.

## 3. Check locally

Render the changed deployments and list the changed config keys as
[Render a deployment locally](../inferencex-e2e/docs/video-generation.md#render-a-deployment-locally)
describes. If you changed code under `video-generation/`, run its
[local checks](README.md#local-checks). For code under `inferencex-e2e/infx/`, run
the [repository local checks](../AGENTS.md#local-checks).

## 4. Append the changelog entry

Append one entry to the physical end of
[`perf-changelog.yaml`](../inferencex-e2e/perf-changelog.yaml). List every affected
config key, and include `video-generation` in `scenario-type`. The planner rejects
an entry whose named video configs would otherwise plan no jobs.

```yaml
- config-keys:
    - h3-bf16-h100-sglang-video
  scenario-type: [video-generation]
  description:
    - "<what changes in the deployment>"
  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/XXX
```

Leave `append-only` unset, because video runs only as a regular sweep. The
[performance changelog rule](../CONTRIBUTING.md#pr-review-flow) covers the one-entry
limit and byte preservation.

## 5. Open the PR and start the sweep

Write the title and body as [PR descriptions](../CONTRIBUTING.md#pr-descriptions)
requires. Then start the sweep.

- **Same-repository PR.** Apply exactly one primary label, normally
  `full-sweep-fail-fast`. `run-sweep.yml` then sweeps the changelog matrix.
- **Fork PR.** Mark the PR ready for review and resolve merge conflicts. A
  maintainer applies the label, which approves only the current head and dispatches
  the [trusted sweep](../.github/workflows/README.md#trusted-external-fork-sweep-dispatch-poc).
  After each push, the maintainer removes and re-adds the label.

Do not add `evals-only` or `agentx-fast`, because a run with either label cannot be
reused. [PR sweep labels](../.github/workflows/README.md#pr-sweep-labels) describes
every label and modifier.

## 6. Confirm the run qualifies

The qualifying run is the full regular sweep, from any PR, that rule 13 of the
[standard](STANDARD.md#rules-for-a-result) defines. Its `validate-video-results`
job must pass. That job checks the
[reuse conditions](../inferencex-e2e/docs/video-generation.md) against the retained
evidence of every selected deployment, and a deployment qualifies as rule 11
defines. Keep failed attempts. An ad hoc diagnostic run cannot replace the
qualifying sweep.

Inspect the run's artifacts:

- `video-sweep-manifest` identifies the selected attempt and deployments.
- Each `h3-results-*` bundle holds `manifest.json`, `ci.json`, `SHA256SUMS`, and the
  request, media, and power evidence under `gpu/c*/`.
- Each cell's `gpu/c*/attestation.json` checks the engine's own startup arguments
  and log; rules 6 and 7 in [Enforcement on main](STANDARD.md#enforcement-on-main)
  list what the SGLang attestation checks and what it misses. A vLLM-Omni log shows
  less: its attestation checks quantization and each request, and lists the rest
  under `server.declared_only`. A failed attestation leaves the cell unverified.
- Each cell's `metrics.time_breakdown` in `serving-smoke.json` splits a clip's time
  by source and gates nothing:
  - `client_measured`: segment medians the client measured;
  - `engine_reported`: the engine's own stage timers, which do not sum to the client
    latency, or null with a reason when its log carries none;
  - `cold_start`: when the server started, the launcher saw it ready and the first
    request started, and the warmup clip's time to set against the cell's
    `metrics.client_ready_p50_seconds`.

Never hand-edit a bundle to make its result eligible. If a deployment fails, see
[Troubleshoot a run](#troubleshoot-a-run).

## 7. Get review and sign-off

The master configs and the recipes have vendor owners in
[CODEOWNERS](../.github/CODEOWNERS). One eligible CODEOWNER posts the
[PR Review Checklist](../CONTRIBUTING.md#the-pr-review-checklist-codeowner-sign-off).
A core maintainer gives final approval.

## 8. Reuse and merge

After the final sweep passes, an authorized maintainer comments `/use <run_id>` to
select it. [Reuse at merge](../CONTRIBUTING.md#reusing-your-prs-green-sweep-at-merge-with-use)
describes the rules.

- **Same-repository PR.** The maintainer merges with
  `infx.workflows.merge_with_reuse`.
- **Fork PR.** The maintainer pins the trusted `e2e-tests.yml` run by its ID, then
  squash-merges by hand with the
  [pin trailers](../.github/workflows/README.md#reusing-an-approved-pr-full-sweep) as
  the commit body. Automatic selection finds only `run-sweep.yml` runs, and
  `merge_with_reuse` refuses fork PRs.

## 9. Verify publication

On the merge to `main`, Merge Ingest publishes the reused run as
[native video delivery](../inferencex-e2e/docs/video-generation.md) describes.
Confirm that the post-merge jobs pass, as [After merging](../CONTRIBUTING.md#after-merging)
requires. Then use the App's published History and read-only video API to retrieve
the original source. An unpublished source is not an official result, and opening a
comparison must not publish it. Do not copy media by hand.
For playback previews, use the [app’s backfill procedure](https://github.com/SemiAnalysisAI/InferenceX-app/blob/main/docs/video-history.md#web-playback-renditions).

Post the production link,
[inferencex.semianalysis.com/vgx](https://inferencex.semianalysis.com/vgx), with a screenshot of the
ingested result in the PR or request thread. If the result is not in production, report the ingest
as blocked and name the failing step.

## Reference quality (PSNR)

[Video Quality](../.github/workflows/video-quality.yml) runs after a same-repository
Run Sweep. For a trusted external PR, [End-to-End Tests](../.github/workflows/e2e-tests.yml)
dispatches it on `main` after the video jobs finish, even if some failed.

The workflow compares measured clips with the public Diffusers references for
their workload and, for Wan2.2, GPU family. The [descriptor list](reference/README.md#descriptors)
names the score artifacts.

### Adding hardware

Include reference coverage with a new runner SKU. Use existing approved results and
check the plan, sample inputs and hardware coverage before scheduling new work.

- Reuse a matching reference when its initial noise and a same-case Diffusers
  sample agree. Compare both video and audio inputs when the workload has audio.
  A shared GPU family name or seed alone cannot establish this.
- For an uncovered Wan2.2 target, use the [720p reference workflow](reference/README.md#generate-a-candidate-set-in-github-actions)
  in the hardware PR. Check the pilot before rendering missing cases on idle capacity.
  Keep candidate clips separate from reference clips and release them only after review.
- Match every measured slot in each deployment to its score or a recorded reason.
  The coverage job checks mixed runs one bundle at a time. Missing scores
  fail Video Quality independently of the benchmark. It checks coverage, not
  the PSNR value. Retired Wan 480p data stays outside this check.

### Recover missing scores

If dispatch or scoring failed, retry only Video Quality. Do not rerun End-to-End Tests
or its dispatch job. A new attempt can leave the validated sweep manifest out
of date and prevent reuse. Set `run_id` and `run_attempt` from `run-id` and
`run-attempt` in `video-sweep-manifest`, then run

```bash
gh workflow run video-quality.yml --repo SemiAnalysisAI/InferenceX --ref main \
  -f run_id="$run_id" -f run_attempt="$run_attempt"
```

Scoring runs separately from publication. Verify that each approved deployment
has its reference scores after both workflows finish.

The score is advisory: the [standard](STANDARD.md#recorded-not-gating) records it and never gates on it.
[Reference PSNR](README.md#reference-psnr) describes the method and the reasons a
clip stays unscored.

## Troubleshoot a run

During execution, the native `recipe.lock.yaml` and the scheduler job record identify
the submitted configuration. Inspect `logs/video/server/launch.json` for the actual
argv, environment, and assigned GPU UUIDs. `spec.json` retains the selected model
and workload. Service startup failures are in `logs/service_video-server.out` and
`logs/sweep_<job>.log`. Client failures remain in each cell's `baseline/run.json`.

`spec.json` also records the layout that argv deploys (`deployment`; its `gpu_factors`
multiply to the GPU count) and each GPU's model, memory and driver (`gpu_hardware`).

Native power failures retain `power-validation.json`. When you report a problem,
keep the run ID, attempt, source head, executed checkout, recipe fingerprint, and
plan hash distinct.
