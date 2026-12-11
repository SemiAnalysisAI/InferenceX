# VideoGenX Standard v0.1

Scope: MiniMax-H3 ([`specs/h3-v2.yaml`](specs/h3-v2.yaml) set `release-v2`)
and Wan2.2-T2V-A14B ([`specs/wan22-v2.yaml`](specs/wan22-v2.yaml) set `release-v1`),
which share the same 20 prompts, seeds and warmup. One node with 1, 2, 4 or 8 GPUs,
concurrency 1, on SGLang and vLLM-Omni, in the BF16 [precision tier](#precision-tiers)
and, on vLLM-Omni, the FP8 tier. Not every deployment runs all four GPU counts; the
[deployment list](../inferencex-e2e/docs/video-generation.md) has the current set.
Scope owner: `@edwingao28`.

Changing a rule bumps the version. Two additions under unchanged rules do not: a
new model, whose PR adds its spec with a `release-v1` set, and an engine's FP8
method, whose PR adds it to the [precision table](#precision-tiers).
[Trust boundary](#trust-boundary) states what a merge requires.

## Rules for a result

A result counts toward VideoGenX v0.1 only when it meets every rule below. Rule 12
defines the latency metric; every other rule blocks a result that breaks it.

| # | Rule | Why | Owner |
| --- | --- | --- | --- |
| 1 | Every measured deployment runs a released set, `release-v<N>`, of a spec for its model in [`specs/`](specs/). A released set never changes. A change to prompts, seeds or run counts adds the next `release-v<N>` to the same spec file. A change to the file's `model`, `generation` or `fairness` block, such as the denoising steps or the resolution, adds a new spec file whose first set is `release-v1`, because every set in a file shares those blocks. | Deployments with the same plan hash ran the same work. | `@functionstackx` |
| 2 | The image is pinned by SHA256 digest, the engine by its 40-character commit (`VIDEO_RUNTIME_REVISION`) and the model by revision. | Anyone can rerun the exact point. | `@edwingao28` |
| 3 | One node per deployment. Each GPU count is its own deployment and names a `video/agg-<layout>.yaml` recipe, where `<layout>` states the GPU split; a degree without a number, as in `agg-ulysses.yaml`, takes the row's GPU count. | Each layout qualifies on its own sweep. | `@edwingao28` |
| 4 | Concurrency 1. | Rule 11's zero failure tolerance and fixed sample count assume one request at a time. | `@edwingao28` |
| 5 | Every engine encodes with libx264 `ultrafast`, CRF 18 and yuv420p; H3 adds AAC audio at 32 kHz stereo. | Encoding time is inside the measured latency. | `@functionstackx` |
| 6 | No work is reused across requests: the prompt-embedding (conditioning) cache is off. | Every request does the full work. | `@functionstackx` |
| 7 | Every result belongs to one [precision tier](#precision-tiers), BF16 or FP8, which its row declares in `precision`. The engine flags must match the declared tier, and nothing outside the tier's list may change what is computed. Results of different tiers are never merged into one curve. | FP8 changes the output, and v0.1 has no score that compares an FP8 clip with its BF16 twin, so FP8 is shown beside BF16 and never ranked against it. Every other lossy speedup would need that missing score too. | `@functionstackx` |
| 8 | A row may use only engine settings and optimizations that a registry lists as reviewed. The registry, not the submitter, decides; anything outside it is refused. | A new technique cannot enter either tier unreviewed. | `@SemiAnalysisAI/core` |
| 9 | All configuration lives in the recipe and the master config row: no launcher or client change, no cache patching, no launch flags outside the recipe, no secrets in settings. | The recipe fingerprint describes the whole deployment. | `@edwingao28` |
| 10 | Every clip passes the technical checks: it decodes fully; video is H.264 yuv420p at a stable resolution; frame count matches and fps is within 0.1% with even frame spacing; duration is within one frame; the picture is not blank; frames change where the prompt needs motion. H3 audio is AAC at 32 kHz stereo with continuous timestamps, above −80 dBFS where the prompt needs sound. | A clip that fails cannot count toward speed. | `@functionstackx` |
| 11 | A deployment qualifies only when its warmup clip is valid, all 20 measured clips are valid and its native power is valid. | The median is taken over the complete population. | `@functionstackx` |
| 12 | Latency per clip is `submit_to_media_seconds`: the time from submit until the finished MP4 is downloaded, including encoding and polling. Charts use the median over the valid measured clips; the warmup is not counted. | One definition for every engine. | `@functionstackx` |
| 13 | The qualifying run is a full regular sweep whose video rows carry the same recipe fingerprints as the merged commit's video rows, and whose `validate-video-results` job passed. A maintainer selects it with `/use <run_id>`; it may come from any PR. Merging publishes that run; nothing reruns on `main`. | The published number is the reviewed number. | `@SemiAnalysisAI/core` |

## Precision tiers

The two tiers run the same workload and pass the same checks. They differ only in
the precision of the DiT's linear layers.

- **BF16.** Weights and activations are BF16 throughout. This is the lossless
  tier.
- **FP8.** Inside the DiT's transformer blocks, the linear layers run in FP8: the
  weights are quantized at load and the activations at run time. The attention
  computation, the embedders, the text encoder and the VAE stay BF16. An engine
  enters the tier through a reviewed FP8 method in the precision table,
  `_PRECISION_FLAGS` in [`srt_slurm/video.py`](../inferencex-e2e/infx/srt_slurm/video.py). In v0.1
  only vLLM-Omni has one, `--quantization fp8`.

In both tiers:

- Allowed, because they change how the work is scheduled, not what is computed:
  tensor, Ulysses, ring and CFG parallelism; text-encoder tensor parallelism; VAE
  tiling and patch parallelism; a choice among attention backends and kernels that
  compute in BF16.
- Also allowed: changing where the weights live. CPU offload, layerwise offload
  and FSDP sharding move weights without changing the result, and the transfer
  time counts toward latency like any other work. SGLang's `--performance-mode`
  values `auto` (its default) and `memory` choose these settings from free GPU
  memory, so SGLang rows set `--performance-mode speed`, which can turn on FSDP at
  2 or more GPUs.
- Not allowed: changing any workload or encoding setting; any precision the tier
  does not name, including FP4 and FP8 outside the DiT's linear layers; quantized
  attention, such as INT8 query-key products; work reused across requests; step
  caching such as TeaCache or FirstBlockCache; sparse attention; LoRA; launch flags
  or patches outside the recipe.

## Recorded, not gating

These values are recorded with each result and never block it.

- Frozen-frame fraction. No calibrated threshold exists yet.
- Reference PSNR, as [Reference PSNR](README.md#reference-psnr) describes.
  `quality_status` stays `unjudged`. Both workloads have Diffusers references: one
  H3 `release-v2` set for every GPU, and one Wan2.2 set each for Hopper and
  Blackwell, the GPU families every Wan2.2 row runs on
  ([descriptors](reference/README.md#descriptors)). On 2026-12-11 every published
  clip of the two is scored: 920 H3 clips at 10.08–37.06 dB and 540 Wan2.2 clips at
  11.38–27.57 dB. The score cannot gate, because a low score does not show that an
  engine is wrong: on 17 of the 20 Wan2.2 Hopper cases, an H200 vLLM-Omni clip and
  an H100 SGLang clip match each other more closely than either matches the
  reference (`watch-turntable`: 23.0 dB between them, 16.8 and 16.9 dB to the
  reference).
- TF32 and other settings that change how FP32 matrix multiplies compute or
  accumulate. They are not weight or activation precisions, which the precision
  tiers fix.

## v0.1 deliverables

These do not gate a single result. They are what v0.1 delivers as a project.

| Deliverable | What it requires | Why | Owner |
| --- | --- | --- | --- |
| VLM judge calibration | A VLM judge is calibrated offline against human-rated clips; v0.1 requires only the calibration report. The judge never blocks publication, and the dashboard does not change in v0.1. | The technical checks cannot tell whether a clip shows its prompt. | `@edwingao28` |
| Engine coverage | SGLang, vLLM-Omni and Sol-Engine all run under these rules. | Every engine in scope is measured the same way. | `@edwingao28` |
| Workload size | Each workload states its size per clip: latent tokens, DiT forward passes (denoising steps × guidance branches) and estimated DiT FLOPs. The size describes the workload and never ranks results; results from different workloads are never merged into one curve. | Video seconds do not measure work: H3 (5.17 s) and Wan2.2 (5.06 s) are nearly the same length, yet Wan2.2 at 1280x720 needs about 3.0× H3's DiT compute per clip (519 against 171 PFLOP, estimated). | `@edwingao28` |

## Trust boundary

The code that checks a result runs at three trust levels:

- **(a) PR code.** Run Sweep's GPU jobs and `validate-video-results` run the PR merge
  ref's code, including the validator and the workflow YAML. Its collect and compare
  jobs run `main`'s tooling. On the fork route, the fork's code runs the GPU job,
  packaging and attestation.
- **(b) InferenceX `main`'s code.** Merge Ingest runs after the merge, so its code
  already includes the PR's own edits to the checks. Video Quality runs when a PR's
  Run Sweep finishes, on `main` as it is then, so it does not include the PR's edits.
- **(c) InferenceX-app `main`'s code.** `h3-media.yml` and the publish endpoint.

`main`'s rulesets require no status checks; one approval from `@SemiAnalysisAI/core`
merges, and admins and the rulesets' bypass list can merge without it. So checks at
(a) are advisory. Merge Ingest is the only InferenceX stage that can refuse a result,
and only on the pushes that run it: pushes that touch `perf-changelog.yaml`.

Known v0.1 limit: for a fork run, `main` re-checks bookkeeping only, which is
checksums, identities, fingerprints and the clip population. It reads the power and
attestation verdicts without recomputing them, does not decode the media again and
does not see which image actually ran.

Each fact is checked once per trust level, at the earliest stage that has the
information.

## Enforcement on main

What the code on `main` checks today. This section changes when a check is added
or removed; the rules above do not. Status is Enforced, Partial (the code checks
part of the rule) or Not checked.

| Rule | Status | Checked on `main` | Not checked |
| --- | --- | --- | --- |
| 1 | Partial | Config validation ([`validation.py`](../inferencex-e2e/infx/matrix/validation.py)) accepts only a `release-v<N>` set. The binder ([`srt_slurm/video.py`](../inferencex-e2e/infx/srt_slurm/video.py)) writes the selected set's plan hash into the bound recipe, so the recipe fingerprint covers it, and serve and client refuse a plan that does not hash to it (`selected_plan`, [`srt_selected.py`](evaluator/srt_selected.py)). [`released_sets.py`](specs/released_sets.py) requires every released set since `283fb864d` to keep the plan hash it first had. It runs in [Test Video Harness](../.github/workflows/test-video-harness.yml) on pull requests and pushes that touch the video paths (advisory), and in Merge Ingest before a video publication (refuses). `require_merged_rows` ([`video_artifacts.py`](../inferencex-e2e/infx/results/video_artifacts.py)) refuses a merge whose video rows differ in fingerprint from the reused run's. | Merge Ingest runs the released-set check only on a push that publishes video, so an edit in any other push lands on `main`; the next video publication then refuses until the edit is reverted. Merge Ingest runs the merged code, so a PR that edits `released_sets.py` runs its own edit. |
| 2 | Partial | Config validation (`VideoMatrixEntry`, [`validation.py`](../inferencex-e2e/infx/matrix/validation.py)) requires a video row's image to be pinned by digest, and Merge Ingest's plan step checks it again. The binder requires a 40-character `VIDEO_RUNTIME_REVISION` and model revision. The serve step records the declared digest as `image_digest` ([`srt_selected.py`](evaluator/srt_selected.py)). | Known v0.1 gap: nothing observes the image that ran. A cached squash file at the image's path is reused without a digest check (`reuse_or_registry`, [`squash.py`](../inferencex-e2e/infx/launch/backends/slurm/squash.py)), and nothing compares the engine commit with the image. |
| 3 | Partial | Config validation ([`validation.py`](../inferencex-e2e/infx/matrix/validation.py)) allows video only as a single-node scenario and checks the recipe name. The binder requires `--num-gpus` to equal the row's `gpus` (`_bind_command`), `serve` ([`srt_selected.py`](evaluator/srt_selected.py)) refuses to start when the visible GPU count differs, and `validate_video_artifacts` ([`video_artifacts.py`](../inferencex-e2e/infx/results/video_artifacts.py)) requires the bundle to record as many distinct GPU UUIDs as the row's `gpus`. | Nothing compares the layout in the recipe name with the engine's parallel flags, so `agg-cfg2.yaml` could run Ulysses 2. |
| 4 | Enforced | Config and matrix validation ([`validation.py`](../inferencex-e2e/infx/matrix/validation.py)) accept only `conc-list: [1]` for a video row; `validate_video_artifacts` requires the cells to match it. |  |
| 5 | Enforced | [`h3-v2.yaml`](specs/h3-v2.yaml) and [`wan22-v2.yaml`](specs/wan22-v2.yaml) are schema 2 specs, which put the encoding in the plan hash. The runner ([`runner.py`](evaluator/runner.py)) refuses a schema 2 plan without a preset and CRF and requests that encoding from each engine; [`media.py`](evaluator/media.py) checks codec, pixel format and AAC and reads CRF and preset from the x264 SEI header. | Nothing refuses a row that names the schema 1 `wan22.yaml`, which still holds a `release-v1` set; such a row would run with no encoding request or check. |
| 6 | Enforced | The binder ([`srt_slurm/video.py`](../inferencex-e2e/infx/srt_slurm/video.py)) requires SGLang `--disable-conditioning-cache` and vLLM-Omni `OMNI_DIFFUSION_PROMPT_EMBED_CACHE=0` for every spec. The SGLang attestation requires `disable_conditioning_cache`. | vLLM-Omni is checked only as declared; see rule 7. |
| 7 | Partial | The binder's `_PRECISION_FLAGS` ([`srt_slurm/video.py`](../inferencex-e2e/infx/srt_slurm/video.py)) allows SGLang only `bf16` and vLLM-Omni `bf16` or `fp8`; an `fp8` row must pass `--quantization fp8` and a `bf16` row may not pass `--quantization`. The binder refuses a vLLM-Omni `--cache-config` that turns any cache on and requires each cache the model turns on by default to be passed as false (`_refuse_cached_vllm_omni`); any other cache flag, and any attention backend outside its list, is not in `_REVIEWED` and is refused. The SGLang attestation ([`attestation.py`](evaluator/attestation.py)) checks, from the engine's startup arguments and log, that no cache-dit config, quantization, precision override or LoRA is set, that the log shows no cache-dit, that every attention backend is dense, that the DiT weights load in BF16, and that every request ran the declared shape, seed and steps; it records weight placement without gating on it. Publication requires a valid attestation for every SGLang cell (`validate_video_artifacts`). The App gives each tier its own series ([`deployment.ts`](https://github.com/SemiAnalysisAI/InferenceX-app/blob/main/packages/app/src/components/video-benchmark/deployment.ts)) and shows BF16 by default. | Known v0.1 gap: vLLM-Omni has no runtime evidence. `validate_video_artifacts` exempts it from the attestation (`UNATTESTED`), so its rows, FP8 included, are checked only as declared, and nothing after the binder checks precision. |
| 8 | Partial | `_REVIEWED` ([`srt_slurm/video.py`](../inferencex-e2e/infx/srt_slurm/video.py)) lists, per engine, the flags a row may pass and their allowed values, the environment variables, the exact preambles and the required flags; `_REVIEWED_MODELS` adds per-model entries. The binder refuses anything else. | Only MiniMax-H3 has a model row, so Wan2.2 is held only to the engine-wide entries. `--enable-torch-compile`, `--model-type` and `--warmup-*` take any value. InferenceX records no `configuration.optimizations`, which the App reads (`resultsEvidence`) and classifies with its registry ([`optimizations.ts`](https://github.com/SemiAnalysisAI/InferenceX-app/blob/main/packages/app/src/components/video-benchmark/optimizations.ts)), so every published run reads as having no optimization. |
| 9 | Partial | `check_video_fragment` ([`srt_slurm/video.py`](../inferencex-e2e/infx/srt_slurm/video.py)) lets a recipe set only `schema`, `name`, `resources.gpu_type` and one `video-server` service's `name`, `args`, `env`, `preamble` and `readiness.timeout_seconds`. `compose_video_recipe` refuses a recipe that restates an environment variable the shared [`video.yaml`](../inferencex-e2e/configs/srt-recipes/video.yaml) sets for the server; no other key a recipe may set overlaps that file. Environment names must be on the list, `_declared_server_env_keys` refuses launcher-owned and credential-like names (`CREDENTIAL_ENV`), and a preamble must equal a reviewed one. | The shared [`video.yaml`](../inferencex-e2e/configs/srt-recipes/video.yaml) puts the repository checkout on the Python path, so an edit to `evaluator/srt_selected.py` or `infx/bench/video.py` changes the launch after the binder's checks. That code, the shared blocks, the registries themselves and the image's contents get human review only. |
| 10 | Enforced | The runner ([`runner.py`](evaluator/runner.py)) builds the checks from the plan; [`media.py`](evaluator/media.py) marks a clip valid only when every check passes. It checks audio only when the encoding names an audio codec, and the runner requires audio for every model except Wan2.2 (`audio_required`). | `video.picture_presence` fails only a clip whose every frame is blank. Publication reads each clip's verdict from the bundle and does not decode it again. |
| 11 | Enforced | The runner stops before measuring after a failed warmup; `run_complete` ([`bench/video.py`](../inferencex-e2e/infx/bench/video.py)) requires every clip; video finalize ([`results/video.py`](../inferencex-e2e/infx/results/video.py)) fails the job on invalid or missing power; `validate_video_artifacts` refuses invalid power and an incomplete clip population at publication. The App's `qualifies` ([`points.ts`](https://github.com/SemiAnalysisAI/InferenceX-app/blob/main/packages/app/src/components/video-benchmark/points.ts)) is the one qualification rule for `/vgx`, History and the API: it requires 20 scheduled clips and at least `DASHBOARD_SAMPLE_FLOOR` latency samples, which come only from a cell the bundle marks complete and verified (valid power, and a valid attestation where one applies). | The App reads those flags from the bundle without recomputing them. Publication does not recheck the warmup. |
| 12 | Partial | The runner writes `submit_to_media_seconds` per clip; [`serving.py`](evaluator/serving.py) takes the median; the App reads the per-clip values ([`tradeoff.ts`](https://github.com/SemiAnalysisAI/InferenceX-app/blob/main/packages/app/src/components/video-benchmark/tradeoff.ts)). | When no measured clip of a complete, verified cell records `submit_to_media_seconds`, the App falls back to `summary.latency_median_seconds` (`summaryMedian`), the median of a different field, `latency_seconds`. `validate_video_artifacts` does not require the per-clip field. |
| 13 | Partial | The planner ([`plan.py`](../inferencex-e2e/infx/matrix/plan.py)) rejects append-only video. Merge Ingest ([`merge-ingest.yml`](../.github/workflows/merge-ingest.yml)) resolves the `/use`, checks the released sets, runs `validate_video_artifacts --merged-plan` (a bundle for every swept row, and merged video-row fingerprints equal to the reused run's), then uploads a selection of the validated bundles and dispatches the publication. `video-reuse-check` in Run Sweep reruns that validation on each later push to the PR (advisory). The App's publish endpoint ([`video-provenance.ts`](https://github.com/SemiAnalysisAI/InferenceX-app/blob/main/packages/app/src/lib/video/video-provenance.ts)) accepts only a merge run that is a Merge Ingest push run on `main`, whose selection names the same source run, and bundles whose manifest and `SHA256SUMS` digests match that selection. | Merge Ingest takes the latest authorized `/use` and the source run's current attempt when it runs, so a rerun after a later `/use` or a source-run rerun publishes a run that no pre-merge gate checked. A pinned `/use` accepts a source run that failed or was cancelled, so whether `validate-video-results` passed is never checked; Merge Ingest's own validation stands in for it. Neither `validate-video-results` nor `video-reuse-check` is a required check. |

| Deliverable | Status | Today |
| --- | --- | --- |
| VLM judge calibration | Not started | No judge and no calibration report exist in this repository. |
| Engine coverage | Partial | SGLang and vLLM-Omni run. Sol-Engine is not supported: the binder accepts only `sglang` and `vllm-omni`, and only SGLang has an attestation. |
| Workload size | Partial | Launch computes it from spec constants (`stage_video_identity` in [`collect.py`](../inferencex-e2e/infx/launch/drivers/srt/collect.py) calls `workload_size` in [`video_spec.py`](specs/video_spec.py)) and fails when the spec declares none; the bundle manifest carries it. The constants are declared by hand, sit outside the plan hash and are not checked at publication. The App does not show it. |
