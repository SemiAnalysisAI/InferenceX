# Native video delivery

The `video-generation` scenario schedules one server job per deployment.

The VR200 recipes select 1, 2 or 4 GPUs at concurrency 1 for MiniMax-H3
and Wan2.2-T2V-A14B in BF16 on SGLang and vLLM-Omni.

The RTX PRO 6000 recipes select 2, 4 or 8 GPUs at concurrency 1 for the same models,
precision and engines. H3 uses two-way tensor parallelism and Wan2.2 uses CFG parallel 2.
Four and eight GPUs add Ulysses 2 and 4.

The RTX 5090 recipes select 1, 2, 4 or 8 GPUs at concurrency 1 for MiniMax-H3 and Wan2.2-T2V-A14B
in BF16 on both engines. They keep part of the weights in host memory.

The GB200 recipes select 1, 2, 4 or 8 GPUs for MiniMax-H3 in BF16 on both engines, with the
arm64 images. With 1, 2 and 4 GPUs they pass the B200 server flags. The 8 GPU point runs one server
over two nodes. vLLM-Omni uses Ray, and SGLang passes its node flags,
`--encoder-parallel replicate` instead of `auto`, and `SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0`.

The GB200 recipes select 1, 2, 4 or 8 GPUs for Wan2.2-T2V-A14B in BF16 on both engines, with the
arm64 images. With 1, 2 and 4 GPUs they pass the B200 server flags. The 8 GPU point runs one server
over two nodes. vLLM-Omni uses Ray, and SGLang passes its node flags and
`--encoder-parallel replicate` instead of `auto`.

The GB300 recipes select 1, 2, 4 or 8 GPUs for MiniMax-H3 in BF16 on both engines, with the
arm64 images. With 1, 2 and 4 GPUs they pass the B200 server flags. The 8 GPU point runs one server
over two nodes. vLLM-Omni uses Ray, and SGLang passes its node flags,
`--encoder-parallel replicate` instead of `auto`, and `SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0`.

The GB300 recipes select 1, 2, 4 or 8 GPUs for Wan2.2-T2V-A14B in BF16 on both engines, with the
arm64 images. With 1, 2 and 4 GPUs they pass the B200 server flags. The 8 GPU point runs one server
over two nodes. vLLM-Omni uses Ray, and SGLang passes its node flags and
`--encoder-parallel replicate` instead of `auto`.

The VR200 vLLM-Omni recipes install a hash-pinned Arm64 Triton 3.9 wheel
in a temporary server directory before launch. Its LLVM and CUDA 13.4
assembler support Rubin's `sm_107a` target.

Wan uses FlashInfer attention on vLLM-Omni because the default TensorRT-LLM
backend lacks a Rubin kernel for this model.
The [Omni fix](https://github.com/vllm-project/vllm-omni/pull/10856)
packs the value tensor into contiguous memory before calling FlashInfer.
Without that copy, the one- and two-GPU deployments can return striped
frames even when encoding and decoding succeed.

For MiniMax-H3, SGLang selects C1 deployments on 1, 2, 4 and 8 B200, H200 or MI355X GPUs (Ulysses
across all GPUs) and on 2, 4 and 8 H100 or A100 GPUs (TP2, since the model does
not fit one 80 GB GPU), and vLLM-Omni the same B200, H200, H100, A100 and MI355X deployments, all using
`h3-v2.yaml` `release-v2`: 20 distinct measured prompts, a separate warmup, 49 denoising
updates, and 124 frames at 24 fps and 1344×768. A five-second request produces
124/24 seconds of video. Wan2.2-T2V-A14B runs vLLM-Omni on 1, 2, 4 and 8
B200 or B300 GPUs and 2, 4 and 8 H100 or H200 GPUs, and SGLang on 1, 2, 4 and 8
B200 or B300 GPUs, 2, 4 and 8 H200 GPUs, and 4 and 8 H100 GPUs (CFG parallel 1 x Ulysses 1 on one GPU, then
CFG parallel 2 x Ulysses 1, 2 and 4 on 2, 4 and 8 GPUs) using `wan22-v2.yaml` `release-v1`: the
same 20 prompts, seeds and warmup, 40 UniPC steps, and 81 silent frames at 16 fps
and 1280×720.
`wan22-fp8-b200-vllm-omni-video` runs the B200 BF16 recipes with `--quantization fp8`.
`wan22-fp8-b300-vllm-omni-video` runs the B300 BF16 recipes with `--quantization fp8`.
A workload change adds the next `release-v<N>` set, or a new spec file when it changes the
model or a generation parameter (`video-generation/specs/README.md`).
Config presence is not GPU or quality qualification.
Each deployment's image pin is its `*-video` entry in
[`configs/nvidia-master.yaml`](../configs/nvidia-master.yaml) or
[`configs/amd-master.yaml`](../configs/amd-master.yaml).
Actual step execution, media,
and power must be checked in the original run. The YAML workload has no `model.path`
or Python field: the binder derives the pinned model snapshot path from `MODEL`,
`HF_HUB_CACHE`, and the model revision. The service recipe selects the engine executable.
Native power is accepted only when its sampled GPU UUIDs match the server's
`spec.json` and `launch.json` assignment. The bundle's `power.json` records the native
manifest's `source_metric` and `power_scope` as `semantics.sensor` and `semantics.scope`.
AMD deployments can report `gpu_power_usage` and NVIDIA deployments can report
`DCGM_FI_DEV_POWER_USAGE`. Bundling a sidecar that predates these fields leaves them null.
Older sealed bundles used a fixed DCGM label. Use their original power manifest to
identify the sensor. On ROCm the server names each GPU by
its board serial, which is how the AMD power exporter identifies it.
The H100 runner provides an HF hub cache mount, but the pinned H3 snapshot must
be verified there before execution. On the clusters in `HUB_DOWNLOAD_CLUSTERS`
([`models.py`](../infx/launch/drivers/srt/models.py)) the launcher downloads the
snapshot, without the Ref2VA weights, into that cache before it submits. Historical artifacts remain evidence of their
original workloads.

A recipe can bind the server to one address, such as the Docker bridge on a host with a public
address. The node name does not reach that address, so the launcher waits for the server's
startup line in its log and the client waits for `/health`.

A row with `node-count: 2` runs one server over two nodes; `gpus` stays the total and must divide
evenly. Its recipe passes `--num-gpus` as a literal, because `{gpus_per_node}` is one node's share,
and the flags `_node_flags` in [`video.py`](../infx/srt_slurm/video.py) requires: SGLang's
`--nnodes 2 --node-rank {index} --dist-init-addr {pool_ip}:20000`, or vLLM-Omni's
`--distributed-executor-backend ray`. The vLLM-Omni images ship no Ray, so
[`ray-omni.sh`](../benchmarks/single_node/ray-omni.sh) installs a hash-pinned arm64 wheel on each
node, and node 0 starts vLLM-Omni once Ray lists both nodes with all GPUs, or fails after 900 s.
Each node publishes its GPU UUIDs under `video/server/` and waits for the other. Node 0 alone
serves HTTP and writes `spec.json` and `launch.json`, which list every GPU; `launch.json` `nodes`
maps them to hosts. The launcher's probe reads each node's log, and the client then waits for
`/health` before its first request. The aggregate records `is_multinode` and `num_nodes`.

Each video service uses `command: [python3, -m, infx.bench, video, serve]`.
Its `args` select `--model-view snapshot` or `--model-view h3-fl2va`, followed
by `--` and the complete engine executable and flags. TP, Ulysses, offload,
compilation, host, and port are explicit recipe settings. `services[].env`
owns engine environment values, such as vLLM storage and worker settings.
The binder substitutes `{model_path}`, `{model_id}`,
`{model_revision}`, and `{gpus_per_node}` in service args/env, and rejects
model, revision, port, or GPU-count mismatches before submission. Other native
srt-slurm service placeholders retain their existing meaning. For every video
spec, the binder also requires SGLang's `--disable-conditioning-cache`
or vLLM-Omni's `OMNI_DIFFUSION_PROMPT_EMBED_CACHE=0` in the selected recipe.
Each engine accepts only the flags, spelled in full, environment variables and
preambles that `_REVIEWED` in [`video.py`](../infx/srt_slurm/video.py) registers
for it, each flag and switch at most once, and SGLang rows must set
`--performance-mode speed` (H3 rows may use `memory`). `_REVIEWED_MODELS` beside it holds what one model
adds: the flags only its rows may pass, and the vLLM-Omni caches its rows must
turn off. The binder refuses anything else before submission, so a new setting
needs a reviewed change there, and a new model with its own settings needs one row.
`_PRECISION_FLAGS` ties flags to the row's `precision`: a vLLM-Omni `fp8` row must pass
`--quantization fp8` and a `bf16` row may not. SGLang has reviewed only `bf16`.
It forwards every point's image as `VIDEO_CONTAINER_IMAGE`. The video matrix row
refuses an image without a SHA256 digest before any job starts, and the server
records the digest in its launch receipt.
The SGLang work attestation fails when the engine log shows cache-dit running.

The vLLM-Omni work attestation fails when the logged quantization is not the row's
`precision`, or a request's logged steps, guidance, seed, output shape or denoise
progress is not the plan's. `server.declared_only` lists what the log cannot show, such
as the caches and a multi-GPU server's attention backend. When the nightly engine
encodes the clip, only the media check measures its shape.

The launch receipt records the server `env` values after binding. Use `env` only for
nonsecret settings: credential-like names and launcher-owned workload, device,
service-discovery and power variables are rejected before submission. Inherited
credentials are not copied into the receipt. The rendered recipe fingerprint
includes the declared settings.

The Python entrypoint validates the workload and GPU identity, prepares an
explicitly selected model view, records the final command, then starts it.
It adds no engine flags or performance environment defaults. For Wan2.2 on
SGLang it also requires `--flow-shift` and the checkpoint's `boundary_ratio` to
equal the plan, because SGLang reads neither from a request. Wan2.2 requests
carry the spec's `fairness.encoding`, libx264 ultrafast at CRF 18: SGLang's as
`x264_preset: ultrafast` and `output_compression: 63`, vLLM-Omni's as
`extra_params.video_codec_options`. A `wan22.yaml` plan declares no encoding, so
only its SGLang requests set those two fields, to the encoding vLLM-Omni v0.32.0
delivers by default. The SGLang child
checks the assigned UUID order before importing its engine. The previous B200
`frozen-c124` four-clip JSON and YAML artifacts remain readable as historical evidence.
The App shows their four-sample cells in History, below its ten-valid-sample chart
floor.
Each recipe's `readiness.timeout_seconds` sets how long the server may load and
warm up. A two-node server has two separate time budgets: `readiness.timeout_seconds`
until every node's log reports a started server, then 1800 s in the client until
`/health` answers.

The shared [`configs/srt-recipes/video.yaml`](../configs/srt-recipes/video.yaml)
block runs `python3 -m infx.bench video client` as the custom benchmark for every
recipe. It resolves the native service IP and measurement-window directory at
runtime, preserving per-concurrency outputs and native power windows. Its request
timeout and environment are supplied by that block. The block also holds the
`video-server` service every recipe starts: its command, node pool, readiness probe,
port, and offline-mode environment. A recipe's `video-server` entry merges over it,
so a recipe lists only its `args`, its own `env`, and `readiness.timeout_seconds`.
`_RECIPE_KEYS` in [`video.py`](../infx/srt_slurm/video.py) lists every key a recipe may set;
the binder refuses any other key, and any service but `video-server`, and names it.

`perf-changelog.yaml` → `infx.matrix.plan` → `run-sweep.yml` →
`benchmark-tmpl.yml` → `infx.launch` → native srt-slurm service/client → result bundle.
A video canary runs one complete deployment and is removed from the remaining
matrix. `full-sweep-fail-fast` retains the repository's matrix-scoped fail-fast.
Video's scheduler allocation and workflow timeout, including preparation and
cleanup, are set in
[`benchmark-tmpl.yml`](../../.github/workflows/benchmark-tmpl.yml); the caller's
video limit overrides cluster profile defaults. The allocation is 300 minutes,
420 minutes on `rtx6000pro-cw`, and 720 minutes on `rtx5090-exo8` (1,440 for Wan2.2 on one GPU);
the job timeout adds 15 minutes.
Each request may take 900 seconds, or the cluster's `slurm.srt-slurm.video-request-seconds` (3,600 on
`rtx5090-exo8`). No automatic retry is added.

Artifact names are `h3-results-<run>-<attempt>-<recipe-fingerprint>`; the full
fingerprint separates hardware, engines and deployments. `manifest.artifact_name`
and `ci.artifact_name` preserve the exact name. `manifest.git_commit` is the executed
checkout; `manifest.ci.head_sha` is the PR head and can differ from that checkout.
The selected `plan_sha256` and `engine.name/revision` come from per-cell run records.
Every job also retains its bound plan and engine identity before startup; failed
startup bundles retain that declaration and cannot pass qualification.
Power producer/exporter provenance is copied before the bundle is hashed.

A failed bundle's `serving-smoke.json` and `ci.json` carry `failure`: a `class` and the
`evidence` line it was read from. The classes are `not-submitted`, `out-of-memory`,
`infrastructure`, `engine-start-failed`, `engine-start-timeout`, `request-timeout`,
`request-failed`, `invalid-media` and `unknown`. `_failure` in
[`srt_bundle.py`](../../video-generation/evaluator/srt_bundle.py) holds the evidence each
class needs; a failure with none of it is `unknown`.

A video scenario lists the GPU counts it deliberately leaves out under `not-run`, each with a
`reason` (`exceeds-gpu-memory`, `exceeds-request-time-limit` or `unsupported-by-engine`) and a
`note`. A listed count cannot also be in `search-space`. The plan copies them to
`video_not_run`, which the sweep manifest retains, and Merge Ingest copies the merge commit's
to `not_run` in the publication selection. They are not matrix rows: they schedule nothing
and change no recipe fingerprint.

The `video-sweep-manifest` artifact retains the complete selected matrix for the
current attempt and is replaced on rerun; earlier result bundles remain immutable.
Only full video sweeps upload this reuse marker. PR
validation and merge ingestion require every selected deployment and concurrency
from each deployment's newest bundle up to the trusted run attempt, consistent CI identity, valid native power, the
frozen plan’s full measured request population and matching media/file hashes. This checks retained evidence; it does not
rerun media decoding or establish perceptual quality, comparison sample sufficiency,
or production acceptance. Old unsuffixed bundles remain readable by the App but
do not qualify this new native reuse path. Video append-only sweeps are unsupported;
use the regular sweep so one server's complete workload stays together.

Merge Ingest also requires the merge commit's planned video rows to be the manifest's
rows: the two sets of `recipe-fingerprint` values must be equal. A row added, dropped,
or changed after the sweep, through its recipe, its config row or a shared block, fails
the run before anything is published, as does a planned row without a fingerprint.
Sweep the final commit and `/use` that run before merging.

Run Sweep's `video-reuse-check` job runs the same validation before merge. On each push
to a same-repository PR with an accepted `/use`, it plans the PR merge ref and validates
the pinned run against it, so a video row changed after the sweep fails on the PR.
`merge_with_reuse` waits for it. A merge with no push after `/use`, and a fork PR, are
checked only by Merge Ingest. To clear a failure, remove and re-add the primary sweep
label to sweep the current head, then `/use` the new run.

Merge Ingest also requires the pinned attempt after downloading the bundles, so a bundle
a re-run uploads after the merge is never published.

After authorized reuse and merge, Merge Ingest uploads `video-publication-selection.json`
as the `video-publication-selection` artifact. Its version 1 payload records
`source_run_id`, `source_run_attempt`, `source_head_sha`, and for each deployment the
selected artifact name and the SHA-256 of its raw `manifest.json` and of its `SHA256SUMS`,
which lists every other file in the bundle. Deployments
that succeeded in an earlier attempt keep that attempt's bundle unless superseded.
The `publish-video-results` dispatch gives the App `source_run_id`, `merge_run_id`,
and `selection_artifact_id`. An artifact cannot change after upload, so the App checks
only that the selection artifact belongs to this Merge Ingest run on `main`, then
publishes the bundles it names. Mixed runs
separately retain their existing LLM/AgentX ingest event.
Verify the downstream publication and playback before claiming delivery. The
trusted main-branch `/use` handler must support video artifacts before accepting
the first native video reuse request; a PR-local checker cannot bypass that gate.

## Contribute a video deployment

To add or change a deployment, follow the
[H3 submission guide](../../video-generation/SUBMITTING.md).

### Render a deployment locally

Render locally from `inferencex-e2e/`, using the repository's pinned srt-slurm
submodule and locked dependencies. This writes files only and submits no job:

```bash
recipe_output=$(mktemp -d)
uv run --locked --extra recipes infx generate \
  --config-key h3-bf16-h100-sglang-video --output-dir "$recipe_output"
uv run --locked --all-extras --group test python -m infx.matrix.changed \
  --base origin/main --json
```

Inspect `manifest.json` and its generated YAML for the selected config, image,
model, GPU count, full command, environment and client concurrency. The recipe
fingerprint binds the matrix row and rendered recipe; a successful render
proves schema/binding, not model execution. Run the focused binder, entrypoint,
matrix and result tests for changed behavior.
