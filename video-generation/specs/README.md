# Video workload specs

`h3.yaml` defines the MiniMax-H3 text-to-video-and-audio workload that SGLang and vLLM-Omni both run.
`video_spec.py` loads and validates it, then builds the plan object that `evaluator/runner.py` (#4658) executes and hashes.
`h3-vllm-omni-serving.md` records the pinned vLLM-Omni image, server command, parallelism and attention backend that served this workload on 2x H100.

`h3-v2.yaml` is a separate proposed 5-second H3 workload. Its `release-v1` set contains 20 distinct measured prompts with fixed seeds and a disjoint warmup prompt. The expected delivered clip is 124 frames at 24 fps (124/24 seconds), 1344×768, with 32 kHz stereo audio. The request uses 49 denoising updates; the frozen schedule identity records 50 sigma points and video/audio shifts 12/3.
Its `release-v2` set keeps those values with 20 long production-style prompts, one fixed seed each, and a disjoint warmup prompt; `wan22-v2.yaml` `release-v1` uses the same prompts, seeds and warmup.

`wan22.yaml` defines the silent Wan2.2-T2V-A14B text-to-video workload: 832×480, 81 frames at 16 fps, 40 steps, guidance 4.0 for the high-noise expert and 3.0 for the low-noise expert, boundary 0.875, flow shift 12 and an empty negative prompt. vLLM-Omni takes every control per request. SGLang does not read the flow shift or the boundary from a request, so its server refuses to start unless `--flow-shift` and the checkpoint's `model_index.json` `boundary_ratio` equal the spec. SGLang's requests also set `x264_preset: ultrafast` and `output_compression: 63` (CRF 18), the libx264 encoding vLLM-Omni v0.32.0 delivers by default, because SGLang's own default is `fast` at CRF 25. `release-v1` crosses four prompts with five seeds (one warmup); `smoke` runs the first case with the same controls.

`wan22-v2.yaml` is the schema version 2 Wan2.2 workload at Wan2.2's official 720P size, 1280×720, with `wan22.yaml`'s other generation values.
Its `release-v1` set holds the prompts, seeds and warmup of `h3-v2.yaml` `release-v2`; no case requires sound.
Its encoding contract is libx264 ultrafast/CRF 18/yuv420p without audio: SGLang requests it as `x264_preset: ultrafast` and `output_compression: 63`, vLLM-Omni as `extra_params.video_codec_options`.

A released set never changes (`../STANDARD.md` rule 1).
A set's plan holds the file's `model` and `generation` blocks, and its `fairness` block in schema version 2, so editing one of them changes every set in that file.
A release that changes only prompts, seeds or run counts adds the next `release-v<N>` set to the same file.
A release that changes the model revision, the denoising steps, the resolution or any other `generation` or `fairness` value adds a new spec file whose first set is `release-v1`.
`h3-v2.yaml` has that shape: the model of `h3.yaml` with another duration, frame count and step count.
So does `wan22-v2.yaml`: the model of `wan22.yaml` at another resolution.
`released_sets.py` compares each released set with the first commit that held it, over the history of `main` since its `RULE_START`.

`h3.yaml` and `wan22.yaml` use schema version 1; `h3-v2.yaml` and `wan22-v2.yaml` use schema version 2.
Version 2 adds a `warmup_case` to every set and a `fairness` block that seals the schedule, the requested libx264 ultrafast/CRF 18/yuv420p encoding (plus AAC when the model generates audio), the disabled cross-request conditioning cache, and, for a model with reference clips, the official Diffusers source, model and RNG candidate.
The loader enforces the version 2 policy once: 20 measured cases with distinct prompt text, one warmup run on a disjoint prompt, a schedule that matches the request, and audio fields in the schedule and encoding exactly when `generation` declares audio, matching it.
Those pins identify a proposed reference producer; they do not assert that a reference was generated, that encoder settings were observed, or that cross-engine quality passed.

A version 2 plan carries `schema_version: 2` and `fairness`; a version 1 plan omits `schema_version`, so its recorded hash still holds.
Code that needs the version calls `schema_version(plan)` instead of testing which keys a plan has.

## What the YAML records

- `model` names the checkpoint and its 40-character revision.
- `generation` holds the request and clip values.
  For H3, SGLang rejects caller-set fps and frame counts and derives them from its `target`; only vLLM-Omni receives fps, frame count, width, and height.
  The runner checks the clip's duration against `frame_count / fps` (107 / 24 = 4.458 s), not `duration_seconds`.
- `prompts` defines each prompt once with its motion and sound requirements.
  Each entry in `sets` lists cases that pair a prompt with a seed; no two cases repeat both prompt text and seed.
- `reference` (version 1 only) records the SGLang run on #2916 whose plan hash `frozen-c124` reproduces.
- `workload_size` (`h3-v2.yaml`, `wan22.yaml` and `wan22-v2.yaml` declare it) holds what `generation` cannot give: latent frames, audio latent tokens, guidance branches and the DiT's model constants.
  `workload_size(spec)` computes one clip's latent tokens (latent frames × width × height ÷ `latent_patch_pixels`², plus audio tokens), DiT forward passes (denoising steps × guidance branches) and estimated DiT FLOPs (per pass, 2 × tokens × `dit_weights_per_token` + 4 × tokens² × `attention_width` × `layers`).
  A launch computes the size before startup and fails for a spec without the key; the bundle manifest carries it beside `workload_plan`.

## Hash contract

`canonical_json_bytes` serializes with sorted keys, compact separators, UTF-8, and no NaN.
Both hashes below and the runner's recorded `plan_sha256` are SHA-256 over those bytes.

- `plan_sha256(plan_for(spec, set_id))` equals the `plan_sha256` that the runner records for the same plan.
  The `frozen-c124` set reproduces the `h3-serving-2gpu-c124-v1` plan that the reference run recorded, whose hash is `8d51a472caa7db0f5d4c33adec1e9c9f852e7144cf25356085802edaf7d80d68`; `test_video_spec.py` asserts it.
- `spec_sha256(spec)` covers the model, the generation values, and each set's resolved cases and counts.
- For schema version 2 specs, both hashes also cover `warmup_case` and `fairness`, and the plan hash covers `schema_version`.
- `reference`, `workload_size`, YAML key order, comments, and formatting are outside both hashes.
  Neither hash includes GPU UUIDs, job IDs, ports, or hosts.
- `plan_for(spec, set_id, repetitions=..., warmup_runs=...)` overrides the counts.
  If either count differs from the set's own, the plan ID gains a `-r<repetitions>-w<warmup_runs>` suffix, so a shortened run never shares an ID or a hash with the full one.

## Run the tests and print the hashes

From the repository root:

```bash
uv run --no-project --python 3.12 --with 'pyyaml>=6,<7' --with 'pytest==9.2.0' python -m pytest video-generation/tests/test_video_spec.py -q
uv run --no-project --python 3.12 --with 'pyyaml>=6,<7' python video-generation/specs/video_spec.py
```

The second command prints `spec_sha256` and each set's `plan_id` and `plan_sha256` as JSON.
To hash another spec file, pass its path as the argument.

## Workload size

Rule 19 of the [VideoGenX Standard](../README.md#videogenx-standard-v01) states each workload's size per clip.

- Latent tokens count the tokens in the DiT self-attention sequence, including audio the model generates jointly.
  Prompt text tokens vary by prompt and are left out.
- DiT forward passes are denoising steps × guidance branches.
- Estimated DiT FLOPs per forward pass are 2 × tokens × the DiT weights applied to every token, plus 4 × tokens² × attention width (heads × head dimension) × layers.
  The clip total multiplies by the forward passes.

| | `h3-v2.yaml` | `wan22.yaml` |
| --- | --- | --- |
| Frames to latent frames | 124 to 37 | 81 to 21 |
| Latent tokens | 37,710 (37,296 video, 414 audio) | 32,760 |
| DiT forward passes | 49 | 80 |
| Estimated DiT FLOPs per clip | 1.71e17 | 1.33e17 |

Full attention grows with the square of the token count, and tokens per clip depend on each model's VAE and patch size.
That is why two clips of nearly the same length differ in compute: H3 needs about 1.29× the DiT compute of Wan2.2 per clip.
