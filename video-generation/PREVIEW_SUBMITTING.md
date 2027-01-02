# Submit a VideoGenX vendor preview

A vendor preview is a result a hardware vendor measures on its own systems, the way Huawei
submitted Ascend 950PR. It shows on `/vgx` as a labeled Preview point next to official results of
the same frozen workload. It never enters official History, never gets a `/use` comment and never
replaces a sweep. An official result follows [SUBMITTING.md](SUBMITTING.md) instead.

| Step | Owner |
| --- | --- |
| [1. Run the frozen workload](#1-run-the-frozen-workload) | Vendor |
| [2. Assemble the bundle](#2-assemble-the-bundle) | Vendor |
| [3. Check the bundle](#3-check-the-bundle) | Vendor, then a maintainer |
| [4. Hand it in](#4-hand-it-in) | Vendor |
| [5. Import and review](#5-import-and-review) | A maintainer opens an InferenceX-app PR |
| [6. Display](#6-display) | An InferenceX core member approves the app PR; the maintainer posts the production link and screenshot |

## 1. Run the frozen workload

Run `evaluator/runner.py` against your engine once per chip count, at concurrency 1, on a released
set from [`specs/`](specs/README.md): `h3-v2.yaml/release-v2` for MiniMax-H3 or
`wan22-v2.yaml/release-v1` for Wan2.2. Do not shorten the set. A plan with other repetition or
warmup counts has another hash and fails the check.

- Set `runtime_revision` to the engine's 40-character commit in a public repository.
- Set `hardware_label` to `<hardware name> x<chip count> / <PRECISION>`, for example
  `Ascend 950PR x8 / BF16`.
- Every measured clip must be valid and keep its decoded `media.video.duration_seconds`, which
  the dashboard's video-seconds-per-hour axis uses. A run whose `status` is not `complete` cannot
  be a preview.
- Keep the engine free of step caching, quantization, LoRA and sparse attention, as an official
  run is.

## 2. Assemble the bundle

Put the run documents in one directory named by the bundle ID,
`<vendor>-<hardware>-<yyyymmdd>`:

```text
huawei-ascend950pr-20261213/
  manifest.json
  1/run.json
  1/server_command.txt
  2/run.json
  2/server_command.txt
  ...
```

Copy each `run.json` exactly as the runner wrote it. Next to it, `server_command.txt` holds the
complete engine launch command that served that chip count, with every flag and environment
variable, as UTF-8 text. Every file in the directory must be listed in
the manifest, and no file may be a link.

| Field | Value |
| --- | --- |
| `schema_version` | `1` |
| `preview` | `true` |
| `id` | the directory name |
| `vendor` | the submitting organization |
| `hardware.sku` | the InferenceX hardware key, such as `ascend950pr` |
| `hardware.interconnect` | the chip-to-chip link, such as `UB` or `NVLink` |
| `precision` | lowercase model precision, such as `bf16` |
| `engine.name`, `engine.repo`, `engine.revision` | engine name, public `https://` repository, 40-character commit |
| `model.id`, `model.revision` | checkpoint and its 40-character revision, as the plan records them |
| `workload.id` | `<spec file>/<release set>` |
| `workload.frozen_spec_sha256` | that set's `plan_sha256`, which `python specs/video_spec.py specs/<spec file>` prints (not its `spec_sha256`) |
| `runs[]` | `chip_count`, `run_json` (`<chip_count>/run.json`), `run_json_sha256`, `server_command` (`<chip_count>/server_command.txt`) and `server_command_sha256`, each hash over the file bytes |
| `evidence[]` | optional extra files (`path`, `sha256`), such as device inventory output |
| `contact` | a GitHub handle or team name, never an email address |
| `submitted_at` | ISO 8601 with a UTC offset |

[`previews/manifest-rules.json`](previews/manifest-rules.json) holds these rules as data, with the
known workload hashes and the conformance cases. `preview-check` and the app importer both read
it, so a change to the rules lands in that one file.

[`previews/example-h100-20261213/`](previews/example-h100-20261213/) is a complete SYNTHETIC
bundle. Its numbers are invented and it is not a submission.

## 3. Check the bundle

From `video-generation`:

```bash
uv run --no-project --python 3.12 --with 'pyyaml>=6,<7' \
  python -m evaluator.cli preview-check path/to/huawei-ascend950pr-20261213
```

The command prints a JSON report and exits 0 when `status` is `valid`. It checks:

- the manifest has exactly the fields above, with well-formed values (the importer also checks
  `hardware.sku` against the InferenceX hardware registry);
- each run file and server command exists, is listed once and matches its hash, and the command is
  nonempty;
- each run's recorded plan hashes to its `plan_sha256` and equals the named released set;
- each run is `complete`, closed loop at concurrency 1, measured from submit to downloaded media,
  with every scheduled measured clip valid, timed and carrying its decoded duration;
- each `hardware_label` names its chip count and the manifest's precision;
- each run's engine and model revisions equal the manifest's;
- every evidence file matches its hash, and no file is unlisted.

`private_fields` lists values the dashboard never shows: the endpoint host, internal hosts and IP
addresses in any URL, local absolute paths, provider job IDs and free-text request errors. They do not fail the check, but they are why the raw
bundle stays out of public repositories.

The check is separate from official CI. It runs no sweep and does not make a result reusable.

## 4. Hand it in

Send the bundle privately to SemiAnalysis, as a zip in the shared vendor channel or folder. Do not
open a public PR that contains raw run documents. Tell us the bundle ID and the `preview-check`
output.

## 5. Import and review

A maintainer reruns `preview-check`, then imports the bundle from InferenceX-app:

```bash
cd packages/app
bun run vgx:preview path/to/huawei-ascend950pr-20261213
```

The importer re-hashes the same files and writes only the fields History uses, without hosts,
paths or contact. Its output goes into an InferenceX-app PR with `/vgx` screenshots for review.

## 6. Display

After an InferenceX owner approves and merges the app PR, `/vgx` shows the points labeled Preview.
They appear only while official History holds an approved result of the same workload, and they
stay out of History, its CSV and every official comparison.

Publishing needs an InferenceX core member's approval, recorded on the registry entry. Once the
app deploys, the maintainer posts the production link,
[inferencex.semianalysis.com/vgx](https://inferencex.semianalysis.com/vgx), with a screenshot of
the ingested Preview points in the request thread. If the points are not in production, report the
ingest as blocked and name the failing step.
