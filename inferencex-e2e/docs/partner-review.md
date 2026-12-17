# Check your first AgentX submission

InferenceX compares how fast computers answer requests to an AI model. A model is a program with learned numbers called **weights**. Using those weights to generate an answer is **inference**. AgentX sends recorded coding tasks to a running model and measures its responses.

Start with the practice run. It uses invented data and needs no model, GPU (graphics processing unit) or paid service. You will make a graph, find a wrong model version and check a release. The checker reads local files. It does not start a model or send anything to InferenceX.

## Practice on your computer

### 1. Get the checker

Use Terminal on macOS or a Bash terminal on Linux. You need [Git](https://git-scm.com/downloads) to copy the project and [uv](https://docs.astral.sh/uv/getting-started/installation/) to run Python. Install them first if either version command fails. Use the same terminal for all steps.

```bash
git --version
uv --version
```

**Check:** Each line prints a version number. You need internet access for the first download.

If you already have this version of InferenceX, open its `inferencex-e2e` folder. Otherwise, run these commands in a new working folder. They download the version under review in [PR #5708](https://github.com/SemiAnalysisAI/InferenceX/pull/5708). A PR, or pull request, is a proposed change to a project.

```bash
git clone --depth 1 https://github.com/SemiAnalysisAI/InferenceX.git agentx-review
cd agentx-review
git fetch --depth 1 origin refs/pull/5708/head
git switch --detach FETCH_HEAD
cd inferencex-e2e
uv run --locked python -m infx.partner --help
```

**Check:** Look for `--policy`, `--output` and `directory`. The first run can download Python and packages. A detached checkout is expected. It means you are reading a specific version without editing a branch.

### 2. Make two practice measurements

A **request** is one task sent to the model. **Concurrency** is the number of requests the client tries to keep active at once. One measurement at a given setting is a **point**. A **sweep** repeats the test at several settings. This example simulates one request at a time (`c1`) and two at a time (`c2`).

```bash
uv run --locked python docs/partner_example.py
head -n 6 practice/submission/c1/server.log
```

**Check:** You should see this message and these first six log lines. A log is a record of events during a run.

```text
Created practice/submission with 2 fictional points. Do not submit these files.
INFX_EVIDENCE weights=demo/model@12345678
INFX_EVIDENCE hardware=example-gpu
INFX_EVIDENCE gpus=1
INFX_EVIDENCE concurrency=1
INFX_EVIDENCE harness=1.0.14
INFX_EVIDENCE router_dtype=fp32
```

### 3. Check the files

The **policy** contains what the reviewer expects. The **submission** contains what the operator measured. The checker compares them and puts its findings in a new folder. `--locked` uses the project’s recorded package versions.

```bash
uv run --locked python -m infx.partner practice/submission --policy practice/policy.json --output practice/review
echo "Exit code: $?"
ls practice/review
```

**Check:** Expect `Exit code: 0` and two files, `curve.svg` and `report.json`. The checker normally prints nothing on success. Open `curve.svg` in a browser. Open `report.json` in a text editor. JSON stores labeled values as text. SVG is a picture format.

### 4. Read the graph

A **token** is a piece of text. **Throughput** counts input and output tokens processed per second per GPU. The vertical axis shows throughput. The number next to each dot identifies its concurrency.

- **Left graph:** Interactivity measures the rate at which one user receives output tokens. Higher is faster. The checker uses the reciprocal of the 90th percentile time between tokens. The 90th percentile (P90) is the value at or below which about 90% of observations fall.
- **Right graph:** End-to-end latency (E2EL) is the time in seconds from a request to the completed answer. Lower is faster. It includes the initial wait, called time to first token (TTFT).

```bash
uv run --locked python -c 'import json; print([(p["conc"], p["tput_per_gpu"], p["p90_e2el"]) for p in json.load(open("practice/review/report.json"))["curve"]])'
```

**Check:** Expect `[(1, 150.0, 1.0), (2, 200.0, 1.5)]`. At concurrency 2 the computer processes more tokens per second, but each answer takes longer. These numbers describe the practice files only.

### 5. Find a wrong model version

Only do this in the practice folder. Make a copy and add a contradictory record to its log. Do not change a real run.

```bash
cp -R practice/submission practice/conflict
printf 'INFX_EVIDENCE weights=demo/model@87654321\n' >> practice/conflict/c1/server.log
uv run --locked python -m infx.partner practice/conflict --policy practice/policy.json --output practice/recheck
echo "Exit code: $?"
uv run --locked python -c 'import json; print([r["evidence"] for r in json.load(open("practice/recheck/report.json"))["checks"] if r["status"] != "PASS"])'
```

**Check:** Expect exit code `1` and `practice/conflict/c1/server.log:1: conflicting value at line 11`. The checker excludes point 1. The graph can still contain point 2, so a graph alone does not mean the submission passed.

### 6. Check the published build

A **build** is the exact software that ran. On release day, the reviewer compares the published build with the one used in the test. The example supplies a matching fictional build.

```bash
uv run --locked python -m infx.partner practice/submission --policy practice/policy.json --released-build practice/release.json --output practice/day-0
echo "Exit code: $?"
grep release_checked practice/day-0/report.json
```

**Check:** Expect `0` and `"release_checked": true`. The second value means a comparison ran. Always check the exit code for the outcome.

## Prepare a real submission

**Who does what?** The reviewer sets the rules. The operator runs the model on the partner’s computers. If you only collect files, ask those people for the items below. Never substitute the practice files for a measurement.

### 1. Get the approved policy

Ask the reviewer for `policy.json`, the exact test command and the list of points. Ask which private location to use for delivery. Store the files outside the Git checkout. The commands below assume a private folder called `agentx-private` under your home directory. Keep running commands from `inferencex-e2e`.

```bash
WORK="$HOME/agentx-private"
mkdir -m 700 "$WORK"
```

Put the policy in that folder. The reviewer can use `practice/policy.json` as a format example. Read the real policy with:

```bash
uv run --locked python -m json.tool "$WORK/policy.json"
```

**Check:** The output names the intended model and hardware. Confirm each field below with the reviewer before you spend GPU time.

| Field | Where to get the value |
|---|---|
| `source`, `model`, `hardware` | The reviewer supplies a fixed version of the [model rules](MODELS.md) or an approved private policy, the model name and the GPU type. Use one GPU type and build per submission. |
| `points` | One entry per concurrency. `gpus` is the number of GPUs serving that point. A **recipe** is the final set of instructions used to start the server. `recipe_digest` identifies its exact bytes, including spaces and newlines. |
| `build.image_digest` | A container image packages the software. A **digest** is its content fingerprint. Use the platform-specific `sha256:` value from the deployed image. A tag such as `latest` can move. |
| `build.engine_commit` | The engine runs the model. Use its full 40-character source revision, also called a Git commit. Use the engine’s build record, not the InferenceX repository version. |
| `build.files` | For each changed file or file supplied from the host, map its path inside the container to its SHA-256 fingerprint. Use `{}` only if there are none. |
| `weights` | A **checkpoint** is a saved set of weights. Use `organization/model@revision` with a fixed hexadecimal revision, preferably the full commit. Alternatively, use the SHA-256 fingerprint of the loaded safetensors file, a file that stores weights. |
| `precision` | Precision identifies the number format used in a calculation. For example, FP32 uses 32 bits. The reviewer lists the required settings. `router_dtype` names the number format of the component that selects model experts. Include applicable key/value (KV) cache settings. This cache stores earlier calculations for reuse. |
| `harness`, `error_limit` | The harness is the test client. Pin its version. The maximum error fraction is a decimal, so `0.1` means 10%. The [version table](../infx/partner/harness.py) flags changes that need review. |
| `speculative` | Set this to `true` only if the engine proposes draft tokens and then verifies them. This technique is called speculative decoding. |

### 2. Collect one point before the full sweep

Ask the operator to start the model with the approved recipe. Use [the standalone AgentX instructions](agentx-standalone.md#run) for the client. The operator must enable server measurements and preserve the complete startup log. Use the approved dataset, duration and warmup settings. Warmup requests prepare the system before measurement.

For each concurrency, restart the server and use a new output folder. Keep each attempt separate. Ask for the following files in `$WORK`. This example has two points and uses speculative decoding. A run without speculation omits the four files marked with an asterisk.

```text
agentx-private/
  policy.json
  submission/
    eval.json
    al_command.txt       *
    al_output.txt        *
    metrics_before.txt   *
    metrics_after.txt    *
    c1/
      recipe.yaml
      runtime.json
      server.log
      benchmark_command.txt
      aiperf.log
      aiperf_artifacts/
        profile_export.jsonl
        profile_export_aiperf.json
        server_metrics_export.json
    c2/
      recipe.yaml
      runtime.json
      server.log
      benchmark_command.txt
      aiperf.log
      aiperf_artifacts/
        profile_export.jsonl
        profile_export_aiperf.json
        server_metrics_export.json
```

- **Correctness:** `eval.json` contains results from the test of answer quality. For speculation, acceptance length (AL) measures how many tokens a verification step accepts under the model’s counting rule. Run a separate test with artificial acceptance disabled. Save the command, output and server counters before and after. The checker tests for these files. The reviewer checks the numbers.
- **Server:** `recipe.yaml` is the exact configuration used. YAML stores settings as text. `runtime.json` records the actual build and harness. `server.log` records the effective settings. Keep the original worker logs too.
- **Client:** `benchmark_command.txt` contains the test command without secrets. `aiperf.log` records what the measurement tool did. `profile_export.jsonl` has one JSON record per line. `profile_export_aiperf.json` contains totals. The server measurements can use `server_metrics_export.csv` instead of JSON. CSV stores rows of comma-separated values.

```bash
find "$WORK/submission" -type f | sort
```

**Check:** Compare the list with the tree above. Replace `c1` and `c2` with your actual concurrency folders. Do not use shortcuts to other files or folders.

### 3. Check what actually ran

The operator must collect the observed values at startup. An ordinary server might not print them. Ask the operator to verify the log format before the full sweep. Do not copy the policy into a log or add missing records to an old run.

`runtime.json` has two fields: `build`, with the same structure as the policy, and `harness`, with the observed version. To see a complete example and all the expected log lines:

```bash
cat practice/submission/c1/runtime.json
cat practice/submission/c1/server.log
```

**Check:** Each required value occupies its own line. The checker accepts `INFX_EVIDENCE key=value`, `key=value` and `key: value`. It also expects a line for each precision field. A timestamp or other prefix prevents a match. Do not remove it from the original log. Get the operator’s help.

SHA-256 computes a fingerprint from a file’s contents. To check the recipe and the list of changed files for the first point, run:

```bash
uv run --locked python - "$WORK/submission/c1" <<'PY'
import hashlib, json, pathlib, sys
point = pathlib.Path(sys.argv[1])
files = json.loads((point / "runtime.json").read_text())["build"]["files"]
print("recipe_digest=sha256:" + hashlib.sha256((point / "recipe.yaml").read_bytes()).hexdigest())
encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
print("files_digest=sha256:" + hashlib.sha256(encoded).hexdigest())
PY
```

**Check:** Compare both outputs to the corresponding startup records. Repeat for each point. For weights split across files, agree on one path-to-fingerprint map with the reviewer. Hash that map using the same sorted JSON convention. A matching list cannot prove that no file was omitted.

### 4. Check the real files and send the result

```bash
uv run --locked python -m infx.partner "$WORK/submission" --policy "$WORK/policy.json" --output "$WORK/review-1"
echo "Exit code: $?"
```

**Check:** Read the exit code before you continue. Keep the policy, report and raw files together. Use the private delivery location approved by the reviewer. Do not send passwords, tokens, model files or private logs to a public PR. The checker never uploads files.

| Result | What to do |
|---|---|
| `0` | The supplied evidence passes the automated checks. Ask the reviewer to check the evaluation, acceptance length, power data and actual engine calculations. |
| `1` | Open `report.json`. Find `WARN` or `FAIL`. Send the operator the point name, field and file location. Keep the original folder. Use a new output name such as `review-2` after correction. |
| `2` | Check the policy field named in the error, input paths and permissions. Use an output folder that does not exist yet. |

### 5. Compare the real release

Ask the reviewer for `$WORK/release.json` from the published software. It must contain the image digest, engine commit and changed files directly, without a surrounding `build` key. The checker does not fetch the image.

```bash
uv run --locked python -m infx.partner "$WORK/submission" --policy "$WORK/policy.json" --released-build "$WORK/release.json" --output "$WORK/day-0"
echo "Exit code: $?"
```

**Check:** Require exit code `0` and `release_checked` set to `true`. Stop if any released file or digest differs. After release approval, use the [recipe PR process](../../CONTRIBUTING.md#pr-review-flow) for each GPU type. A local report is not an official result.

## Troubleshooting

| Symptom | Action |
|---|---|
| `uv: command not found` | Install uv from the link in step 1 and reopen the terminal. |
| `No module named infx.partner` | Check that `pwd` ends in `inferencex-e2e`. Check that `ls infx/partner` shows `__main__.py`. |
| `FileExistsError` | Keep the old results. Choose a new output directory. For another practice run, rename the existing `practice` directory first. |
| `server.log:0` | Line zero means no matching record. Ask for startup evidence. A model name or screenshot cannot identify the weights. |
| Conflicting lines | Compare the indicated records. Check for multiple attempts or different worker settings. Never delete a conflicting line to get a pass. |
| No graph | No point passed all its checks. Inspect the profile, request totals, times and server measurements. |
| Harness warning | Ask the reviewer to compare versions or repeat with the specified version. Do not rename a version in the log. |
| Release mismatch | Check the platform, image digest, engine revision and changed files. Request a new run if the release differs. |

## Frequently asked questions

**Can I use this without running a model?** Yes. The practice exercise runs on a laptop. For a real submission, you need the operator’s original files.

**Can I use an old run?** Only if it contains the required evidence. If it does not, the reviewer must decide whether additional records or a rerun are necessary.

**Can I use a public fork?** A fork is your own copy on GitHub. You can use a public fork for public code. Keep private submissions outside the checkout. The checker does not require a fork or GitHub Actions.

**Does a pass prove the claimed precision?** No. Matching logs show agreement between supplied records. The reviewer must inspect the engine source and [draft precision rules](../../CONTRIBUTING.md#draft-model-precision). A separate review determines whether results can appear on the dashboard.
