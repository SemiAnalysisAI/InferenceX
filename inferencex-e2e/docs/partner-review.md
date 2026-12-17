# Check an offline AgentX submission

Run this check on a private, read-only snapshot before submitting a curve. It reads local files and writes a new review directory. It never posts results, updates a database or executes a partner recipe.

From `inferencex-e2e/`:

```bash
uv run --locked python -m infx.partner ./submission --policy ./policy.json --output ./review-1
```

Exit 0 means the supplied records agree with the checks below. Exit 1 means an unresolved warning or failure. Exit 2 means an invalid policy, invalid release input or I/O problem. Read `report.json` for per-point findings and SHA-256 receipts. `curve.svg` shows only points that pass the point checks. Missing points or failed global checks still block review. Keep both files private.

## Freeze the recipe and release plan

The reviewer prepares a separate policy before launch. Use one build and one SKU per submission. Bind each point to the SHA-256 of the exact rendered recipe after reviewing its arguments, topology, environment and mounts. Record the intended release build, including the digest for the actual image platform, full engine commit and every patched or mounted code file by destination path. Use an empty map only when there are no overrides.

Example policy (illustrative hashes, not a model approval):

```json
{
  "source": "model-policy@1234567",
  "model": "example-model",
  "hardware": "b200",
  "build": {
    "image_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "engine_commit": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    "files": {}
  },
  "weights": "org/model@12345678",
  "precision": {"router_dtype": "fp32", "draft_kv_dtype": "bf16"},
  "harness": "1.0.14",
  "error_limit": 0.1,
  "speculative": true,
  "points": [{"concurrency": 1, "gpus": 8, "recipe_digest": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"}]
}
```

Use an immutable checkpoint revision (prefer the full commit) or a SHA-256 of the safetensors file. For sharded weights agree on one ordered path-to-digest manifest and hash its canonical JSON. Record the exact approved source revision from [MODELS.md](MODELS.md) or a separately authorized model policy. Include every applicable precision field, including the draft and cache, in the precision map. A reported dtype cannot establish arithmetic inside a fused kernel. Check the pinned source and the [draft policy](../../CONTRIBUTING.md#draft-model-precision) separately.

## Required files

```text
submission/
  eval.json
  al_command.txt       # speculative runs only
  al_output.txt        # speculative runs only
  metrics_before.txt   # speculative runs only
  metrics_after.txt    # speculative runs only
  c1/                  # repeat for each configured concurrency
    recipe.yaml
    runtime.json
    server.log
    benchmark_command.txt
    aiperf.log
    aiperf_artifacts/
      profile_export.jsonl
      profile_export_aiperf.json
      server_metrics_export.json   # or server_metrics_export.csv
```

Keep one attempt per directory tree. Preserve the [original client outputs](agentx-standalone.md), server startup through shutdown, worker logs, evaluation details and full commands without secrets. For speculation, capture the separate real-acceptance run with simulation disabled. The CLI checks presence of the evaluation and acceptance files. A reviewer must still verify their content, counter deltas, dataset, synthetic performance settings, power requirements and eval thresholds.

Collect `runtime.json` from the running deployment, with keys `build` (same shape as above) and `harness` (actual client release). Never copy values from the policy into a log. Have the launcher capture these whole-line records from the observed startup state in `server.log`:

```text
INFX_EVIDENCE image_digest=sha256:<64 hex>
INFX_EVIDENCE engine_commit=<40 hex>
INFX_EVIDENCE files_digest=sha256:<64 hex>
INFX_EVIDENCE recipe_digest=sha256:<64 hex>
INFX_EVIDENCE weights=org/model@12345678
INFX_EVIDENCE hardware=b200
INFX_EVIDENCE gpus=8
INFX_EVIDENCE concurrency=1
INFX_EVIDENCE harness=1.0.14
INFX_EVIDENCE router_dtype=fp32
INFX_EVIDENCE draft_kv_dtype=bf16
```

For `files_digest`, hash the bytes of `json.dumps(files, sort_keys=True, separators=(",", ":")).encode()` with SHA-256. The checker compares the declared paths and digests; it cannot inspect the remote filesystem. A matching hash does not prove that the operator listed every mount. Check the container launch and actual loaded files separately.

Bare `key=value` or `key: value` lines also work. Missing evidence has line number 0; conflicting records include both line numbers. Keep historical logs intact. If the old launcher never emitted a field, get the original evidence or request a new run. A partner reply alone cannot close the finding.

## Review and release

Rerun against a new snapshot and output directory after a correction. Compare the material hashes and file:line findings with the prior report. The [harness table](../infx/partner/harness.py) distinguishes reviewed changes from unknown pairs. Do not infer equivalence from a patch version. The scatter uses the existing AgentX request metrics and published axes. It is not a staged PERF verdict or a cost frontier.

On release, resolve the actual published image for the same platform and collect the released engine SHA and file hashes independently into a JSON object shaped like `build` above. Run:

```bash
uv run --locked python -m infx.partner ./submission --policy ./policy.json --released-build ./release.json --output ./day-0
```

If the build differs, investigate before reusing numbers. After release authorization, port only the reviewed recipe and master config, one SKU per PR. Follow [the contributor flow](../../CONTRIBUTING.md#pr-review-flow) for the changelog, sweep, evals, staging and review. A local check grants no publication permission.
