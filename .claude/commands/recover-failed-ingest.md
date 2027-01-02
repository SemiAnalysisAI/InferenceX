---
description: Inspect result artifacts and recover official ingest without rerunning GPU benchmarks
argument-hint: <failed-run-or-job-url | pr-number> [source-run-id]
---

Run from a clean InferenceX checkout with authenticated `gh`, `git`, `jq`, and `uv`.
`$ARGUMENTS` supplies the failed run/job URL or original PR number, optionally an
explicit source run ID. Resolve every placeholder before running its command.
Inspect first; obtain authorization before reruns, PR writes, merges, or cluster changes.
Stop on unexpected command failure. Follow [repository policy](../../AGENTS.md)
and [review/merge rules](../../CONTRIBUTING.md).

## Inspect results and choose the repair

Record the exact run ID, attempt, event, branch, SHA, failed job, and first causal error.
For a supplied PR, resolve its merge commit and the matching completed `push` run
of `merge-ingest.yml` on `main`. For a supplied PR sweep URL, resolve its original
PR first; the sweep is the candidate source, not the failed publication target.
Use `run-sweep.yml` as the target workflow only for merges predating `merge-ingest.yml`.

```bash
gh run view "$RUN_ID" -R SemiAnalysisAI/InferenceX \
  --json event,headBranch,headSha,status,conclusion,attempt,jobs
gh api --paginate "repos/SemiAnalysisAI/InferenceX/actions/runs/$RUN_ID/artifacts?per_page=100" \
  --jq '.artifacts[] | [.id,.name,.created_at,.expires_at,.expired,.size_in_bytes] | @tsv'
```

| Evidence | Required checks |
| --- | --- |
| `results_bmk/agg_bmk.json` | JSON array; filter the intended model, hardware, topology, scenario, and concurrency. The collector parses JSON but does not validate or deduplicate rows. |
| `eval_results_all/agg_eval_all.json` and `eval_*` | Aggregate rows must match task, concurrency, score, and `n_eff`; retain per-config `meta_env.json`, results, and samples where needed. Collection may keep completed points from failed batches; reuse requires valid coverage. |
| `bmk_agentic_<suffix>` and `agentic_<suffix>` | Pair exact suffixes, including `_concN`; raw `profile_export.jsonl` is required. Preserve dataset identity, request accounting, and relevant `server_logs_*`. `num_requests_successful` counts profiled records only, while `num_requests_total` also counts warmup drops, so their ratio is not an error rate. Read `request_accounting.records_error_dropped` and `error_categories` instead. |
| Power audits | Retained diagnostics or `power_valid` alone do not prove successful requests, answer quality, or publishable power. Inspect the outcome and each required window's validity. |

Download only unexpired artifacts into a fresh `mktemp -d` directory. Check shape
with `jq 'type, length'`, then filter by identity, not array position. Stop on
missing/malformed required artifacts, zero successful requests, failed outcome or
error-rate validation, ambiguous siblings, conflicting datasets, unexplained
duplicates, or missing/unmapped identity fields. Do not edit downloaded JSON,
invent missing metrics, manually insert/delete database rows, or suppress skips.
Use the [result processors](../../inferencex-e2e/infx/results/) for current schemas
and the [public API](https://inferencex.semianalysis.com/api/v1) for published rows;
bound API reads by model, hardware, date, and run, use `curl --compressed`, and do not cache-bust.

Distinguish missing raw output (benchmark/launcher), missing aggregates (processing),
missing collection artifacts (collector), wrong dispatch IDs (handoff), and failed
ETL or mapping. Missing output is not repaired by rerunning a database ingest.

- If the correct app ingest exists and failed partway, verify its source/merge pair,
  unexpired inputs, and diagnosed cause; rerun that app run with `gh run rerun
  "$INGEST_RUN_ID" -R SemiAnalysisAI/InferenceX-app --failed`. If failed-only is
  unavailable, a full rerun of the same app run is allowed after the same checks.
  Writes are idempotent, but inspect skips, duplicate counts, and nullable eval
  dimensions rather than assuming every apparent duplicate is deduplicated.
- If publication is missing, skipped, bogus, or points at the wrong source, use the
  recovery PR below. Never rerun the failed InferenceX target workflow or job.
- For a failed reused AgentX dispatch, the existing
  [recover-reused-ingest workflow](../../.github/workflows/recover-reused-ingest.yml)
  accepts a verified `source-run-id`/`merge-run-id` pair. If the original
  merge-ingest run failed before uploading `changelog-metadata`, pass
  `original-merge-sha` instead of `merge-run-id`: the recovery run regenerates and
  uploads that metadata with `infx.matrix.plan` for `<sha>^..<sha>` and dispatches
  itself as the merge run (`ingest-results` or `ingest-agentic-results` by scope).
  It is not a generic fixed-sequence repair. Do not create another recovery workflow.
- Rerun PR sweeps only for diagnosed flakes, not deterministic code/config errors.
  For cluster faults, use [sweep debugging](../../.agents/skills/debug-runs/SKILL.md),
  [MI355X workspace cleanup](clean-amd-mi355-runner-root-files.md), or
  [MI300X pyxis repair](debug-mi300-enroot-pyxis.md). Preserve evidence and obtain
  explicit approval before deleting shared files or changing nodes.

## Verify recovery eligibility

Retirement-only merges have no benchmark results to ingest or recover; do not
re-append their `retired: true` entries. For mixed changes, the recovery tool
excludes retired entries and recovers only entries with results. Keep the
planner's requirement that retired keys existed in the original base revision.

The target must be completed, on `main`, with event `push` and the workflow above.
A green legacy dispatch is not proof of valid data; leave bogus historical rows alone.
Resolve `FAILED_RUN_OR_JOB_URL`, `ORIGINAL_PR`, and `ORIGINAL_MERGE_SHA`:

```bash
uv run --project inferencex-e2e --extra workflows python -m infx.workflows.recover_failed_ingest \
  inspect-target "$FAILED_RUN_OR_JOB_URL" --output /tmp/infx-recovery-target.json
jq '{run_id,job_id,pr_number,merge_sha,run_attempt}' /tmp/infx-recovery-target.json
```

The inspector handles failed targets. For skipped or other legacy conclusions,
inspect run/job metadata with `gh api` and require exactly one merged PR from
`repos/SemiAnalysisAI/InferenceX/commits/$ORIGINAL_MERGE_SHA/pulls`.
For PR-number input, use `gh pr view "$ORIGINAL_PR" --json mergeCommit` and
`gh run list --workflow merge-ingest.yml --event push --commit "$ORIGINAL_MERGE_SHA"`
with `-R SemiAnalysisAI/InferenceX`; select the exact target, not the newest unrelated run.

Find completed `pull_request` runs of `run-sweep.yml` on the original PR branch.
Skip no-op reuse-gate runs without results (zero artifacts, about 30 seconds long).
Require success unless the user explicitly pinned the exact failed/cancelled source;
only its completed, valid points can be recovered. Do not just take the run cited in
a sign-off. Later commits can change the recipe, so choose the newest run whose
execution inputs match the final PR head.

```bash
SOURCE_JSON=$(gh api "repos/SemiAnalysisAI/InferenceX/actions/runs/$SOURCE_RUN_ID")
SOURCE_HEAD_SHA=$(jq -r .head_sha <<<"$SOURCE_JSON")
SOURCE_RUN_ATTEMPT=$(jq -r .run_attempt <<<"$SOURCE_JSON")
jq -e '.event == "pull_request" and .status == "completed" and
  .path == ".github/workflows/run-sweep.yml"' <<<"$SOURCE_JSON"
gh api --paginate "repos/SemiAnalysisAI/InferenceX/pulls/$ORIGINAL_PR/commits" \
  --jq '.[].sha' | grep -Fx "$SOURCE_HEAD_SHA"
git fetch origin main
git fetch origin "+pull/$ORIGINAL_PR/head:refs/remotes/origin/source-pr-$ORIGINAL_PR"
git merge-base --is-ancestor "$SOURCE_HEAD_SHA" "refs/remotes/origin/source-pr-$ORIGINAL_PR"
git diff --name-status "$SOURCE_HEAD_SHA" "refs/remotes/origin/source-pr-$ORIGINAL_PR"
uv run --project inferencex-e2e --extra workflows python -m infx.workflows.recover_failed_ingest \
  audit-changelog --ref "$ORIGINAL_MERGE_SHA"
git diff "${ORIGINAL_MERGE_SHA}^" "$ORIGINAL_MERGE_SHA" -- inferencex-e2e/perf-changelog.yaml
```

If the original PR merged `main`, a whole-tree diff mostly shows `main`'s changes.
Restrict the comparison to the files the original merge commit changed:

```bash
git diff --name-only "${ORIGINAL_MERGE_SHA}^" "$ORIGINAL_MERGE_SHA" |
  grep -v perf-changelog.yaml | xargs git diff --stat "$SOURCE_HEAD_SHA" \
  "refs/remotes/origin/source-pr-$ORIGINAL_PR" --
```

Compare the recovered config and its image, model, recipe, runner, launcher,
arguments, and environment at the source SHA and final original PR head.
Stop if execution semantics changed. Unrelated edits and generator/eval-selection
drift do not invalidate source coverage. Require sufficient unexpired artifacts
for the entire ingest; if historical changelog bytes were malformed, recover the
intended entries from the original PR diff or stop on ambiguity.

## Create the recovery PR

`create-pr` automates this section. It verifies the original PR merged, that no
merge-ingest push run for its merge commit is pending or succeeded, and that the
source is completed, belongs to the PR, carries unexpired results, and passes the
pinned `/use` reuse rules. It then extracts the merge's changelog append and fails
closed on any ambiguity.

Review the dry run first. With write access, add
`--execute --post-use` to open a draft PR, validate the append in a temporary
worktree and post `/use` before pushing the commit that triggers the reuse checks.

```bash
uv run --project inferencex-e2e --extra workflows python -m infx.workflows.recover_failed_ingest \
  create-pr --pr-number "$ORIGINAL_PR" --source-run-id "$SOURCE_RUN_ID"
# then: ... create-pr ... --execute --ai-disclosure "<model and role>" [--post-use]
```

After `--execute`, set `RECOVERY_PR`, `BRANCH` and `RECOVERY_COMMIT` from the returned
`recovery_pr`, `branch` and `recovery_commit`. With `--post-use`, the output also includes
`squash_body` for that exact head. Check it against the reviewed run and attempt
after CI passes. Any change to the head or source invalidates that body.

If you omit `--post-use`, the draft has no sweep request.
Have a maintainer post `/use $SOURCE_RUN_ID`, then push a fresh commit with the
`Sweep-Request` line below and update `RECOVERY_COMMIT` to that checked head.

The manual procedure it automates:

Create an empty bootstrap branch/commit from current `origin/main`, then open the
draft PR before changing the changelog. Use a bilingual title/body and the required AI
disclosure; set `BRANCH` and `RECOVERY_PR` to its branch and number.

Reuse needs no sweep label. If a primary label is present, allow only one.
Never use `evals-only` or `agentx-fast` on the recovery PR, or select a source
produced with either modifier. Do not rely on `[skip-sweep]`.

Append only to `inferencex-e2e/perf-changelog.yaml`, preserving every historical
byte. Preserve the original `config-keys`, verbatim `description`, `evals-only`,
and `scenario-type`; use the new recovery PR URL. Put recovery IDs in the PR
body, not the description shown in the app. Do not later remove the recovery entry:
it is permanent publication metadata, not a transient trigger.

Include `Sweep-Request: $SOURCE_RUN_ID/$SOURCE_RUN_ATTEMPT` on its own line in
the append commit message, using the reviewed values. This lets the reuse check
catch a changed run or attempt. Set `RECOVERY_COMMIT=$(git rev-parse HEAD)` and validate.

```bash
(
  cd inferencex-e2e || exit 1
  uv run --extra workflows python -m infx.workflows.validate_perf_changelog \
    --changelog-file perf-changelog.yaml --base-ref origin/main --head-ref "$RECOVERY_COMMIT" || exit 1
  uv run --extra workflows python -m infx.matrix.plan \
    --changelog-file perf-changelog.yaml --base-ref origin/main --head-ref "$RECOVERY_COMMIT" \
    > /tmp/recovery-full-config.json
)
```

Verify the intended recovery scope. Current matrix row counts may differ from the source.

```bash
test "$(git diff --name-only origin/main...HEAD)" = "inferencex-e2e/perf-changelog.yaml" || exit 1
git diff --check origin/main...HEAD || exit 1
```

Have a maintainer with write access post `/use $SOURCE_RUN_ID` on the draft
**before** running `git push origin "$BRANCH"`. The push checks the selected run
and attempt against the commit. With no primary sweep label it starts no GPU jobs.
Expect an outside-PR warning because the source commit belongs to the original PR.
Require the bot's 👍 before merging.
A 👎 explains itself only in the matching `reuse-sweep-comment.yml` run log
(`Reuse rejected / 复用请求未接受: ...`).

## Verify reuse and merge

```bash
test "$(gh pr diff "$RECOVERY_PR" -R SemiAnalysisAI/InferenceX --name-only)" = \
  "inferencex-e2e/perf-changelog.yaml"
gh pr checks "$RECOVERY_PR" -R SemiAnalysisAI/InferenceX --watch --fail-fast
```

Wait for `run-sweep.yml` at `RECOVERY_COMMIT`. Require passing `check-changelog`,
`reuse-sweep-gate` and `video-reuse-check`, with `setup` and GPU jobs skipped.
Verify staging for the selected run and attempt, then mark the draft ready for review.

Merge only with explicit authorization. Never bypass failed or pending
checks. Admin merge is allowed only when passing checks leave repository policy as
the sole blocker. Do not use `merge_with_reuse` here. It posts its own
`/use <run_id>` chosen from the recovery PR's commits, which supersedes the pinned
source and finds no sweep.

GitHub's default squash omits the `Reuse-*` trailers,
so even a successfully staged run would remain unpublished. Use the command below
to put the original run ID, its reviewed attempt and the full recovery PR head SHA
in the squash commit body.

Pin what was validated above: `RECOVERY_COMMIT` and the `SOURCE_RUN_ATTEMPT` whose
artifacts were inspected. In a new shell, set every variable again to those values.
Never read the PR head or run attempt from GitHub at merge time, or a later push or
rerun is merged and pinned unchecked.

```bash
: "${RECOVERY_PR:?}" "${RECOVERY_COMMIT:?}" "${SOURCE_RUN_ID:?}" "${SOURCE_RUN_ATTEMPT:?}" &&
test "$(gh api "repos/SemiAnalysisAI/InferenceX/actions/runs/$SOURCE_RUN_ID" \
  --jq '"\(.status) \(.run_attempt)"')" = "completed $SOURCE_RUN_ATTEMPT" &&
gh pr merge "$RECOVERY_PR" -R SemiAnalysisAI/InferenceX --squash --admin \
  --match-head-commit "$RECOVERY_COMMIT" --body "Reuse-Run-Id: $SOURCE_RUN_ID
Reuse-Run-Attempt: $SOURCE_RUN_ATTEMPT
Reuse-Head-Sha: $RECOVERY_COMMIT"
```

Run it as one `&&` chain so a failed check stops the merge: it refuses when a
variable is unset, the source run is not completed at `SOURCE_RUN_ATTEMPT`, or the
PR head differs from `RECOVERY_COMMIT`.

## Verify the exact publication

Find the recovery PR's merge SHA, then its `merge-ingest.yml` push run.
Require successful reuse resolution, merge `changelog-metadata` upload, and
dispatch of the verified source/recovery run pair. The source owns measurements
and source attempt; the merge run owns changelog/publication metadata.
Artifact preparation must choose the newest unexpired upload of each exact
source artifact name and replace only changelog metadata with the merge copy.

From an InferenceX-app checkout, a read-only selection check is:

```bash
SOURCE_RUN_ID="$SOURCE_RUN_ID" MERGE_RUN_ID="$RECOVERY_RUN_ID" \
  INGEST_REPO=SemiAnalysisAI/InferenceX bun run admin:db:prepare:ci --dry-run
```

Locate the matching app `repository_dispatch` run for `ingest-results` or
`ingest-agentic-results` (production), not the most recent run or a green dispatch
alone. Read its preparation logs and require exact `Source run:` and `Merge run:`
IDs plus the intended attempts; avoid substring matches against longer IDs.
Watch that app run to completion.

Require expected artifact/row counts, successful migrations and ingestion,
source-attributed rows, run overrides, `admin:db:verify`, and cache invalidation.
Explain skips and duplicates; resolve unmapped entities, conflicting/missing
dataset provenance, and missing AgentX trace siblings. Check nullable eval-key
dimensions and existing trace links before calling repeated rows new data.
Power diagnostics cannot substitute for benchmark outcome checks.

Report the failed run/job, original PR, source run/attempt/SHA, recovery PR and
merge run, exact app ingest run, recovered counts, and remaining verification errors.
