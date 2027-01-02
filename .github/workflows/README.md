# How to Test Workflows

Run end-to-end commands from `inferencex-e2e/`, which owns `pyproject.toml`, `uv.lock`, and `.python-version`. Workflow dispatch generator arguments also resolve paths relative to that directory. The project-local `.python-version` selects its Python version.

In order to test configurations described in `inferencex-e2e/configs`, the primary workflow file used is `.github/workflows/e2e-tests.yml`. As input, this workflow takes in the CLI arguments for the `python -m infx.matrix.generate` command. The command usage is shown below:

```
usage: python -m infx.matrix.generate [-h] {full-sweep,test-config} ...

Generate benchmark configurations from YAML config files

positional arguments:
  {full-sweep,test-config}
                        Available commands
    full-sweep          Generate full sweep configurations with optional
                        filtering by model, precision, framework, runner type,
                        and sequence lengths
    test-config         Generate full sweep for specific config keys.
                        Validates that all specified keys exist before
                        generating.

options:
  -h, --help            show this help message and exit
```

## `full-sweep` Command

The `full-sweep` command generates benchmark configurations with optional filtering. You can specify `--single-node`, `--multi-node`, or both. If neither is specified, both types are generated.

```
usage: python -m infx.matrix.generate full-sweep
    --config-files CONFIG_FILES [CONFIG_FILES ...]
    [--runner-config RUNNER_CONFIG]
    [--no-evals | --evals-only] [--all-evals]
    [--smoke] [--trim-conc]
    [--runner-node-filter RUNNER_NODE_FILTER]
    [--scenario-type {fixed-seq-len,agentic-coding,video-generation} [{fixed-seq-len,agentic-coding,video-generation} ...]]
    [--model-prefix MODEL_PREFIX [MODEL_PREFIX ...]]
    [--precision PRECISION [PRECISION ...]]
    [--framework FRAMEWORK [FRAMEWORK ...]]
    [--runner-type RUNNER_TYPE [RUNNER_TYPE ...]]
    [--seq-lens {1k1k,8k1k} [{1k1k,8k1k} ...]]
    [--step-size STEP_SIZE]
    [--min-conc MIN_CONC]
    [--max-conc MAX_CONC]
    [--max-tp MAX_TP]
    [--max-ep MAX_EP]
    [--single-node] [--multi-node]
```

If neither `--single-node` nor `--multi-node` is specified, both types are generated.

By default, throughput runs for every generated config and eval-only jobs run for the selected 8k1k subset and the AgentX GSM8K subset. `--no-evals` disables eval jobs, `--evals-only` emits only that selected subset, and adding `--all-evals` expands it to every eligible 8k1k fixed-sequence and agentic config. `--all-evals` always emits only those eval-only jobs, with or without `--evals-only`, but it cannot be combined with `--no-evals`.

`--step-size` must be greater than 1 and applies to concurrency ranges. `--min-conc` / `--max-conc` drop concurrencies outside the bounds, including explicit `conc-list` values. A single-node fixed-sequence `conc-start`/`conc-end` range that crosses a bound is clamped to it, and a fixed-sequence config with no concurrency left under `--max-conc` runs at the cap. When both bounds are set, `--min-conc` must not exceed `--max-conc`.

`--trim-conc` (the `trim-conc` input of `e2e-tests.yml`) keeps only the minimum concurrency of every generated single- and multi-node deployment shape, after eval selection, for a lowest-concurrency smoke run; in changelog-ref mode only throughput rows are trimmed, and evals keep their selected concurrency. No PR label enables trimming.

### Examples

**Generate all single-node and multi-node configurations (default):**
```
full-sweep --config-files configs/nvidia-master.yaml
```

**Test all single-node dsr1 configurations on B200 with 8k1k sequence lengths:**
```
full-sweep --single-node --model-prefix dsr1 --runner-type cluster:b200-nscale --seq-lens 8k1k --config-files configs/nvidia-master.yaml
```

**Test all single-node fp8 precision configs for 8k1k workloads:**
```
full-sweep --single-node --precision fp8 --seq-lens 8k1k --config-files configs/nvidia-master.yaml configs/amd-master.yaml
```

**Test all single-node TRT configs on H200 runners:**
```
full-sweep --single-node --framework trt --runner-type h200 cluster:h200-dgxc --config-files configs/nvidia-master.yaml
```

**Test specific single-node model on specific hardware with specific sequence lengths:**
```
full-sweep --single-node --model-prefix dsr1 --runner-type cluster:b200-nscale --precision fp4 --framework sglang --seq-lens 8k1k --config-files configs/nvidia-master.yaml
```

**Limit concurrency and parallelism for faster testing:**
```
full-sweep --single-node --max-conc 64 --max-tp 4 --config-files configs/nvidia-master.yaml
```

**Test all multi-node configurations:**
```
full-sweep --multi-node --config-files configs/nvidia-master.yaml
```

**Test agentic configurations:**
```
full-sweep --scenario-type agentic-coding --config-files configs/nvidia-master.yaml configs/amd-master.yaml
```

## `test-config` Command

The `test-config` command generates the full sweep for one or more specific config keys. This is useful for testing individual configurations without filtering by model prefix, framework, etc.

```
usage: python -m infx.matrix.generate test-config
    --config-files CONFIG_FILES [CONFIG_FILES ...]
    [--runner-config RUNNER_CONFIG]
    [--no-evals | --evals-only] [--all-evals]
    [--smoke] [--trim-conc]
    [--runner-node-filter RUNNER_NODE_FILTER]
    [--scenario-type {fixed-seq-len,agentic-coding,video-generation} [{fixed-seq-len,agentic-coding,video-generation} ...]]
    --config-keys CONFIG_KEYS [CONFIG_KEYS ...]
    [--conc CONC [CONC ...]]
    [--exp-names EXP_NAMES [EXP_NAMES ...]]
    [--seq-lens {1k1k,8k1k} [{1k1k,8k1k} ...]]
```

Config keys support **wildcard patterns** using `*` (matches any characters) and `?` (matches a single character). Patterns that match no keys will raise an error.

### Examples

**Test a single config by exact name:**
```
test-config --config-keys dsr1-fp4-b200-sglang --config-files configs/nvidia-master.yaml
```

**Test multiple exact configs:**
```
test-config --config-keys dsr1-fp4-b200-sglang dsr1-fp8-h200-trt --config-files configs/nvidia-master.yaml
```

**Use wildcard to test all B200 configs:**
```
test-config --config-keys *-b200-* --config-files configs/nvidia-master.yaml
```

**Use wildcard to test all sglang configs:**
```
test-config --config-keys *-sglang --config-files configs/nvidia-master.yaml configs/amd-master.yaml
```

**Use wildcard to test all dsr1 model configs:**
```
test-config --config-keys dsr1* --config-files configs/nvidia-master.yaml
```

**Mix exact keys and patterns:**
```
test-config --config-keys dsr1-fp4-b200-sglang glm5.2* --config-files configs/nvidia-master.yaml
```

**Override concurrency for targeted testing:**
```
test-config --config-keys *-b200-* --conc 4 8 --config-files configs/nvidia-master.yaml
```

**Run eval-only jobs for every generated fixed-sequence config:**
```
test-config --config-keys dsr1-fp8-h200-sglang --evals-only --all-evals --config-files configs/nvidia-master.yaml
```

## PR Sweep Labels

`run-sweep.yml` sweeps only same-repository PRs that change
`inferencex-e2e/perf-changelog.yaml`, using the appended entries as the matrix.
Apply exactly one primary label, normally `full-sweep-fail-fast`.
Fork PRs use the [trusted dispatch](#trusted-external-fork-sweep-dispatch-poc).

| Primary label | Canary | Per-matrix fail-fast |
| --- | --- | --- |
| `full-sweep-fail-fast` | Yes | Yes |
| `full-sweep-enabled` | Yes | No |
| `non-canary-full-sweep-enabled` | No | No |

All primary labels run the full selected concurrency matrix. Modifiers require
a primary label: `all-evals` expands eligible evals while retaining throughput;
`evals-only` suppresses throughput; `agentx-fast` uses one extra AgentX warmup
request after mandatory primers and a 20-minute profile, leaving fixed-sequence
and eval settings canonical; `evals-last` holds the eval jobs until every
throughput job has finished with any result, where by default they start
alongside throughput. `evals-last` applies to same-repository sweeps only and
its runs stay reusable. `low-priority` runs a same-repository sweep as
background work. Its jobs carry the `background | ` name
prefix and queue behind all other work with no aging bonus. The priority
scheduler may cancel and rerun them when other work has waited. The matrix and
results are unchanged. The `background` input of `e2e-tests.yml` does the same
for a manual dispatch and also turns on fail-fast. `all-evals`/`evals-only` reject changelog additions
with `append-only: true` or `no-evals: true`. Do not reuse an `evals-only` or
`agentx-fast` run. For lowest-concurrency smoke, dispatch `e2e-tests.yml` with
`trim-conc: true`; no PR label trims concurrency.

Labels authorize same-repository sweeps on draft or ready PRs. Marking ready
does not dispatch a sweep. Changing a recognized primary or modifier label
cancels the active sweep; another starts only if a primary label remains.
To retrigger an already-labeled PR, remove and reapply its primary label.
Merge conflicts block sweeps. Apart from the `low-priority` background queue,
queue priority comes from the PR diff and the PR description's checklist, not
labels. When
`PRIORITY_SCHEDULER_ENABLED` is true, each sweep's setup job uploads a
`scheduling-facts.json` artifact. It keys every queued job by the token in its
`ci-job-<token>` runner label and lists the facts the classifier credited
(framework, model prefix, precision, speculative decoding, multi-node, AgentX,
eval-only and node count), plus whether the PR is patchwork and whether its
checklist is complete. The priority scheduler scores jobs from those facts.
Its weights are not kept in this repository. A checklist is complete when
every item under its `Checklist` heading is checked, except conditional items
("If ...", "Before merging ...") that do not apply yet. The checklist is read
when the sweep starts, so later edits count from the next sweep. Trusted
external sweeps classify the approved PR diff the same way. Manual
`e2e-tests.yml`, `profile.yml`, `speedbench-al.yml`, `collectivex-sweep.yml` and
`operatorx-sweep.yml` dispatches of a revision not yet on `main` classify its
diff from the merge base only for patchwork, so engine-patching branches are
still flagged. Dispatches with `background: true` and revisions already on
`main` stay unclassified and report every fact of each job.

Patchwork classification requires concrete evidence of engine/runtime source
changes, a local engine build, or a fork/image containing unmerged changes.
Runtime tuning through environment variables (including `K31MK_*`) or CLI/config
options does not qualify by itself, nor does a dev/nightly image tag. The
classifier must cite the file and code, command, or explicit provenance behind
its verdict; unknown provenance alone does not qualify. Actual patching still
counts when configured through YAML or environment variables.

The canary is the lowest-concurrency non-eval candidate among single-node
fixed-sequence 1k/1k, 8k/1k, AgentX, or video entries (a video entry counts as
concurrency 1), falling back to multi-node AgentX.
Among multi-node points at the same concurrency, a prefill/decode point goes
before an aggregated one.
It is removed from the remaining matrix. If none qualify, fan-out proceeds
without a canary; otherwise all matrices require canary success. Fail-fast
cancels siblings within each matrix family, not every independent family.
Find the first actual failure before treating a cancelled run as a flake.
Manual `e2e-tests.yml` has no canary and defaults `fail-fast` to false.

## Security scan

`run-sweep.yml`, `e2e-tests.yml`, `profile.yml`, `speedbench-al.yml`,
`collectivex-sweep.yml` and `operatorx-sweep.yml` scan the revision under test
with the [`security-scan`](../actions/security-scan/action.yml) action, in their
`setup` or `get-jobs` job. It looks for clear abuse in the changes against
`main`, such as printing secrets or destroying shared files. It is skipped when
there are no changes or `ANTHROPIC_API_KEY` is not set.

Cluster jobs start only after that job succeeds. A finding fails it, and the job
summary lists each file, line and problem. On PR sweeps, including trusted
external ones, the bot also posts the list on the PR and cancels the run. Push a
fix to start a new sweep; external PRs also need their primary label removed and
re-added. The job fails as well when the scan returns no result. Re-run it in
that case.

The steps above come from the revision that started the run, so a manual run
from an older branch, or a branch that edits the scan, may not run `main`'s
version. [`check-branch-copies.yml`](check-branch-copies.yml) covers those. It
always runs from `main` and checks every same-repository run of the six
workflows:

- **Scan:** it scans the revision when its workflow file or scan action differs
  from `main`'s, or when a PR sweep is re-run. A difference alone does not stop
  the run. A finding, or a scan that cannot finish, cancels it.
- **Classifier:** it cancels the run when its classifier action, or the step that
  calls it, is missing or differs from `main`'s at the time the run was created
  (taken from commit times).
  Merge `main` into the branch, undo any edits to the classifier, and start a new
  run. PR sweeps run the merge with `main`, so only PRs that edit the classifier
  are affected. Revisions already on `main` are exempt, a comparison that fails
  only warns, and nothing is checked while the priority scheduler is disabled.

If the check cannot check out the revision, it also cancels the run.
It works alongside the run, so a cluster job can start before the cancel. It
checks the commit the run was started from, not a different `ref` input.

## Speculative acceptance gate

AgentX throughput forces speculative acceptance to the committed golden acceptance length (AL). The acceptance gate, milestone M1 of [#1651](https://github.com/SemiAnalysisAI/InferenceX/issues/1651), measures each agentic speculative eval's real AL on the eval's own server, in the same Slurm job, before the eval runs. `run-sweep.yml` and `e2e-tests.yml` call [`al-gate-prompts.yml`](al-gate-prompts.yml) for the SPEED-Bench prompts before their agentic eval jobs, and `collect-evals.yml` tabulates the verdicts. The gate is report-only: a verdict, a skipped gate or a failed measurement never fails the eval or the run. See [the speculative acceptance gate](../../inferencex-e2e/infx/evals/EVALS.md#speculative-acceptance-gate) for how it is planned, run, and skipped.

## Changelog Conflict Recovery

Run from `inferencex-e2e/`. After fetching and merging `origin/main`, if the
changelog conflicts, use the helper while index stages 1/2/3 still exist:

```bash
uv run --extra workflows python -m infx.workflows.prepare_perf_changelog_merge resolve-conflict \
  --changelog-file perf-changelog.yaml --pr-number "$PR" --repo SemiAnalysisAI/InferenceX
git add perf-changelog.yaml
git commit --no-edit
uv run --extra workflows python -m infx.workflows.validate_perf_changelog \
  --changelog-file perf-changelog.yaml --base-ref origin/main --head-ref HEAD
```

The helper preserves main's bytes and appends only unique PR contributions.
Stop on any refusal or unexpected historical edit. Never accept only one side,
hand-merge, or reformat history. Resolve non-changelog conflicts separately.
For authorized reuse, prefer `infx.workflows.merge_with_reuse`, which performs
the synchronization and validation together.

## Trusted External-Fork Sweep Dispatch (PoC)

Public-fork `pull_request` workflows receive no repository secrets, and every
`run-sweep.yml` job requires a same-repository head. For an external PR,
`run-sweep.yml` therefore runs no jobs: it neither validates the changelog nor
fans out onto GPU runners. A maintainer with `write`, `maintain`, or `admin`
permission can add any modifier labels first, then apply one primary sweep
label to approve the PR's exact current head SHA. The PR must be open and
non-draft. Dispatch waits briefly for GitHub to settle mergeability, then is
refused unless the PR is mergeable and GitHub's test merge commit has the
approved head as its second parent; resolve conflicts or re-add the label if
GitHub is still recomputing it. `trusted-external-sweep.yml` then dispatches
`e2e-tests.yml` from `main` and pins both the approved head and that verified
merge SHA. `e2e-tests.yml` plans the changelog matrix itself and runs it with the
trusted workflow's secrets.

The approval is revision-specific. A later push is not trusted automatically.
Remove and re-add the primary sweep label to approve the new SHA. The trusted
dispatcher never checks out or executes PR code itself.

This proof of concept produces benchmark and evaluation artifacts through the
End-to-End Tests workflow. The dispatch also uploads a `source-identity`
artifact (PR number, full approved head SHA, merge SHA, and the `evals-only`,
`agentx-fast`, `all-evals`, and fail-fast modifiers) and `changelog-metadata`.
When the matrix selects video, it also uploads `video-sweep-manifest` and runs
`validate-video-results`, because video reuse requires that manifest.
A pinned `/use <run_id>` accepts these runs; reuse and staging report the
recorded PR head and judge modifiers from the recorded dispatch rather than the
PR's current labels. Older runs without the artifact fall back to the run title
and the PR's current labels. On the fork PR, `/stage-results <run_id>` stages
such a run when its recorded head is one of the PR's commits. The PoC
also fans out the selected matrix immediately. It does not reproduce
`run-sweep.yml`'s canary-first sequencing: no label runs a canary here, and
only `full-sweep-fail-fast` sets fail-fast, so the other two primary labels
behave identically.

## Reusing an Approved PR Full Sweep

`[skip-sweep]` skips PR benchmark setup only. Changelog and reuse checks still
run. The push-to-`main` `merge-ingest.yml` run ignores it.

An authorized maintainer can reuse an eligible completed sweep without keeping
a primary sweep label on the PR:

```
/use <run_id>
```

Keep the command and required run ID on one line. This pins an eligible completed
`run-sweep.yml` PR run, including failed or cancelled runs with usable results. The
run may come from any PR; its commit need not be part of this one, though
`merge_with_reuse` merges only some of these runs (see below).

The legacy `/reuse-sweep-run <run_id>` remains equivalent. Bare `/reuse-sweep-run`
selects the latest successful eligible run automatically; bare `/use` is rejected.
Both names share authorization, validation, and reactions.

Source validation checks identity and artifacts, not full-matrix coverage.
Acceptance does not
certify a green full sweep. Verify coverage and pin the run ID when a full sweep
is required by the review process.

The latest matching comment across both names by a user with write access to the repository wins.
The bot reacts with 👍 after validating the request, or 👎 on rejection. When the
pinned run's commit is not part of the PR, it also posts one warning comment for
that request and run; reuse still proceeds. Details are in the Actions run summary.
Edits replace the bot's old reaction. `/use <run_id>` also triggers `stage-results.yml`.
Staging requires a primary sweep label on the PR and a source run created while
one was applied. A PR without a primary label can instead stage only the run
pinned by its latest authorized `/use <run_id>`, after the same validation that
acknowledges the request. It posts a staging comment, or a rejection comment
when neither applies. Comments do not trigger or cancel GPU sweeps. Later commits
skip a new sweep after changelog/matrix and source-run validation. When the PR
plans video rows, `video-reuse-check` also runs Merge Ingest's video validation of
the pinned run against the PR merge ref. Merge-time
validation remains authoritative; an acknowledgment cannot override expired or
invalid artifacts. Reuse is rejected while the PR currently carries
`evals-only` or `agentx-fast`, checked when `/use` is acknowledged and at merge
(and by `merge_with_reuse`). On a push these labels skip the reuse gate, so a
primary label starts a fresh sweep. Source-run label history is not inspected,
so pin only runs produced without them. To force a fresh sweep after a reuse
command, remove and re-add the primary sweep label.

When staging fails, the staging comment gives the `/stage-results <run_id>` command
that stages the run again and lists any names the app could not map.

### Protect the squash that publishes results

On a repository that requires `InferenceX / direct merge`, use
[`Pinned sweep merge`](sweep-merge.yml) for every PR that adds results.
A missing direct-merge status is intentional on these PRs. The required status
stays absent even after a successful `/use`, because a passing status would also
enable GitHub's ordinary squash button. The workflow grants the status to the exact
head of an unrelated change, a link correction or a retirement-only PR.
Update a retirement PR to the latest main so the planner can verify that every
retired config existed on main and was removed by the PR.

1. Prepare the source for the type of PR.
   - **Same branch**. Add `--prepare-only` to the helper below. It prepares the sync
     commit, waits for checks and prints the PR, head, run and attempt.
   - **Recovery**. Keep the original source. Comment `/use <run_id>` before pushing
     the final recovery commit with `Sweep-Request: <run_id>/<attempt>`. This lets
     Run Sweep check the selected results against that exact PR head.
   - **Fork**. Use the trusted external sweep of the current PR head. The dispatch
     workflow must record GitHub's returned run ID with the approved PR, head and
     test merge. A manual run with the same title lacks that approval. Comment
     `/use <run_id>` on the PR.
2. Verify the source, staging and final head. For an internal PR the base branch
   independently records the run, attempt and head on synchronization. Push a
   fresh prepared commit if that record is missing. Obtain the required reviews,
   including a writer's approval on the final head.
   Post a fresh `/use <run_id>` if staging failed, was rejected or predates setup.
   The App must confirm the same PR, run, attempt, request and acknowledgment in a
   successful report job. A standalone `/stage-results` does not grant approval.
   Only successful sweep attempts qualify for this opt-in workflow.
   Run **Pinned sweep merge** on `main` in Actions. Enter the reviewed PR number,
   full **PR head** (even for a recovery), source run ID, attempt and a single-line
   squash subject ending in `(#<PR>)`. A rerun or new head needs a fresh review of
   the inputs. Use a new dispatch instead of rerunning an old merge job.
3. Check **Validate the merged plan**. A read-only job uses main's planner and
   the proposed deployment data to check the test merge, including the video
   bundles. A fork's recorded checkout must match that merge. If main advances,
   update the PR and repeat the affected checks. A fork needs a new approved
   checkout. Land a new planner before a sweep that requires it.
4. Verify the resulting squash and the downstream Merge Ingest job. A separate
   job checks the App's own bypass rights and rechecks the selection before
   squashing with the expected head and all three trailers. Reviews still apply.
   Merge Ingest refuses to publish a different attempt.

#### One-time repository setup

Merging this workflow alone leaves direct merges unchanged. Install the App-side
staging report change first. Verify that manual recovery tools post `/use` before
pushing the request commit. Do not enable enforcement for repositories that still
require publishing partial sweeps, fork runs without a dispatch record or
recovery without successful staging. Test the rollout in isolation first.

1. Install a dedicated private GitHub App on this repository only. Grant write
   access to commit statuses and contents. Configure [workload federation](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/workload-federation-in-github-apps)
   for this repository's `.github/workflows/sweep-merge.yml` on `main` only, with
   `pull_request_target` and `workflow_dispatch`. Set the repository variable
   `SWEEP_MERGE_CLIENT_ID` to its client ID. No private key goes into a PR job.
   The merge API only checks the head atomically. Confirm repository rules deny
   this App updates to other branches if a PR changes target. Keep the variable
   unset until that restriction and workload federation have been verified.
2. Confirm a separate [strict required check](https://docs.github.com/en/rest/repos/rules#get-rules-for-a-branch)
   protects `main` against a concurrent base change. The merge API checks only
   the PR head. Strict checks can require unrelated PRs to update too. Leave
   enforcement off until the owners accept that effect or preserve their
   existing paths. Never grant this App a bypass on that rule or on reviews.
3. Create a **separate** branch ruleset for `refs/heads/main`. Require only the
   `InferenceX / direct merge` status from that specific App. Give only this App
   a **pull request only** bypass for this ruleset. Keep every existing ruleset
   and its reviewers intact, including at least one required approval. With the
   App token verify the App ID and confirm that `current_user_can_bypass`
   is `pull_requests_only` for this rule and `never` for all others. Missing
   information stops the merge.
4. Check cross-repository access to staging jobs and exercise recovery and fork
   paths. Verify that a code PR can merge directly, a result PR cannot, and the
   App refuses missing reviews, changed inputs and a racing update to main.
   Refresh open PRs before enforcing the rule. To roll back, disable the new
   direct-merge rule and unset the variable. Keep the pin checks in Merge Ingest.

### Merging without the direct-merge ruleset

`uv run --extra workflows python -m infx.workflows.merge_with_reuse <pr-number>` is the supported merge path for reuse.
It merges `main`, preserves changelog bytes, fixes an appended `XXX` PR link,
pushes a synchronization commit, waits for checks, then squash-merges. The sync commit
records `Sweep-Request: <run_id>/<attempt>`. The reuse gate checks the selection against
that commit and fails if it differs or is missing, even if someone later restores the
original `/use`. The helper also checks staging:

- A run whose staging listed unmapped names is refused until a later staging of it
  succeeds. Other staging failures do not stop the merge.
- The helper waits up to `STAGING_TIMEOUT_SECONDS` (default 600) for a success or rejection
  matching its `/use` comment ID, run and attempt. It checks again just before merging.
- If that result is unavailable, the latest success or rejection for the same attempt
  decides. Older comments without attempt metadata remain eligible for this fallback
  but cannot end the wait early.
- `--skip-staging-check` skips both.

The squash commit keeps GitHub's default message and ends with three trailers that pin
the source:

```
Reuse-Run-Id: <run_id>
Reuse-Run-Attempt: <run_attempt>
Reuse-Head-Sha: <PR head SHA>
```

They name the run and attempt the PR's reuse request selected when its checks passed,
and the head the PR merged at. Merge Ingest publishes only this pin:

- Reuse comments and write-access changes after the merge have no effect.
- The run must still be completed at the pinned attempt, and video results are checked
  again after download. The app ingests LLM and AgentX uploads only through the pinned
  attempt, which Merge Ingest sends with the run ID.
- A squash commit without the trailers publishes nothing and fails at "Require sweep reuse".

Recover from these failures with the
[ingest recovery command](../../.claude/commands/recover-failed-ingest.md).

`merge_with_reuse` refuses fork PRs, pins only a successful `run-sweep.yml` run of the
PR's own branch, and posts its own `/use`, which replaces any other reuse request.
Once the reuse request is accepted, squash-merge these PRs by hand with the three
trailers as the commit body:

- an external (fork) PR;
- a PR that reuses another PR's run or a failed run with usable results;
- an ingest-recovery PR, with the copy of this merge in the
  [ingest recovery command](../../.claude/commands/recover-failed-ingest.md).

Set `PR` and `RUN_ID`, then `RUN_ATTEMPT` and `HEAD_SHA` (full 40-character SHA) to the
run attempt and PR head you reviewed. Never read the attempt or head from GitHub at
merge time, or a later rerun or push is merged and pinned unreviewed.

```bash
: "${PR:?}" "${RUN_ID:?}" "${RUN_ATTEMPT:?}" "${HEAD_SHA:?}" &&
test "$(gh api "repos/SemiAnalysisAI/InferenceX/actions/runs/$RUN_ID" \
  --jq '"\(.status) \(.run_attempt)"')" = "completed $RUN_ATTEMPT" &&
gh pr merge "$PR" --squash --match-head-commit "$HEAD_SHA" --body "Reuse-Run-Id: $RUN_ID
Reuse-Run-Attempt: $RUN_ATTEMPT
Reuse-Head-Sha: $HEAD_SHA"
```

It refuses to merge when a value is unset, the run is not completed at `RUN_ATTEMPT`,
or the PR head differs from `HEAD_SHA`. Run it as one `&&` chain: an interactive shell
runs the next line even after a line fails.

`Reuse-Head-Sha` must be the head the PR merges at. No PR commit message can contain
its own PR head's SHA, so trailers the default squash message copies from the PR's
commits are refused.

At merge, `merge-ingest.yml` ("Merge Ingest") publishes the reused sweep. It
runs on pushes to `main` that change `inferencex-e2e/perf-changelog.yaml`. Its
single `ingest` job first computes the changelog delta with `infx.matrix.plan`.
For entries with results, `infx.workflows.reuse` reads the pin from the merged PR's
squash commit and fails before uploading or dispatching anything unless the pinned
run validates. It then uploads merge-time `changelog-metadata`
and sends one `repository_dispatch` to the app repository (`APP_REPO`, below): `ingest-agentic-results`
(with `database-target: production`) when the delta has agentic entries,
otherwise `ingest-results`. The payload's `source-run-id` is the reused PR
`run-sweep.yml` run and its `merge-run-id` is the Merge Ingest run. The delta
leaves out entries whose `pr-link` is a pull request in another repository,
unless it has the number of the pull request the push merged; when none remain,
Merge Ingest uploads and dispatches nothing. Recovery applies the same rule.

For a nonempty delta consisting entirely of `retired: true` entries, the planner
verifies that the selected configs existed in the base and are absent from the
head. There are no result artifacts to reuse: merge these PRs directly after
review and required checks, without `/use` or `merge_with_reuse`. Merge Ingest
uploads the validated changelog metadata but skips reuse lookup and database
dispatch. Empty or mixed deltas do not receive this exception. Ingest recovery
excludes retired entries from mixed changes and rejects retirement-only changes.

The app downloads source artifacts, keeps the newest upload for each exact
artifact name, and ingests them with changelog metadata from the merge run. The
normal ingestion code skips failed benchmark rows. Benchmark rows and public
links retain source-run provenance. Source coverage is authoritative, so later
matrix/eval policy changes do not invalidate reuse. Video is the exception: Merge
Ingest publishes only when the merge commit's video rows have the recipe
fingerprints of the reused run's `video-sweep-manifest`.

When the app's ingest finishes, on success or failure, it sends
`ingest-results-completed` back with per-run counts (benchmark, eval, trace and
power rows: new, duplicate, skipped, unmapped, failed). `ingest-results-callback.yml`
checks that `merge-run-id` is a Merge Ingest push to `main`, resolves the PR merged
by that commit, and posts one comment per merge run, updated in place on reruns
(marker `<!-- ingest-results-report merge-run=<id> -->`).

Reuse fails closed when authorized but ineligible or invalid. Pushes to `main`
never run a sweep: `run-sweep.yml` is PR-only, and without reuse authorization
the Merge Ingest run fails and nothing is benchmarked or ingested.

## Stored Artifact Sanitization

Benchmark, multi-node, SpeedBench AL, profile, CollectiveX and OperatorX jobs run
`Redact stored artifacts` (`python -m infx.results.redact`) on the files they upload, right
before the first upload. Profile traces are redacted before they are uploaded or pushed to the
trace storage repository. The rules are the app's `log-redaction.ts`, and both repositories test
them against the same vectors. A file or archive that cannot be redacted is deleted with a warning
and the rest still upload. If the step itself does not succeed, the uploads of the files it covers
are skipped. A file whose digest a JSON `sha256` field records is uploaded unchanged. The
`h3-results` video bundle is not redacted, because its `SHA256SUMS` and evidence digests seal every
file.

## Repository Scope

Scheduled and run-completion jobs (`close-inactive`,
scheduled AL gate prompt warming, video quality scoring) and
the pull request bots (recipe reminder and infx diff comment) run only in `SemiAnalysisAI/InferenceX`.
Sweeps, CI, staging, ingest, and manual dispatches run in any repository,
configured by these repository variables:

| Variable          | Default                                                       | Effect                                                                                                                                                                                                                                                         |
| ----------------- | ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `APP_REPO`        | `SemiAnalysisAI/InferenceX-app`                               | App repository that `merge-ingest`, `recover-reused-ingest`, `operatorx-sweep`, and `stage-results` dispatch ingest, video, and staging events to, and the only source the ingest and staging callbacks accept. `FRONTEND_PAT` must be able to dispatch to it. |
| `STAGING_APP_URL` | Required, no default                                          | Origin of that app's staging site, without a trailing slash. Staged-run comments link to it, and the staging callback accepts chart links only on it. Set it to the app repository's own `STAGING_APP_URL`; the callback fails while it is unset.               |
| `COMPUTER_VERIFY_WEBHOOK_URL` | Unset, verification off                           | Webhook of the staged-run checker. After a run is staged successfully, the staging callback POSTs the PR, run, and staged chart links to it with the `PERPLEXITY_COMPUTER_VERIFY_WEBHOOK_TOKEN` secret in the `X-Pplx-Automation-Webhook-Token` header. The checker reviews the run and publishes its verdict through `staged-verdict.yml`; its checklist is kept with the checker, not in this repository. Once the POST is accepted, the callback adds a line to the staged comment saying the verification is running. A failed POST does not fail the callback. |

## Staged verification publisher

`staged-verdict.yml` accepts a finished Markdown verdict from the Butter worker through
`workflow_dispatch` on `main`. The sender is restricted to `inferencex-butter-bot` (account ID `371364990`).
Protect the `butter-perf` environment with a main-only deployment policy.
The publish step checks both GitHub account ID `256449835` and login
`butter-robot-infx` before posting with the `AGENT_PAT` repository
secret.
The worker never receives the publishing credential.

Pass six workflow inputs: `mode`, `pr`, `run`, `stage`, `workflow`, and `body`.
The four IDs identify the PR, sweep, successful staging comment, and linked
InferenceX-app staging run. The worker supplies the complete Markdown in
`body`, including chart images, evidence links and the per-point table.
The publisher sends it unchanged. Keep it below 65,000 UTF-8 bytes.

The first line must start with `##` and contain `Staged run verification:`,
or match the checker's one-line verification-skipped notice for this run.
End with exactly `<!-- computer-verify run=N -->` on its own line, replacing
`N` with the sweep run ID. Use `<!-- butter-perf-test run=N -->` for test mode.
Do not include a trailing newline. Supply the inputs as JSON on standard input
to `gh workflow run staged-verdict.yml --ref main --json`.

`preview` verifies the report without publishing. `test` can post one separately
marked comment for the approved PR #5553 staging only. `publish` requires
`BUTTER_PERF_LIVE=true`. A PR keeps one verdict comment. The publisher edits the
newest verdict from that account in place, for the same run or an earlier one, verifies
its author, body and update time, then removes any other verdict from that account.
It posts a new comment only when the PR has no verdict or the report text is unchanged
after a new staging, and then removes the earlier copy. A report is rejected when a later staging of any run has succeeded
on the PR. Publications for one PR run one at a time. Test and production markers are separate.
When `COMPUTER_VERIFY_WEBHOOK_URL` is set, publishing also requires the repository
variable `COMPUTER_VERIFY_DELEGATES_PUBLISH=true`. Set it only after the receiving
checker dispatches this workflow instead of posting directly. Clear it before
switching back to a direct publisher so the two cannot post duplicate verdicts.

## Validation Architecture

The benchmarking system uses a strict validation methodology to ensure correctness at every stage. This is implemented in `inferencex-e2e/infx/matrix/validation.py` using Pydantic models.

### Validation Methodology

The system validates **both ends** of the configuration pipeline:

1. **Input Validation (Master Configs)**: Validates the structure of `inferencex-e2e/configs/*.yaml` files before any processing occurs
2. **Output Validation (Matrix Entries)**: Validates the generated matrix entries that are passed to workflow templates

This dual-validation approach ensures:
- No malformed configurations enter the pipeline
- No invalid parameters reach the benchmark workflows
- Workflow templates (`benchmark-tmpl.yml`, `benchmark-multinode-tmpl.yml`) can assume all inputs are valid, with no runtime validation needed

### Input Validation: Master Config Files

Master config files (e.g., `nvidia-master.yaml`, `amd-master.yaml`) are validated against strict Pydantic schemas:

- **`SingleNodeMasterConfigEntry`**: Validates single-node configurations
- **`MultiNodeMasterConfigEntry`**: Validates multi-node configurations

Each config must specify:
- Required fields: `image`, `model`, `model-prefix`, `precision`, `framework`, `runner`, `multinode`
- Sequence length configs with search spaces defining TP, EP, concurrency ranges, etc.
- Optional fields like `disagg`, `spec-decoding`, `dp-attn`

Invalid or missing fields raise immediate validation errors before any matrix generation.

### Output Validation: Matrix Entries

Generated matrix entries (the actual workflow inputs) are validated against:

- **`SingleNodeMatrixEntry`**: Matches the inputs expected by `benchmark-tmpl.yml`
- **`MultiNodeMatrixEntry`**: Matches the inputs expected by `benchmark-multinode-tmpl.yml`

These Pydantic models mirror the workflow template input definitions exactly. For example, `benchmark-tmpl.yml` expects:
```yaml
inputs:
  runner: required
  image: required
  model: required
  model-prefix: required
  precision: required
  framework: required
  ...
```

The corresponding `SingleNodeMatrixEntry` enforces these same fields with appropriate types.

### Key Design Principles

1. **No defaults in output validation**: Matrix entry models don't set defaults. Missing values must fail validation rather than silently using fallbacks.

2. **`extra='forbid'`**: Unknown fields are rejected, preventing typos or deprecated fields from slipping through.

3. **Strict typing**: Fields like `spec-decoding` use `Literal["mtp", "draft_model", "none"]` to restrict values to known options.

4. **Concurrency validation**: The system ensures either `conc-list` OR `conc-start`/`conc-end` is provided, but not both.

### Validation Flow

```
inferencex-e2e/configs/*.yaml
        │
        ▼
┌─────────────────────────┐
│  validate_master_config │  ← Input validation (Pydantic)
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  infx.matrix.generate   │  ← Matrix generation
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  validate_matrix_entry  │  ← Output validation (Pydantic)
└─────────────────────────┘
        │
        ▼
  benchmark-tmpl.yml or
  benchmark-multinode-tmpl.yml
```
