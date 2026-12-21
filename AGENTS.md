# AGENTS.md

Guidance for AI agents working with InferenceX.

## Start here

1. Read this file and the source for the component being changed. Load only the relevant command or skill.
2. Source, schemas, workflows, launchers, and collectors are authoritative. If docs disagree, follow the implementation and fix the nearest English guide.
3. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening or reviewing a PR or changing review, sweep, or merge policy. Sweep labels: [PR sweep labels](.github/workflows/README.md#pr-sweep-labels).
4. Klaud Cold (GitHub login: `butter-robot-infx`) or `claude/*` image-bump work follows the [candidate instructions](.github/klaud-candidate-prompt.md) and the relevant `.claude/commands/` entry.
5. Model-invoked skills live canonically in `.agents/skills/` (`.claude/skills/` holds compatibility symlinks); add or update them there. User-invoked procedures, such as Klaud workflows and [ingest recovery](.claude/commands/recover-failed-ingest.md), live in `.claude/commands/`.

The Python project is `inferencex-e2e/` (`pyproject.toml`, `uv.lock`, `.python-version`). Run `uv` from there, or use `uv run --project inferencex-e2e` from the root.

## PRs, issues, and commits

- **PR and issue titles MUST be bilingual:** `<English title> / <中文标题>`, e.g. `[Klaud Cold] Remove SWE-bench Lite eval / [Klaud Cold] 移除 SWE-bench Lite 评测`. Keep prefixes on both halves. Fix English-only titles before review or merge.
- PR and issue bodies and human-authored PR comments keep English visible and put natural Simplified Chinese in one collapsed `<details><summary>中文</summary>` section. Leave code, commands, logs, model names, SKUs, flags, and identifiers untranslated. The CODEOWNER sign-off template is English-only. See [translation terminology](.github/AGENT_OPERATIONS.md#translation-terminology).
- **When a request conflicts with a repo rule, follow the rule and say so** in your reply and in the PR description: name the rule and what you did instead (for example, no fallback default, no history comment, no repo-scanning test).
- **Descriptions are high signal.** Lead with the problem, the change, and why it matters; keep risks, breaking changes, and unresolved failures visible. Put boilerplate (AI disclosure, change-type lists, checklists) in closed `<details>` blocks after the summary. Report validation only from real integration or end-to-end runs, with a run link; collapse supporting evidence; omit local-check inventories and empty or pending sections. Keep running appropriate checks. See [PR descriptions](CONTRIBUTING.md#pr-descriptions).
- Every PR body includes a collapsed `<details><summary>AI model disclosure</summary>` block naming each contributing model (including delegated agents) and its role, copying the identifier the runtime exposes; never guess one. Tool names are not models. If the exact model is unavailable, state that it could not be verified; human-only PRs state `No AI used`. Keep it current when another model edits the PR.
- Commit messages are conventional English. Contributor docs are English-only except READMEs; keep existing `README_zh.md` files in sync and preserve their language switchers; add no other translations.

## Cross-repo changes

- Pareto logic changes update both InferenceX and InferenceX-app with matching regression tests and cross-linked PRs.
- `power_model/` changes also update the InferenceX-app TypeScript port, landing InferenceX first; follow the app's [sync procedure](https://github.com/SemiAnalysisAI/InferenceX-app/blob/master/AGENTS.md#power-model--ts-port-and-upstream-python-must-stay-in-sync) and list its steps in the PR description.
- `inferencex-e2e/infx/results/power/thresholds.json` changes follow the same procedure: the app copies it at its power-model pin to show the validity thresholds.

## Code style

- Follow the nearest existing pattern. Python uses typed signatures and strict Pydantic schemas; YAML uses kebab-case fields.
- Python under `inferencex-e2e/infx/` uses all stable Ruff rules (exclusions in `infx/ruff.toml`), line length 100, and the Ruff formatter; CI's Lint job fails on any finding. Run the [local checks](#local-checks) before pushing Python changes and fix findings where practical; justified exceptions use inline `# noqa: CODE`, never file-wide ignores.
- Shared benchmark behavior that runs inside serving containers belongs in `inferencex-e2e/infx/bench/` as stdlib-only, Python 3.10 compatible commands (`python3 -m infx.bench <command>`) configured by env vars or flags. Bash entrypoints stay thin shims.
- Facts about a benchmark point that more than one package reads (scenario kinds, result names, hardware labels, KV offload rules, row identity) belong in `inferencex-e2e/infx/core/` as pure functions and constants. That package is stdlib-only, imports nothing else from `infx`, and stays Python 3.7 compatible, because workflows run `python3 -m infx.results.result_filename` on the runner's own Python.

### Bash (mandatory)

Applies to active Bash scripts and shell embedded in workflows and recipes; leave deprecated code alone unless asked.

- **Configuration flows from the caller.** Workflows, master configs, runtime profiles, and launchers supply configuration explicitly; receiving scripts validate it and never silently choose defaults.
- **No fallback defaults** for caller-supplied configuration: no `${VAR:-default}`, `${VAR:=default}`, colon-free forms, or equivalent "if unset, assign" logic. A missing input is a caller error and must fail clearly. Pass `false` and `0` explicitly too.
- **Validate inputs with `check_env_vars`** from `inferencex-e2e/benchmarks/check_env.sh` (sourcing only defines it). Group required inputs near the top, after sourcing it; validate path-specific inputs on entering that path. It rejects missing and empty values and lists every missing name. Do not duplicate it or remove its safe handling of unset variables.
- **No nounset:** no `set -u`, `set -o nounset`, `set -euo pipefail`, or `bash -u`. Keep other options such as `set -eo pipefail`.
- **Preserve precedence and forwarding.** Apply caller settings before recipe overrides and forward required inputs across container or job boundaries; never replace a supported override with an unconditional assignment.
- Deliberate optional inputs, runtime-derived values, and unset-safe internal probes are fine; they never license fallback configuration.

### Comments (mandatory, every file)

- No header comments describing a file, topology, config, recipe, override, or section.
- No history: how code evolved, what it replaced, where it came from, or past results. Git and `perf-changelog.yaml` are the record.
- Only technical explanation of a specific line or block: why a value was chosen, or context the code cannot show (hardware quirk, upstream bug, measured failure). One short line is the norm; never restate the code.

## Tests

**A test must run the real implementation on concrete inputs and assert on what it computes, returns, writes, or raises.** Tests that read source text, parse code structure, grep the repo, pin checked-in config, are tautological, reimplement the code, test fixtures, are smoke-only, or duplicate a covered branch must be deleted. Before adding or approving a test, answer:

1. What line does it run, and what bug would make it fail?
2. Would it still pass if the code were rewritten with identical behavior?
3. Would it fail because someone added a recipe, bumped an image tag, or reworded a comment?
4. Does an existing test already reach this branch?

Full rules: [test quality](CONTRIBUTING.md#test-quality).

## Local checks

Run from `inferencex-e2e/`:

```bash
uv sync --locked --all-extras --group test
uvx --exclude-newer PT12H ruff@latest check --fix infx
uvx --exclude-newer PT12H ruff@latest format infx
uv run --locked --all-extras --group test python -m pytest -c pyproject.toml infx/tests/ -n 4 --dist worksteal
```

Run the focused test path first. Use `--extra workflows` for GitHub integrations and `--extra results` for result tooling. Update dependencies with `uv add` or `uv lock --upgrade-package NAME`. Workflow changes run the [Zizmor CI command](.github/workflows/zizmor.yml) with online checks; do not weaken its policy. Schema and generator checks do not prove serving behavior: run the exact config, inspect its generated fields, then collect smoke, sweep, and eval evidence.

A test that reads a path listed in `infx/tests/data-roots.txt` needs `@pytest.mark.repo_data`, and `conftest.py` fails it without one. CI runs only those tests for a pull request that changes nothing but those paths, and runs every other test with the paths deleted.

## Benchmark invariants (non-negotiable)

- Every priority-scheduled self-hosted job requests exactly one `nodes:N` label (physical Slurm nodes; single-node is `nodes:1`, multi-node forwards `node-count`). A queued job without the label is ineligible for priority scheduling, and labels cannot be added later; fix the branch and dispatch again.
- A change that alters what any benchmark runs needs a `perf-changelog.yaml` entry for the affected config keys; the entry triggers result collection. Refactors, recipe moves, and docs need none. `python -m infx.matrix.changed --base origin/main` (from `inferencex-e2e/`) lists affected config and recipe keys; if it lists none, add no entry. It does not see script or launcher code, so judge script and launcher changes by what they run.
- `perf-changelog.yaml` is append-only and byte-sensitive: preserve every existing byte and separator, append only at the tail, and resolve conflicts only with the [changelog conflict helper](.github/workflows/README.md#changelog-conflict-recovery). One PR has at most one block (listing one or more `config-keys`); revise it rather than adding another. New entries are English-only (the bilingual rules do not apply); leave historical entries unchanged.
- Use `append-only: true` when a PR only adds points to an existing curve and rerunning the curve would waste cluster time. Existing points, the image, and any shared logic that can affect them must stay unchanged; otherwise use a regular entry and rerun the full curve. See [append-only](CONTRIBUTING.md#adding-points-to-the-latest-curve-with-append-only). To add points to an unmerged parent PR's curve, see [stacking](CONTRIBUTING.md#stacking-append-only-points-on-an-unmerged-parent-pr).
- **`main` never runs sweeps.** A PR with a changelog entry needs an accepted `/use <run_id>` before merge, or its results are never ingested. Merge with `infx.workflows.merge_with_reuse` (add `--run-id <id>` when the accepted run is on a commit a force push removed, e.g. a rebuilt stacked append-only PR), except external PRs (pin their `e2e-tests.yml` run explicitly), ingest-recovery PRs (merge directly, per the [recovery command](.claude/commands/recover-failed-ingest.md)), and retirement-only PRs (all new entries have `retired: true`; merge directly after review and checks, with no `/use` or database ingest). Empty or mixed changelogs are not retirement-only. See [`/use`](CONTRIBUTING.md#reusing-your-prs-green-sweep-at-merge-with-use).
- Before adding an AgentX model, check `legacy` in the [harness policy](inferencex-e2e/configs/agentx-harness-versions.yaml). Use the listed `model-prefix` and preserve its pin even before the first config (MiniMax M4: `minimaxm4`). Only unlisted prefixes use the latest 1.1.x patch (at least 1.1.1).
- Multi-node srt-slurm changes update the recipe and matching master config together. srt-slurm recipes, fixed-sequence and AgentX, are fragments: the binder supplies image, model, precision, and sequence lengths, and `inferencex-e2e/configs/srt-recipes/` supplies `benchmark.type` and `benchmark.command`; never set those in a recipe. Rows of one design share a `*-variants.yaml` ([recipe guide](inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/RECIPES.md)).
- `framework` in `*-master.yaml` is the base engine only (`vllm`, `sglang`, `trt`, `atom`, ...); never `dynamo-*`, `*-disagg`, `llmd-*` or similar. Declare disaggregation with `disagg: true` and routers (SMG, vllm-router, Dynamo, atomesh, llm-d) with `router:`. Only the models grandfathered in the [framework key policy](inferencex-e2e/docs/MODELS.md#framework-key-policy) keep composite values.
- Benchmarks create no new directories under `/workspace`, and root containers leave no root-owned files in shared AMD runner workspaces.

## Launchers and hooks

- Launch only through `python -m infx.launch`; add no shell launchers. Cluster facts go in the cluster's `clusters:` record, workload rules in named policy tables; drivers never branch on a cluster id. Retiring a cluster removes its label, record, and policy rows in one PR.
- srt-slurm host-setup hooks only check or prepare hosts: they never run benchmarks, tune engines, patch containers, or hide failures.
- AgentX throughput launches run with every reasoning and tool-call parser off, on every engine and frontend; evals (`EVAL_ONLY` or `RUN_EVAL`) keep the recipe's parsers. The binder enforces this in [`output_parsers.py`](inferencex-e2e/infx/srt_slurm/output_parsers.py) and overrides recipe settings, so keep the parsers evals need in recipes and never strip or re-add them in launchers. Omission is not always off: vLLM's Rust frontend needs `none`, and SMG and TokenSpeed need `plain`/`passthrough`.
- Never hard-code synthetic acceptance lengths; use the measured [golden curves](inferencex-e2e/infx/golden_al_distribution/README.md#using-golden-curves-in-srt-slurm-runs) (agentic speculative evals also run the [acceptance gate](inferencex-e2e/infx/evals/EVALS.md#speculative-acceptance-gate)).

## Deprecating benchmark configs

Delete retired configs, recipes and assets in one PR; never archive. See [deprecating configs](CONTRIBUTING.md#deprecating-benchmark-configs).

See also: [config fields](inferencex-e2e/configs/CONFIGS.md), [GitHub operations](.github/AGENT_OPERATIONS.md), [workflows](.github/workflows/README.md), [launcher flow](inferencex-e2e/docs/launcher.md), [evals](inferencex-e2e/infx/evals/EVALS.md), [AgentX replay](inferencex-e2e/docs/agentx-standalone.md), [AgentX harness versions](inferencex-e2e/docs/agentx-harness-versions.md), and [ingest recovery](.claude/commands/recover-failed-ingest.md).
