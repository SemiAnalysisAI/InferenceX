# AgentX harness versions

Each model's AgentX points install one minor series of `agentx-harness`. The minimum version is
set per master-config `model-prefix` in
[`configs/agentx-harness-versions.yaml`](../configs/agentx-harness-versions.yaml).

## Which version a model uses

- A model that had an AgentX config before Friday 2026-12-18 stays on `"1.0"`. These are
  `dsv41flash`, `ergo`, `glm5.2`, `glm5.3`, `glm5.3flash`, `kimik3.1`, `minimaxm31flash`,
  `musespark` and `qwen3.8next`.
- A model whose first AgentX config is added on or after 2026-12-18 uses `"1.1.1"` or greater.
- Do not move an existing model to another minor series unless a maintainer asks for it. The
  series changes what the model's benchmark runs, so the PR needs a `perf-changelog.yaml` entry
  covering every AgentX config key of that model.

## What a value means

A value is a quoted `major.minor` or `major.minor.patch`. It is the minimum version, and a job
installs the newest patch release of the same minor series:

| Value | Installs |
|---|---|
| `"1.0"` | the newest `1.0.x` |
| `"1.1.1"` | the newest `1.1.x` that is at least `1.1.1` |

Releases are listed at <https://github.com/SemiAnalysisAI/agentx-harness/releases>.

## Adding a model

Add the model's prefix to `configs/agentx-harness-versions.yaml` in the PR that adds its first
AgentX config:

```yaml
somemodel: "1.1.1"
```

## How it is enforced

- Master-config validation fails when a config with an `agentic-coding` scenario has a
  `model-prefix` without an entry, or when a value is not a quoted version.
- The launcher reads the file from the job's workspace and hands the minimum version to the
  benchmark client as `AGENTX_HARNESS_VERSION`. A launch fails before submitting when the prefix
  has no entry, and the client fails when the variable is unset. Recipes cannot set it.
- `job_event.json` records the minimum version in `versions.agentx_harness`. The exact release a
  job installed is in its `client_packages.txt`.
