# AgentX harness versions

Add a new model without editing [the policy](../configs/agentx-harness-versions.yaml).
Every unlisted `model-prefix` uses `~=1.1.3`, the latest 1.1.x release from 1.1.3 onward.
A prefix listed under `legacy` stays on the 1.0.x line across all jobs, new recipes and hardware
included: `~=1.0.15` installs the latest 1.0.x release from 1.0.15 onward.
To opt out a new prefix, add it under `legacy` with a quoted constraint such as `"~=1.0.15"`.
A prefix listed under `pinned` is held on the 1.1.x line by name (GLM-5.4: `glm5.4`), so it stays
there if `default` later moves to a newer line.

All are minimum versions and they only move up. PR CI compares `default` and every pinned or
legacy constraint with the base revision and asks uv to resolve each distinct constraint. A later patch
on the same release line passes: a patch release keeps scheduling, requests and client metrics
comparable. Lowering a version, removing a pinned or legacy entry or moving a prefix to another release line
fails CI. A deliberate change of that kind requires maintainer approval, a change to the guard and
a perf-changelog.yaml entry for all affected AgentX config keys.

The launcher sets `AGENTX_HARNESS_VERSION` from the workspace policy. Recipes cannot
override it. The client rejects missing or malformed constraints. Compare the constraint in
`job_event.json` (`versions.agentx_harness`) with the installed release in `client_packages.txt`.
