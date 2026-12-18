# AgentX harness versions

Add a new model without editing [the policy](../configs/agentx-harness-versions.yaml).
Every unlisted `model-prefix` uses `~=1.1.1`, the latest 1.1.x release from 1.1.1 onward.
New recipes and hardware for a listed prefix keep its exact `legacy` pin across all jobs.
To opt out a new prefix, add it under `legacy` with a quoted exact constraint such as `"==1.0.14"`.

PR CI compares legacy pins with the base revision and asks uv to resolve each distinct constraint.
Removing or changing a pin fails CI. A deliberate migration requires maintainer approval,
a change to the guard and a perf-changelog.yaml entry for all affected AgentX config keys.

The launcher sets `AGENTX_HARNESS_VERSION` from the workspace policy. Recipes cannot
override it. The client rejects missing or malformed constraints. Compare the constraint in
`job_event.json` (`versions.agentx_harness`) with the installed release in `client_packages.txt`.
