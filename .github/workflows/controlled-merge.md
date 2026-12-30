# Controlled merge rollout

The [Controlled Merge workflow](release-merge.yml) is a single, explicit merge
entry point for regular, cross-PR recovery, and trusted external sweeps. It
does not change the Merge Ingest contract: publication still requires the
three immutable squash trailers and never guesses from mutable comments.
`/use` selects measurements; it does not authorize merging code.

## Run the read-only preflight

A maintainer selects a full PR head SHA and explicit source run and attempt in
the workflow dispatch on `main`, with `merge=false` (the default). For ordinary
non-changelog changes and retirement-only changes use run/attempt `0/0`.
The exact workflow dispatch commit is the required current main base. A
concurrent merge, changed head, changed synthetic merge commit, re-run,
unaccepted use request, missing/rejected staging, failed or pending check,
missing artifact or mismatched video coverage stops the workflow.

Same-repository publication PRs must already have passing
`check-changelog` and `reuse-sweep-gate` on the selected head. The source may
be from another PR; it need not belong to the target branch. External
sweeps must have the trusted dispatch identity artifact. This entry point
intentionally rejects incomplete sweeps and link-only historical corrections
until their release semantics are separately reviewed. It does not run new
GPU benchmarks. Any staging retries should use a fresh explicit `/use`
request, then wait for its own successful callback.

Candidate plan generation runs in a separate read-only job with no persistent
checkout credentials. As in existing Run Sweep, candidate configuration and
code affect its plan, so Core review of the exact code is essential. The
trusted validation and merge jobs never check out or execute candidate code.
They derive release scope separately from the candidate's immutable changelog
blobs, then validate the selected run, exact staging response, and (for video)
downloaded bundles using the existing video validator. A candidate plan cannot
downgrade a publication into a normal merge.

## Activate only after Core review

1. Review the workflow and its tests. Run the read-only preflight for a normal
   PR, a same-PR sweep, a cross-PR recovery and an external sweep, in an
   isolated repository before any production merge test. Keep
   `RELEASE_MERGE_ENABLED` unset until these pass.
2. Create the dedicated `release-merge` environment. Restrict deployments to
   `main`, require Core maintainer approval and prevent self-review. Install a
   dedicated GitHub App only on InferenceX, with minimum permissions for
   merging (contents write, pull requests read; verify whether workflow-file
   updates require additional permission in the sandbox). Store its App ID in
   `RELEASE_MERGE_APP_ID`, and its private key as an environment secret
   `RELEASE_MERGE_APP_PRIVATE_KEY`. Use no shared user PAT.
3. Keep the current Core/CODEOWNER and review rules in a **separate** ruleset
   and require the relevant status checks. The merge app must not bypass these
   review and status requirements. Verify the app can merge an approved
   non-release PR and an approved release PR, and that the latter dispatches
   Merge Ingest. A normal Actions `GITHUB_TOKEN` is not suitable: it suppresses
   the subsequent push-triggered workflow.
4. Create a separate `main` ruleset with Restrict updates and only the dedicated
   merge app on its bypass list. Check that human/API default squash attempts
   are blocked, including from admin identities not on this bypass list. Test
   in evaluation mode first where available, then activate after Core approval.
   Do not give the app bypass permission on the separate approval/check ruleset.
   Restriction affects **all** merges, including non-benchmark PRs.
5. Set `RELEASE_MERGE_ENABLED=true` only after the protected environment, App,
   and enforcement configuration are verified. To merge, dispatch the same
   exact inputs with `merge=true`; the protected environment requires explicit
   Core approval after the preflight. All requests are serialized. Revalidation
   runs just before the squash API call, which includes the expected head SHA.
   Default squash remains unsafe until the ruleset is active.

The gateway prevents missing or ambiguous reuse trailers on its release path.
It cannot make all future publishing failures impossible: artifact expiry,
source reruns concurrent with the merge, downstream database failures,
mappings, and service outages are still possible. In particular, never rerun
a pinned source between approval and publication. The GitHub merge API
atomically checks PR head, not main base or source attempt; the separate
exclusive merge ruleset and serialized gateway minimize the main-base race.
Existing Merge Ingest must remain fail-closed. Authors still verify the exact
merged commit's ingest and downstream publication before announcing results.

To roll back, disable `RELEASE_MERGE_ENABLED` and have Core review any ruleset
change; do not loosen the ingest pin check. Existing release history stays
unchanged.
