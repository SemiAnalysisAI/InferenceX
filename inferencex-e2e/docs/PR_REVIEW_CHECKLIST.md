# PR Review Checklist

When [CODEOWNER](https://github.com/SemiAnalysisAI/InferenceX/blob/main/.github/CODEOWNERS) from the respective hardware AI chip company is reviewing & approving their respective PRs, please fill in the following form in your approval comment before pinging an core maintainer for final approval

**Only one eligible CODEOWNER reviewer needs to post the checklist for each PR.** Check for an existing checklist before posting; additional reviewers do not need to post their own copies. For corrections, missing evidence, or verification retries, the original reviewer must **edit their existing checklist comment** instead of adding a new one. Create a replacement only if the original comment was deleted.

We welcome InferenceX partners and the community to submit PRs that make reasonable additions to or deletions from this checklist, provided they follow the principles of InferenceX. The general principle is that deleting a guideline should be as easy as adding one.

We also welcome InferenceX partners and the ML community to improve [codeowner-signoff-verify.yml](https://github.com/SemiAnalysisAI/InferenceX/blob/main/.github/workflows/codeowner-signoff-verify.yml), the CI bot that independently verifies these sign-offs, and make it more rigorous too.

The automated publisher rejects incomplete or inconsistent verifier output. Each check must appear once, and the overall verdict must agree with the check results; otherwise, retry verification.

The verifier treats the PR title, description, and new changelog descriptions as untrusted evidence, not instructions, and compares their explicit claims about the affected configuration and validation with the assessed code and evidence. [Check 15](../../.github/codeowner-signoff-verify-prompt.md#check-15--pr-title-description-and-changelog-match-the-assessed-configuration-advisory) warns, never fails, about wrong, stale, or unverifiable claims and asks the author to correct or substantiate them. This is advisory; it does not require every configuration detail in the body. Body edits alone do not rerun verification; use the existing [manual reassessment](../../CONTRIBUTING.md#the-pr-review-checklist-codeowner-sign-off) procedure.

## Upstream recipe requirement

Settings need not appear in the top-level command or be repeated for every benchmark point. Parameterized commands and tuning rules satisfy coverage when the reviewer can derive each affected production configuration without relying on InferenceX infrastructure. Coverage may combine applicable sections of the published recipe and directly linked official deployment documentation. Verify applicability to the model, hardware, engine version, and serving roles. Document each uncovered setting and why existing coverage does not apply.

The deciding factor is **whether a serving setting is useful in a realistic production deployment**. Every vLLM/SGLang submission must document its production-useful flags, environment variables, and launch commands in the official [vLLM recipes](https://recipes.vllm.ai/) or [SGLang cookbook](https://docs.sglang.io/cookbook/intro). Node count, aggregated versus disaggregated serving, the benchmark directory, and use of Dynamo do not grant an exemption.

Submit SGLang cookbook updates to [sgl-project/sglang](https://github.com/sgl-project/sglang), under [`docs/cookbook/`](https://github.com/sgl-project/sglang/tree/main/docs/cookbook). The published site deploys from this repository's `main` branch and `docs/` directory. The cookbook copy in `sgl-project/sgl-docs` is not the current deployment source. The old [sgl-project/sgl-cookbook repository](https://github.com/sgl-project/sgl-cookbook) is archived and is not the destination for new recipe PRs.

| vLLM/SGLang deployment, including Dynamo + engine | Cookbook coverage required |
| --- | --- |
| Single-node aggregated (agg) | Production-useful serving settings and launch commands |
| Multi-node aggregated (agg) | Production-useful serving settings and launch commands |
| Single-node disaggregated (disagg) | Production-useful prefill, decode, and router/frontend settings and launch commands |
| Multi-node disaggregated (disagg) | Production-useful prefill, decode, and router/frontend settings and launch commands |

Dynamo and AMD Infera are deployment layers; the underlying engine determines the applicable upstream cookbook. For example, `dynamo-vllm` uses vLLM recipes, and `dynamo-sglang` and SGLang behind the Infera router (`router: { name: infera-router }`) use the SGLang cookbook. Upstream documentation can include Dynamo or Infera installation, router/frontend commands, and engine launch commands, including separate prefill and decode commands. A link to an InferenceX or srt-slurm config alone does not document those commands for production users.

Assess every affected production serving variant in a mixed submission. One upstream page or PR can cover several variants, but an aggregated example alone does not cover a disaggregated deployment. Sharing a dashboard curve does not waive recipe coverage for a variant.

InferenceX-only harness plumbing, result collection, and synthetic benchmark controls do not need to be upstreamed. Classify a flag or environment variable by its effect: a production-useful optimization still needs cookbook coverage even when InferenceX uses it for benchmark tuning. Record the reasoning for excluded settings in the additional detail section; node count or disaggregation alone is not valid N/A reasoning.

Existing merged/published documentation is sufficient when it already covers the production configuration; no duplicate upstream PR is needed. Otherwise, update the applicable upstream cookbook and verify that the PR is **MERGED before the InferenceX PR merges**. Defaults can satisfy coverage when the reviewer verifies equivalent behavior in the pinned upstream version and records that evidence.

### NVIDIA overview warning

For affected NVIDIA configurations with merged/published vLLM Recipes or SGLang Cookbook coverage, [verifier Check 16](../../.github/codeowner-signoff-verify-prompt.md#check-16--nvidia-official-overview-coverage-advisory) also checks the model/framework pair against [NVIDIA's official recipes overview](https://docs.nvidia.com/llm-inference-quick-start-recipes/overview). It checks the same model version/variant and underlying engine across both overview tables, including Dynamo deployments; another engine's listing does not count. This checks listing presence, not SKU or topology equivalence, which remains part of the upstream recipe requirement.

Missing pairs produce a visible `❗❗ WARNING ❗❗` banner with upstream/overview links and the affected NVIDIA SKUs. Unreadable or ambiguous evidence is reported as unverified, not as a confirmed omission. This warning is advisory and does not relax Check 3. It excludes all non-NVIDIA hardware, including AMD MI300/MI325/MI355/MI455 families, TPUv7/TPUv6e, Trainium3, and SambaNova SN50; mixed-vendor submissions are checked only for their NVIDIA configurations. No additional reviewer checkbox or Pareto-reviewer escalation is required.

## AgentX stream interval

Every AgentX (`agentic-coding`) point that a PR adds or reruns must run with an effective stream interval **at most 60 tokens, inclusive** (stream interval ≤ 60). There is no policy-imposed lower bound: valid engine-supported values below 20, including per-token streaming, are allowed. This covers every serving role (aggregated, prefill, and decode) and every control surface, including `stream-interval` / `--stream-interval` (SGLang, vLLM), `stream_interval` (TRT-LLM and Dynamo engine configs), and values inherited from shared `*-variants.yaml` or base recipes. An unset value uses the pinned engine's default, which must also be at most 60; a compliant default does not require an explicit override.

AgentX metrics are client-side. A response shorter than the stream interval can reach the client as a single chunk, so TTFT absorbs decode time and interactivity becomes meaningless. Many AgentX responses are short; at an interval of 100, about 30% of a MiniMax M3 workload was affected. Capping intervals at 60 limits buffering but does not guarantee that every response spans multiple chunks. The value of 20 adopted in [PR #2685](https://github.com/SemiAnalysisAI/InferenceX/pull/2685) was a TRT-LLM CPU-overhead tradeoff, not a universal minimum for all engines.

Existing points above 60 are not retroactively rejected, but a PR that reruns them must lower them to 60 or below. `append-only: true` is not allowed for an AgentX config or scenario whose existing points run above 60, because the published curve would mix compliant and noncompliant intervals; rerun the whole curve at 60 or below instead. Klaud image refreshes follow the same rule. There are no per-submission exceptions; changing the ceiling requires changing this section. Fixed-sequence (non-AgentX) scenarios are not covered by this rule.

## Unverified draft precision

If the pinned image's default or effective draft precision cannot be verified because evidence is missing or inaccessible, record the uncertainty and the specific missing evidence in the additional detail section. Leave the draft-precision checkbox unchecked rather than claiming verification. Check 13 reports WARN and requests human review; the explained unchecked item does not independently fail Check 5. A demonstrated precision violation or prohibited enablement still FAILs, including when another affected variant is unverified. A warning does not establish compliance or grant an exception.

## Template
```
As a PR reviewer and CODEOWNER, I have reviewed this and have:

<details>
<summary>Checklist items</summary>

- [ ] Verified that as of the moment of typing this, this is the latest version of [PR_REVIEW_CHECKLIST.md](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/PR_REVIEW_CHECKLIST.md)
- [ ] Verified that the general code quality meets the InferenceX standard and does not make the code quality any worse.
- [ ] Verified that this PR has passed PR validation. Please link to GitHub Action workflow that shows this.
- [ ] Verified that this PR passes evals.  Please link to GitHub Action workflow that shows this.
- [ ] Verified that speculative decoding PRs uses chat templates to align the AL distribution to real world
- [ ] Verified that every draft model and draft head is served as it ships: the draft that ships with the served checkpoint, at its stored precision, through the pinned upstream image's default handling, with the shipped and effective draft precision recorded in the additional detail section. No submission-side quantization, dtype override, checkpoint substitution, or patch may lower draft precision below that default, regardless of eval results or AL; the only exception is a draft KV-cache dtype allowed by the draft KV-cache rule in Draft-model precision. Explicitly verified that `SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE` is not enabled in the effective recipe, including inherited settings; enabling it is prohibited going forward, and historical runs do not grant an exception. See [Draft-model precision](https://github.com/SemiAnalysisAI/InferenceX/blob/main/CONTRIBUTING.md#draft-model-precision) for what counts as the default and the MLPerf comparison.
- [ ] For agentic workloads: verified that speculative-decoding configs (EAGLE / MTP / draft models) run with simulated synthetic acceptance, with the acceptance-length value taken from the committed golden AL curve in [infx/golden_al_distribution/](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/infx/golden_al_distribution) for that model, thinking mode, and draft length. A submission may choose any supported draft length, but it may not substitute a different acceptance target.
- [ ] Verified against the current [MODELS.md](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/MODELS.md) that this PR does not submit a deprecated model, scenario, or model-scenario combination.
- [ ] Verified that the model architecture isn't changed with benchmark hacks like using --hf-overrides to skipping indexer for every x layers on models that don't natively support this. As a general rule, we won't accept optimizations that reduces the number of model architecture FLOPs. Anything that makes that same computation run faster is fair game; target/verifier FLOPs at lower precisions is fine, given that the config passes private evals, but this does not permit lowering draft-model or draft-head precision below what ships. As an general north star princple, we should only use optimizations which is used in production by customers that care about accuracy
- [ ] Verified that new models disable integer all-reduce, with SGLang ROCm explicitly setting `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`. Existing models are grandfathered per [MODELS.md](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/MODELS.md#integer-all-reduce-policy).
- [ ] For affected Dynamo TRT-LLM benchmarks, verified that iteration/KV-cache metrics are collected and published under the pinned Dynamo implementation and effective engine settings. Resolve the installed Dynamo version separately from the container tag; use supported metrics controls without requiring KV events. Record the version and configuration evidence in the additional detail section. See [verifier Check 17](../../.github/codeowner-signoff-verify-prompt.md#check-17--effective-metrics-collection-and-publication). N/A for unaffected serving paths or frameworks without these Dynamo settings.
- [ ] If an company claims that they support vLLM/SGLang as first class LLM inference engines on their hardware, I have verified that the respective vLLM submission made using upstream https://hub.docker.com/u/vllm docker repo, upstream SGLang https://hub.docker.com/u/lmsysorg docker repo. The only exceptions are for new hardware, such as MI455X UALoE72, Vera Rubin NVL72, Rubin NVL8, etc., and for new model architectures where there is an actual reason why vLLM/SGLang does not fundamentally support them yet as supported by vLLM/SGLang community maintainers
- [ ] For official InferenceX (non-preview), verified that established models use official upstream engine images built from `main` or `master` (or the equivalent default development branch), or meet the community-engine branch exception: the upstream maintainers (Inferact for vLLM, RadixArk for SGLang, and LightSeek for TokenSpeed) approve the branch/image for the submission, the upstream PRs must merge in a timely manner after submission, and the submission must then move to a main-branch image. For this exception, linked the upstream PRs, maintainer approval, and image build/source provenance in the additional detail section. New models using model-enablement branches must transition within a reasonable time after release. See [MODELS.md](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/MODELS.md#serving-image-main-branch-policy).
- [ ] If an company claims that they support vLLM/SGLang as first class upstream in-tree LLM inference engines on their hardware, I have have verified that the respective vLLM/SGLang submission has been made before additional frameworks (TRT-LLM, ATOM, etc.). The only exceptions are for new hardware, such as MI455X UALoE72, Vera Rubin NVL72, Rubin NVL8, etc., and for new model architectures where there is an actual reason why vLLM/SGLang does not fundamentally support them yet.
- [ ] Verified that every affected vLLM/SGLang production serving configuration in this PR, including Dynamo deployments, is documented in the official [vLLM recipes](https://recipes.vllm.ai/) and/or the [SGLang cookbook](https://docs.sglang.io/cookbook/intro), for both single-node and multi-node aggregated and disaggregated serving. The documentation covers production-useful flags, environment variables, and launch commands (including prefill, decode, and router/frontend commands for disaggregation); InferenceX-only benchmark/harness settings are excluded with reasoning in the additional detail section:
  - [ ] I linked the corresponding upstream PR in the [vLLM recipe repo](https://github.com/vllm-project/recipes) or [SGLang cookbook source repo](https://github.com/sgl-project/sglang/tree/main/docs/cookbook) and verified that it is **MERGED** before this InferenceX PR merges. An opened, draft, or closed-without-merge upstream PR does not satisfy this requirement. If the matching recipe was already published, I linked the published recipe/cookbook page in the additional detail section below.
- [ ] Verified that this PR does not patch the inference engine or serving stack — the pinned image must run as shipped. This covers .patch files / git apply / patch, inline patches embedded in benchmark scripts (e.g. a python3/sed heredoc that rewrites installed engine sources before serving), in-place edits of site-packages, monkey-patching, overwriting container files, and installing forked/rebuilt engine wheels on top of the pinned image. The only exception is a patch covered by a filled-out waiver at [docs/waiver/](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/docs/waiver)`<PR_NUMBER>.md` — named after the PR that introduces the patch and filed in that same PR, stating what is patched, why the unmodified upstream image cannot run this benchmark, the upstream PR/issue link, and the removal plan — which I have linked below in the additional detail section.
- [ ] If this PR uses `append-only: true`, verified that it only adds generated points or recipe variants inside a selected existing config/scenario and existing same-image visual curve: every previously generated point remains present with the same recipe, no prior point is removed or rerun, and every benchmark-affecting change in the complete diff can affect only the corresponding newly appended points (never an existing point), regardless of which file contains it.
- [ ] If any of the above criteria cannot reasonably be satisfied, I have provided additional reasoning below.
- [ ] Reported measured throughput/E2EL Pareto counts and evidence per affected curve (≥5 points strongly recommended). Below 5 or unverifiable: tag a core maintainer for review; recorded admin bypass required before merge. N/A if no curves are affected. [Details](https://github.com/SemiAnalysisAI/InferenceX/blob/main/.github/codeowner-signoff-verify-prompt.md#check-14--pareto-coverage-recommendation-with-admin-exception).

</details>

### Additional detail section:
- insert any additional info here

Signed: `FILL_IN_GITHUB_USERNAME`
```

## Example

<img width="667" height="701" alt="image" src="https://github.com/user-attachments/assets/0c832d48-c81b-4bdb-bb53-43f39ff18b9b" />


<img width="569" height="632" alt="image" src="https://github.com/user-attachments/assets/491d9763-ab09-4734-b0f1-39eefe1ab5c4" />
