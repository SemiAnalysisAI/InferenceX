# B300 Ergo vLLM profile: method and decision rule

Branch `dnm/b300-ergo-vllm-profile`. Kernel analysis only: throughput from a run on this branch is
not a result and must not be published.

## What runs

`benchmarks/single_node/srt-slurm-recipes/ergo/vllm/b300-fp4-mtp/agentic.yaml` unchanged except that
`override_tp8_c8`, `override_tp8_c32` and `override_tp8_c64` add `setup_script:
vllm-torch-profile-ergo-b300.sh` and a `profiler-config` that writes torch traces to `/logs/profile`.
Image, precision, flags, draft length and max-num-seqs are the published recipe's.

`benchmarks/multi_node/srt-slurm-recipes/configs/vllm-torch-profile-ergo-b300.sh` waits 480 s after
the first loaded poll, then takes four 2 s torch profiles per point while AgentX runs:

- Two decode windows: `num_requests_running >= 2`, no `num_requests_waiting`, and no
  `vllm:prompt_tokens_total` for 1.5 s, so no prefill step enters the window.
- Two prefill windows: opened when a 0.5 s poll sees 4096 prompt tokens, kept only if the window
  records at least 8192 prompt tokens, so a full 8192-token chunk is inside it.

Every window appends a JSON line to `/logs/profile/windows-<host>.jsonl` with running/waiting
before and after, prompt and generation tokens inside the window, `rows_before = running * 9`
(DSpark's 8 draft tokens plus the verified token) and the rank-0 trace bytes. Files from ranks 1-7
are deleted after each window.

Step time by rows: the Rust frontend prints only 10 s aggregates, with no per-step rows line, so the
row count comes from `/metrics` at the window edge and the per-step cost from the trace's step
boundaries. `stalls.py`'s client chunk medians are the cross-check.

## Decision rule, written before any trace is reviewed

Split each decode window's GPU kernel time into MoE (routed experts plus shared expert), attention
(global and sliding-window together), collectives (all-reduce, all-gather, boundary norms), and
unaccounted gaps. Percentages are of wall time inside the window, not of kernel time.

1. MoE at or above 45%: target the MoE path — MegaMoE launch and weight layout (vLLM #72649,
   #73564), shared-expert fusion, expert-parallel all-reduce for small steps (#78677).
2. Attention at or above 30%: target decode attention (#72980, #72751), but only if the window's
   rows are at most 64 (about 7 requests); above that the specialized paths do not apply (#73069,
   #78632) and the general attention path is the target.
3. Collectives plus boundary norms at or above 25%: target the TP8 collective fusion (#72158).
4. Unaccounted gaps at or above 20%: the step is launch- or host-bound; target launch fusion and
   graph coverage (#72370, #72412, #75300) before any kernel work.
5. No category at 40% or more, and (1)-(4) all below their thresholds: the step is balanced, so take
   the cheapest-to-A/B item from the merged list and re-profile rather than rewrite a kernel.
6. Prefill: if prefill steps account for 20% or more of sampled step time, or the run's stall share
   (17.3% at c64, run 51056691087) is prefill-blocked, the target is chunked-prefill and batching
   policy, not a kernel.

Order of work: apply the rule to c64 first (peak of the published curve, 41,555 tok/s/GPU, 28.8%
stall share), then c32 (27,632, 11.7%), then c8 (7,312, 1.8%). A point whose unaccounted share
exceeds 35% is a measurement problem, not a code target; re-take that point before choosing.
