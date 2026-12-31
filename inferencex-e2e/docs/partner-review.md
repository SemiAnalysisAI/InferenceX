# Check a partner's AgentX sweep offline

`infx.partner` checks an AgentX sweep that a partner ran on its own cluster, in the folder layout the partner's launcher wrote. It reads local files, uploads nothing and needs no GPU.

```bash
cd inferencex-e2e
uv run --locked python -m infx.partner /data/sweep --policy policy.yaml --output /data/review-1
```

It prints one line per finding and writes `report.json` and `curve.svg` into the new `--output` directory, which only your user can read.

| Exit code | Verdict | Meaning |
| --- | --- | --- |
| 0 | `PASS` | Every policy point is present and every finding passed. |
| 1 | `FAIL` | At least one finding failed; its line names the file and value. |
| 2 | | The policy or the sweep folder could not be read. |
| 3 | `INCOMPLETE` | Nothing failed, but a point is `PENDING` or a fact is `OPEN`. |

## What the partner sends

- Send the sweep's output folder as it is. Do not rename or reorder anything in it.
- Each point needs its AIPerf artifact folder: `profile_export_aiperf.json` and `profile_export.jsonl`, plus `server_metrics_export.csv` when the policy checks acceptance.
- Keep the server logs and launch records next to the points they served, so the reviewer's patterns can find them.
- For speculative decoding, add each endpoint's `/metrics` scrape from before and after the real-acceptance run.

The checker finds a point by its `profile_export_aiperf.json` at any depth and reads the concurrency from that file. A partner can run the same command on its first point before the rest of the sweep exists.

## Policy

The reviewer writes one YAML file per submission and can share it with the partner.

```yaml
model_prefix: mymodel
run:
  dataset: semianalysis_cc_traces_weka_062126
  duration: 3600
  random_seed: 42
  was_cancelled: false
points:
  - {concurrency: 1, gpus: 8}
  - {concurrency: 64, gpus: 8}
acceptance:
  engine: vllm
  golden: 3.28
  validation:
    - {before: "al/*/metrics_before.txt", after: "al/*/metrics_after.txt"}
evidence:
  - field: weights
    files: logs/*_w*.out
    pattern: "'model_tag': '\\S*snapshots/([0-9a-f]{40})'"
    expect: 0123456789abcdef0123456789abcdef01234567
  - field: engine build
    files: logs/fingerprint_*.json
    pattern: '"vllm": "([^"]+)"'
```

| Field | What the checker does with it |
| --- | --- |
| `model_prefix` | Looks up the harness release line in [agentx-harness-versions.yaml](../configs/agentx-harness-versions.yaml). A point that ran another line, or a release below the minimum, fails. |
| `run` | Compares each key with what AIPerf recorded for the dataset and the profiling phase, plus `was_cancelled`. |
| `points` | Lists the agreed sweep. `gpus` divides the throughput. A listed point with no artifacts is `PENDING`; an unlisted concurrency, or the same one twice, fails. |
| `acceptance` | Recomputes `AL = 1 + accepted draft tokens / verification steps` and requires it within 5% of `golden`, the limit of the [CI gate](../infx/bench/al_gate.py). Each point's AL comes from the counters in its `server_metrics_export.csv`; each `validation` entry is one real-acceptance run, whose `before` and `after` globs pair up in sorted order and are pooled over its endpoints. `engine` selects the counter names: `vllm`, `sglang`, `tokenspeed`, `trtllm` or `atom`. |
| `evidence` | Checks one fact per entry in the partner's own files, as described below. |

Every point is also held to the 10% failed-request limit of InferenceX's own AgentX runs. A point at or under it stays on the curve, and warmup requests do not count. A point fails when its `profile_export.jsonl` and its aggregate disagree on how many requests failed or completed.

## Evidence

Each entry names a fact, the files that state it and a pattern whose one capture group is the value.

- `files` is tried in the point's artifact folder, then in each parent up to the sweep folder. The nearest folder with a match is used, so logs of servers that several points share are found above those points.
- Every match on every line counts. The finding cites the first `file:line` of each distinct value, numbered as `grep -n` numbers lines.
- With `expect`, every stated value must equal it. Without `expect`, the files of a point must agree and the points must agree with each other.
- A value that differs is `FAIL`. No matching file, or no file that states the fact, is `OPEN`.
- Globs are relative to the sweep folder. A file reached through a link that leaves the folder is not read.

When a partner answers a flag, put the claimed value in `expect`, point `files` at the logs it names and rerun: the finding shows the line that supports or contradicts the answer. For a release check, set `expect` on the image and engine entries to the released digest and commit.

## What it does not check

Eval scores, numeric precision inside the kernels and the conversion of the partner's recipe into an InferenceX recipe stay with the reviewer.
