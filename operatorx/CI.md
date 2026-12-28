# OperatorX GitHub Actions

[OperatorX Sweep](../.github/workflows/operatorx-sweep.yml) runs on `workflow_dispatch` only (pull requests run just the hosted planner).

| GPU | Runner label | GPUs / node | Image platform | Result cluster |
| --- | --- | ---: | --- | --- |
| H100 | `cluster:h100-dsxe` (default) | 8 | `linux/amd64` | `h100_dgxc_8x` |
| H200 | `cluster:h200-dgxc` | 8 | `linux/amd64` | `h200_dgxc_8x` |
| B200 | `cluster:b200-nscale` | 8 | `linux/amd64` | `b200_nscale_8x` |
| B300 | `cluster:b300-dsxe` | 8 | `linux/amd64` | `b300_dsxe_8x` |
| GB200 | `cluster:gb200-nv` | 4 | `linux/arm64` | `gb200_nvl72_4x` |
| GB300 | `cluster:gb300-nv` | 4 | `linux/arm64` | `gb300_nvl72_4x` |
| MI300X | `cluster:mi300x-amd` | 8 | `linux/amd64` | `mi300x_amds_8x` |
| MI325X | `cluster:mi325x-amd` | 8 | `linux/amd64` | `mi325x_amds_8x` |
| MI355X | `cluster:mi355x-amds` | 8 | `linux/amd64` | `mi355x_8x` |

## Dispatch

```bash
gh workflow run operatorx-sweep.yml --repo SemiAnalysisAI/InferenceX \
  --ref <branch> -f runner=cluster:h100-dsxe -f backends=vllm \
  -f testlists=gemm_deepseek_v4 -f world_sizes=1 -f ingest=false
```

- Inputs: `runner`, `backends` (`vllm`; AMD also `torch` and, for `attn_minimax_m3` and `attn_kimi_k3` on MI300X, `kevinwang_gfx9`), `testlists`, `mode` (`timing` | `counters`), `world_sizes` (1, 2, 4, 8), `chunk_size` (1-4000), `recovery_run_id`, `ingest` (default true; `false` for test runs).
- `mode=counters`: each op once under Nsight Compute (NVIDIA) or rocprofv3 (AMD, 12 passes: use a smaller `chunk_size`); raw files in `results/counters/`; latencies perturbed.
- Testlists: `testlists/official/` are ingested. `testlists/dev/` (`gemm_perf`, `smoke_parallel`) check the harness, and `testlists/deprecated/` holds models that get no new data (`gemm_deepseek_r1`, `gemm_kimi_k2`, `gemm_minimax_m2_5`); a run is ingested only if every testlist it names is in `official/`, whatever `ingest` says. Quick check: `testlists=gemm_perf`, `chunk_size=50`. Dispatch `attn_*` testlists apart from gemm / moe ones.

## Execution contract

- Planning: shards per backend image and InferenceX recipe (`recipes.py`: image, launch env, `vllm serve` args). A layer's ladder (its cases differing only in `m`, `tokens` or the attention `batch`) stays in one process, which builds the layer once and times every size on it. A shard holds up to `chunk_size` cases and about 30 minutes of estimated work; it runs one part per `parallel` split in turn, and each part runs as many process groups side by side as the node has GPUs for (8 single-device processes on an 8-GPU node, 4 at tp2, ...), each on its own GPUs with its own layers (`mode=counters`: one split and one process group per shard). At most 256 shards; a case with no recipe runs on the image InferenceX serves the backend with on that hardware (`containers.toml` only where it serves none). Digest-pinned images import by digest (InferenceX's `enroot_uri`).
- One exclusive Slurm node per shard (GB200/GB300: one 4-GPU tray, no world size 8); 45 min allocation, 70 min job.
- Image: digest resolved at planning, imported with enroot on the allocated node, cached by image + digest + arch; a tag that moved since planning fails the shard.
- Ranks: one process per GPU of the split's world size, env:// rendezvous; runner settings from CollectiveX's platform registry overlaid by `platforms.json`.
- Results: rows checkpointed after each op; unsupported cases stay visible as rows, errors or zero successful rows fail the shard; artifacts `operatorx-manifest-<run_id>` and `operatorx-shard-<run_id>-<attempt>-<shard>`; ingested into the OperatorX database unless `ingest=false`.
- Cleanup: cancellation and the `always()` step cancel the allocation and keep partial results; after a failed cleanup, rerun one shard with `recovery_run_id`.

## Local tests

```bash
uv run --no-project --python 3.12 --with pytest --with pyyaml --with torch --with numpy \
  python -m pytest operatorx/tests/ -q
```
