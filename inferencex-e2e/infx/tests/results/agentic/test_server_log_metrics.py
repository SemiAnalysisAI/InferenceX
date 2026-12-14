from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from infx.results.agentic.backends import detect_backend, sglang, vllm
from infx.results.agentic.artifacts import (
    find_server_log_paths,
    load_server_log_head,
)


def test_kv_cache_pool_tokens_from_server_log_missing() -> None:
    assert vllm.kv_cache_pool_tokens_from_server_log(None) is None
    assert vllm.kv_cache_pool_tokens_from_server_log("") is None
    assert vllm.kv_cache_pool_tokens_from_server_log("INFO no kv cache line") is None
    assert sglang.kv_cache_pool_tokens_from_server_log(None) is None
    assert sglang.kv_cache_pool_tokens_from_server_log("") is None
    assert sglang.kv_cache_pool_tokens_from_server_log("INFO no kv cache line") is None


def test_kv_cache_pool_tokens_sums_bare_lines() -> None:
    log = "\n".join(
        [
            "INFO GPU KV cache size: 1,234,567 tokens",
            "INFO GPU KV cache size: 2,000,000 tokens",
        ]
    )

    assert vllm.kv_cache_pool_tokens_from_server_log(log) == 3_234_567


def test_kv_cache_pool_tokens_from_sglang_per_rank_lines() -> None:
    log = "\n".join(
        [
            "[2026-06-23 01:10:14 DP0 TP0 EP0] max_total_num_tokens=1000",
            "[2026-06-23 01:10:14 DP1  TP1\tEP1] max_total_num_tokens=1200",
            "[2026-06-23 01:10:14 DP1 TP1 EP1] max_total_num_tokens=1200",
        ]
    )

    assert sglang.kv_cache_pool_tokens_from_server_log(log) == 2200


def test_kv_cache_pool_tokens_from_sglang_counts_each_dp_rank_once() -> None:
    # Every TP/EP rank of a DP rank logs that DP rank's pool.
    log = "\n".join(
        [f"[2026-12-01 10:00:00 DP0 TP{tp} EP{tp}] max_total_num_tokens=1000" for tp in range(4)]
        + [f"[2026-12-01 10:00:00 DP1 TP{tp} EP{tp}] max_total_num_tokens=1200" for tp in range(4, 8)]
    )
    tp_only = "\n".join(f"[2026-12-01 10:00:00 TP{tp}] max_total_num_tokens=1000" for tp in range(8))
    # SGLang prefixes PP (and MOE_DP) between DP and TP.
    dp_pp = "\n".join(
        f"[2026-12-01 10:00:00 DP{dp} PP{pp} TP{dp}] max_total_num_tokens=1000"
        for dp in range(2)
        for pp in range(2)
    )

    assert sglang.kv_cache_pool_tokens_from_server_log(log) == 2200
    assert sglang.kv_cache_pool_tokens_from_server_log(tp_only) == 1000
    assert sglang.kv_cache_pool_tokens_from_server_log(dp_pp) == 2000


@given(
    st.dictionaries(st.integers(0, 3), st.integers(1, 10**6), min_size=2, max_size=4),
    st.data(),
)
def test_sglang_kv_pool_sums_each_dp_rank_once_however_its_tag_is_spaced(pools, data) -> None:
    gaps = st.text(" \t", min_size=1, max_size=3)
    lines = [
        f"[2026-06-23 01:10:14 DP{dp}{data.draw(gaps)}TP{tp}{data.draw(gaps)}EP{tp}] "
        f"max_total_num_tokens={tokens}"
        for dp, tokens in pools.items()
        for tp in range(data.draw(st.integers(1, 4)))
        for _ in range(data.draw(st.integers(1, 2)))
    ]
    log = "\n".join(data.draw(st.permutations(lines)))
    assert sglang.kv_cache_pool_tokens_from_server_log(log) == sum(pools.values())


@pytest.mark.parametrize(
    ("server_args", "expected"),
    [
        ("ServerArgs(tp_size=4, dp_size=4)", 4000),
        ("{'tp_size': 2, 'dp_size': 1, 'attn_dp_size': 2}", 2000),
        ("{'tp_size': 4, 'dp_size': 4, 'attn_dp_size': 1}", 4000),
        ("{'tp_size': 4, 'dp_size': 2, 'attn_dp_size': 2}", 4000),
        ("{'tp_size': 8, 'moe_dp_size': 8, 'dp_size': 1, 'attn_dp_size': 1}", 1000),
    ],
)
@pytest.mark.parametrize("rank_tags", ["TP0 EP0", "DP0 TP0 EP0"])
def test_kv_cache_pool_tokens_scales_the_one_logged_rank_by_dp_rank_count(
    server_args: str, expected: int, rank_tags: str
) -> None:
    # SGLang logs the pool once, from TP0, so the other DP ranks' pools are not in the log.
    log = "\n".join(
        [
            f"[2026-12-10 03:00:00] server_args={server_args}",
            f"[2026-12-10 03:01:00 {rank_tags}] max_total_num_tokens=1000, chunked_prefill_size=4096",
        ]
    )

    assert sglang.kv_cache_pool_tokens_from_server_log(log) == expected


def test_dynamo_vllm_uses_vllm_server_log_capacity_parser(tmp_path: Path) -> None:
    worker_log = tmp_path / "watchtower-worker.out"
    worker_log.write_text(
        "\n".join(
            [
                "INFO (EngineCore_DP0 pid=100) GPU KV cache size: 5,000,000 tokens",
                "INFO (EngineCore_DP1 pid=101) GPU KV cache size: 6,500,000 tokens",
            ]
        )
    )

    dynamo_vllm = detect_backend({}, "dynamo-vllm")
    assert dynamo_vllm.gpu_kv_capacity_tokens({}, [load_server_log_head(worker_log)]) == 11_500_000


def test_find_server_log_paths_includes_multinode_watchtower_logs(tmp_path: Path) -> None:
    result_dir = tmp_path / "logs" / "agentic" / "conc_128"
    result_dir.mkdir(parents=True)
    server_log = result_dir / "server.log"
    worker_log = tmp_path / "logs" / "watchtower-node_prefill_w0.out"
    ignored = tmp_path / "logs" / "benchmark.out"
    server_log.write_text("server")
    worker_log.write_text("worker")
    ignored.write_text("ignored")

    paths = find_server_log_paths(result_dir)

    assert server_log in paths
    assert worker_log in paths
    assert ignored not in paths


def test_load_server_log_head_missing_and_sanitized(tmp_path: Path) -> None:
    missing = tmp_path / "missing.log"
    assert load_server_log_head(missing) is None

    server_log = tmp_path / "server.log"
    server_log.write_bytes(b"abc\x00def")

    assert load_server_log_head(server_log) == "abcdef"
