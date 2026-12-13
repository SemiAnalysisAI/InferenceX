from __future__ import annotations

from pathlib import Path

import pytest

from infx.results.agentic.backends.dynamo_vllm import DynamoVllmBackend
from infx.results.agentic.backends.sglang import SglangBackend
from infx.results.agentic.backends.vllm import VllmBackend
from infx.results.agentic.artifacts import (
    find_server_log_paths,
    load_server_log_head,
)
from infx.results.agentic.server_metrics import compute_server_metrics


def test_kv_cache_pool_tokens_from_server_log_missing() -> None:
    assert VllmBackend.kv_cache_pool_tokens_from_server_log(None) is None
    assert VllmBackend.kv_cache_pool_tokens_from_server_log("") is None
    assert VllmBackend.kv_cache_pool_tokens_from_server_log("INFO no kv cache line") is None
    assert SglangBackend.kv_cache_pool_tokens_from_server_log(None) is None
    assert SglangBackend.kv_cache_pool_tokens_from_server_log("") is None
    assert SglangBackend.kv_cache_pool_tokens_from_server_log("INFO no kv cache line") is None


def test_kv_cache_pool_tokens_sums_bare_lines() -> None:
    log = "\n".join(
        [
            "INFO GPU KV cache size: 1,234,567 tokens",
            "INFO GPU KV cache size: 2,000,000 tokens",
        ]
    )

    assert VllmBackend.kv_cache_pool_tokens_from_server_log(log) == 3_234_567


def test_kv_cache_pool_tokens_from_sglang_per_rank_lines() -> None:
    log = "\n".join(
        [
            "[2026-06-23 01:10:14 DP0 TP0 EP0] max_total_num_tokens=1000",
            "[2026-06-23 01:10:14 DP1  TP1\tEP1] max_total_num_tokens=1200",
            "[2026-06-23 01:10:14 DP1 TP1 EP1] max_total_num_tokens=1200",
        ]
    )

    assert SglangBackend.kv_cache_pool_tokens_from_server_log(log) == 2200


def test_kv_cache_pool_tokens_from_sglang_counts_each_dp_rank_once() -> None:
    # SGLang logs the pool on TP rank 0 only, once per PP stage; repeats of a DP rank count once.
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
    # SGLang prints no TP tag when tp_size is 1.
    pp_only = "\n".join(
        f"[2026-11-27 04:51:54 PP{pp} PID293872{pp}] max_total_num_tokens=5886848, "
        for pp in range(4)
    )

    assert SglangBackend.kv_cache_pool_tokens_from_server_log(log) == 2200
    assert SglangBackend.kv_cache_pool_tokens_from_server_log(tp_only) == 1000
    assert SglangBackend.kv_cache_pool_tokens_from_server_log(dp_pp) == 2000
    assert SglangBackend.kv_cache_pool_tokens_from_server_log(pp_only) == 5_886_848


def _node_log(dist_init_addr: str | None, *lines: str, attn_dp_size: int = 1) -> str:
    server_args = {"dist_init_addr": dist_init_addr, "dp_size": 1, "attn_dp_size": attn_dp_size}
    return "\n".join([f"[2026-11-12 11:44:35] {server_args=}", *lines])


_A = "10.30.1.56:8300"
_B = "10.30.1.206:8300"


@pytest.mark.parametrize(
    ("server_logs", "expected"),
    [
        pytest.param(
            [
                _node_log(_A, "[2026-11-12 11:53:23 PP0 TP0 EP0] max_total_num_tokens=22736384, "),
                _node_log(_A, "[2026-11-12 11:53:46 PP1 TP0 EP0] max_total_num_tokens=22736384, "),
            ],
            22_736_384,
            id="pp-stages-on-different-nodes",
        ),
        pytest.param(
            [
                f"[2026-11-12 11:44:35] server_args=ServerArgs(dp_size=1, dist_init_addr='{_A}')\n"
                f"[2026-11-12 11:53:23 PP{pp} TP0 EP0] max_total_num_tokens=22736384, "
                for pp in range(2)
            ],
            22_736_384,
            id="pp-stages-on-different-nodes-serverargs-form",
        ),
        pytest.param(
            [
                _node_log(
                    _A,
                    "[2026-11-27 05:00:50 DP0 TP0 EP0 PID1894743] max_total_num_tokens=3481536, ",
                    attn_dp_size=8,
                ),
                _node_log(_A, attn_dp_size=8),
            ],
            27_852_288,
            id="dp-attention-on-two-nodes",
        ),
        pytest.param(
            [
                _node_log(_A, "[2026-11-12 10:51:07 TP0] max_total_num_tokens=17055744, "),
                _node_log(_A),
                _node_log(_B, "[2026-11-12 10:51:12 TP0] max_total_num_tokens=16102400, "),
                _node_log(_B),
            ],
            33_158_144,
            id="two-tp-engines-on-two-nodes-each",
        ),
        pytest.param(
            [
                _node_log(None, "[2026-11-27 04:51:54 PP0 PID2938722] max_total_num_tokens=5886848, "),
                _node_log(_A, "[2026-11-27 04:56:15 TP0 PID3063681] max_total_num_tokens=3289216, "),
                _node_log(_A),
            ],
            9_176_064,
            id="single-node-prefill-and-multi-node-decode",
        ),
    ],
)
def test_dynamo_sglang_kv_capacity_counts_each_engine_once(
    server_logs: list[str], expected: int
) -> None:
    _, nested, _ = compute_server_metrics(
        {"metrics": {"sglang:num_requests_total": {"series": []}}},
        framework="dynamo-sglang",
        records=[],
        server_logs=server_logs,
    )

    assert nested["kv_cache"]["gpu_total_tokens"] == expected


# A Dynamo sidecar scrapes a 32-rank DP-attention decode engine on its leader node only.
_LEADER_ONLY_SCRAPE = {
    "sglang:max_total_num_tokens": {
        "type": "gauge",
        "series": [
            {
                "endpoint_url": "http://10.3.10.60:6100/metrics",
                "labels": {"dp_rank": str(rank), "tp_rank": str(rank), "engine_type": "decode"},
                "stats": {"max": 107622656.0},
            }
            for rank in range(4)
        ],
    }
}


@pytest.mark.parametrize(
    ("metrics", "server_logs", "expected"),
    [
        pytest.param(
            _LEADER_ONLY_SCRAPE,
            [_node_log(_A, "[2026-11-28 15:10:02 DP0 TP0 EP0] max_total_num_tokens=107622656, ", attn_dp_size=32)],
            3_443_924_992,
            id="leader-only-scrape-with-node-log",
        ),
        pytest.param(_LEADER_ONLY_SCRAPE, [], None, id="leader-only-scrape-without-node-log"),
        pytest.param(
            {},
            [_node_log(None, "[2026-11-27 04:56:15 TP0 PID3063681] max_total_num_tokens=3289216, ")],
            3_289_216,
            id="empty-scrape",
        ),
    ],
)
def test_dynamo_sglang_kv_capacity_comes_from_sglang_node_logs_only(
    metrics: dict, server_logs: list[str], expected: int | None
) -> None:
    _, nested, warnings = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-sglang", records=[], server_logs=server_logs
    )

    assert nested["kv_cache"]["gpu_total_tokens"] == expected
    assert any("needs a node log" in warning for warning in warnings) == (expected is None)


def test_dynamo_sglang_dynamo_only_scrape_keeps_frontend_metrics_and_log_capacity() -> None:
    metrics = {
        "dynamo_frontend_input_sequence_tokens": {"series": [{"stats": {"total": 1000}}]},
        "dynamo_frontend_cached_tokens": {"series": [{"stats": {"total": 250}}]},
        "dynamo_component_router_kv_hit_rate": {"series": [{"stats": {"avg": 0.5}}]},
    }
    _, nested, warnings = compute_server_metrics(
        {"metrics": metrics},
        framework="dynamo-sglang",
        records=[],
        server_logs=[_node_log(None, "[2026-11-27 04:56:15 TP0 PID3063681] max_total_num_tokens=3289216, ")],
    )

    assert nested["cache"]["frontend_cache_hit_rate"] == 0.25
    assert nested["cache"]["router_kv_hit_rate"] == 0.5
    assert nested["tokens"]["prompt_total"] == 1000
    assert nested["kv_cache"]["gpu_total_tokens"] == 3_289_216
    assert not warnings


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

    assert DynamoVllmBackend().gpu_kv_capacity_tokens({}, [load_server_log_head(worker_log)]) == 11_500_000


def test_find_server_log_paths_includes_sglang_worker_logs_of_every_cluster(tmp_path: Path) -> None:
    result_dir = tmp_path / "logs" / "agentic" / "conc_128"
    result_dir.mkdir(parents=True)
    server_log = result_dir / "server.log"
    worker_logs = [
        tmp_path / "logs" / "watchtower-node_prefill_w0.out",
        tmp_path / "logs" / "im-gb300-r03-c004_decode_w0.out",
    ]
    ignored = tmp_path / "logs" / "benchmark.out"
    server_log.write_text("server")
    for worker_log in worker_logs:
        worker_log.write_text("worker")
    ignored.write_text("ignored")

    paths = find_server_log_paths(result_dir, "dynamo-sglang")

    assert server_log in paths
    assert all(worker_log in paths for worker_log in worker_logs)
    assert ignored not in paths


def test_load_server_log_head_missing_and_sanitized(tmp_path: Path) -> None:
    missing = tmp_path / "missing.log"
    assert load_server_log_head(missing) is None

    server_log = tmp_path / "server.log"
    server_log.write_bytes(b"abc\x00def")

    assert load_server_log_head(server_log) == "abcdef"
