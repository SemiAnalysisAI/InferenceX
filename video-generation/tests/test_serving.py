"""Hand-worked serving metrics; synthetic request timings, never GPU evidence."""

from evaluator.serving import _quantiles, settings, summarize


def sample_run():
    records = []
    for index in range(11):
        latency = index + 1
        start = index * 12
        records.append(
            {
                "slot_id": str(index),
                "phase": "measurement",
                "attempted": True,
                "status": "succeeded" if index < 10 else "failed",
                "outcome": "completed" if index < 10 else "provider_failed",
                "submit_to_media_seconds": latency if index < 10 else None,
                "media": {"valid": True, "video": {"duration_seconds": 8}} if index < 10 else None,
                "timing_window": {
                    "start_monotonic_seconds": start,
                    "transport_end_monotonic_seconds": start + latency,
                },
            }
        )
    return {
        "configuration": {"serving": settings(1)},
        "records": records,
        "measurement": {"wall_seconds": 132},
    }


def test_percentiles_throughput_and_failure_denominators():
    metrics = summarize(sample_run())
    latency = metrics["client_ready_latency_seconds"]
    assert latency["sample_count"] == 10
    assert latency["p50"] == 5.5
    assert latency["p90"] is None
    assert latency["p95"] is None
    assert latency["withheld"] == {
        "p90": {"reason": "sample_count_below_floor", "sample_floor": 29},
        "p95": {"reason": "sample_count_below_floor", "sample_floor": 59},
    }
    assert metrics["delivered_clip_seconds"] == 8
    assert metrics["valid_video_seconds"] == 80
    assert metrics["valid_video_seconds_per_second"] == 80 / 132
    assert metrics["outcomes"]["provider_failed"] == 1


def test_tail_percentiles_wait_for_a_sample_that_can_bound_them():
    # 1 - 0.9**29 = 0.953 and 1 - 0.95**59 = 0.952 are the first to reach 0.95.
    at_p90_floor = _quantiles(list(range(1, 30)))
    assert at_p90_floor["p90"] == 27
    assert at_p90_floor["p95"] is None
    assert list(at_p90_floor["withheld"]) == ["p95"]
    at_p95_floor = _quantiles(list(range(1, 60)))
    assert (at_p95_floor["p90"], at_p95_floor["p95"]) == (54, 57)
    assert at_p95_floor["withheld"] == {}


def test_clips_of_different_decoded_lengths_have_no_single_delivered_length():
    run = sample_run()
    run["records"][0]["media"]["video"]["duration_seconds"] = 7
    metrics = summarize(run)
    assert metrics["delivered_clip_seconds"] is None
    assert metrics["valid_video_seconds"] == 79


def test_each_replica_reports_its_own_clips_and_any_overlap():
    run = sample_run()
    run["configuration"]["serving"] = settings(2, replicas=2)
    for index, record in enumerate(run["records"]):
        record["replica"] = index % 2

    def per_replica():
        return [
            (r["valid_clip_count"], r["client_ready_p50_seconds"], r["peak_client_in_flight"])
            for r in summarize(run)["per_replica"]
        ]

    assert per_replica() == [(5, 5, 1), (5, 6, 1)]
    # Requests 0 and 2 of replica 0 run 0-1 s and 24-27 s; start the later one inside the first.
    run["records"][2]["timing_window"]["start_monotonic_seconds"] = 0.5
    assert per_replica() == [(5, 5, 2), (5, 6, 1)]
