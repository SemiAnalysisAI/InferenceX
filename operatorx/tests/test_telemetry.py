import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from operatorx.runners.common import telemetry


def sample(t_ns=1, clock=1990, reasons=(), power=100.0, **extra):
    out = {"t_ns": t_ns, "sm_clock_mhz": clock, "power_w": power, "reasons": list(reasons)}
    out.update(extra)
    return out


class FakeProvider(telemetry._Provider):
    """Replays one script per start(); the last item stops the poll loop."""

    name = "fake"

    def __init__(self, scripts, *, rated_mhz=2000, cap_reasons=None):
        super().__init__()
        self.rated_mhz = rated_mhz
        self.cap_reasons = cap_reasons
        self.scripts = [list(script) for script in scripts]
        self._script_index = -1

    def start(self):
        self._script_index += 1
        super().start()

    def _sample(self):
        script = self.scripts[self._script_index]
        item = script.pop(0)
        if not script:
            self._stop.set()
        if isinstance(item, BaseException):
            raise item
        return item

    def _history(self, since_ns):
        return []


def run_script(monkeypatch, provider):
    monkeypatch.setattr(telemetry, "_INTERVAL_MS", 0.0)
    provider.start()
    assert provider._stop.wait(timeout=2), "scripted sampler did not finish"
    return provider.stop()


NVML_CAPS = {"SwPowerCap", "HwSlowdown"}


def test_envelope_reports_min_upper_middle_and_max():
    assert telemetry._envelope([3, 1, 2]) == {"min": 1, "p50": 2, "max": 3}
    # Even samples keep the upper middle value; this pins the current behavior.
    assert telemetry._envelope([10, 1, 5, 2]) == {"min": 1, "p50": 5, "max": 10}


def test_capped_needs_both_a_cap_reason_and_a_low_sm_clock():
    provider = FakeProvider([[]], rated_mhz=2000, cap_reasons=NVML_CAPS)

    low = sample(clock=1900, reasons=["SwPowerCap"])
    assert telemetry._summarize(provider, [low], {}, 1_000)["capped"] is True

    high = sample(clock=1990, reasons=["SwPowerCap"])
    assert telemetry._summarize(provider, [high], {}, 1_000)["capped"] is False

    no_reason = sample(clock=1900, reasons=[])
    assert telemetry._summarize(provider, [no_reason], {}, 1_000)["capped"] is False


def test_capped_filters_reasons_by_provider_like_nvml_vs_amd():
    nvml = FakeProvider([[]], rated_mhz=2000, cap_reasons=NVML_CAPS)
    amd = FakeProvider([[]], rated_mhz=2000, cap_reasons=None)

    nvml_sample = sample(clock=1900, reasons=["GpuIdle"])
    nvml_summary = telemetry._summarize(nvml, [nvml_sample], {}, 1_000)
    assert nvml_summary["capped"] is False
    assert nvml_summary["throttle_reasons"] == ["GpuIdle"]

    amd_sample = sample(clock=1900, reasons=["throttle_status=0x20"])
    amd_summary = telemetry._summarize(amd, [amd_sample], {}, 1_000)
    assert amd_summary["capped"] is True
    assert amd_summary["throttle_reasons"] == ["throttle_status=0x20"]

    # The same reason string does not cap an NVML provider, whose cap set is explicit.
    nvml_on_amd_reason = telemetry._summarize(nvml, [amd_sample], {}, 1_000)
    assert nvml_on_amd_reason["capped"] is False
    assert nvml_on_amd_reason["throttle_reasons"] == ["throttle_status=0x20"]


def test_capped_is_false_without_a_rated_clock_or_a_clock_sample():
    no_rated = FakeProvider([[]], rated_mhz=None, cap_reasons=NVML_CAPS)
    throttled = sample(clock=1000, reasons=["SwPowerCap"])
    assert telemetry._summarize(no_rated, [throttled], {}, 1_000)["capped"] is False

    provider = FakeProvider([[]], rated_mhz=2000, cap_reasons=NVML_CAPS)
    no_clock = {"t_ns": 1, "power_w": 100.0, "reasons": ["SwPowerCap"]}
    assert telemetry._summarize(provider, [no_clock], {}, 1_000)["capped"] is False


def test_avg_power_needs_energy_and_a_full_second_window():
    provider = FakeProvider([[]], rated_mhz=2000, cap_reasons=NVML_CAPS)

    full = telemetry._summarize(provider, [], {"energy_j": 15.0}, 2_000_000_000)
    assert full["counters"] == {"energy_j": 15.0, "avg_power_w": 7.5}

    short = telemetry._summarize(provider, [], {"energy_j": 15.0}, 999_999_999)
    assert short["counters"] == {"energy_j": 15.0}
    assert "avg_power_w" not in short["counters"]

    no_energy = telemetry._summarize(provider, [], {"throttle_sw_power_cap_ms": 5.0}, 2_000_000_000)
    assert no_energy["counters"] == {"throttle_sw_power_cap_ms": 5.0}
    assert "avg_power_w" not in no_energy["counters"]


def test_summary_keeps_existing_fields_and_envelopes():
    provider = FakeProvider([[]], rated_mhz=2000, cap_reasons=NVML_CAPS)
    samples = [
        sample(t_ns=1, clock=1990, power=100.04, source="driver"),
        sample(t_ns=2, clock=1950, power=120.06, reasons=["SwPowerCap"]),
        {"t_ns": 3, "sm_clock_mhz": None, "power_w": None, "reasons": []},
    ]

    summary = telemetry._summarize(provider, samples, {"energy_j": 10.0}, 1_000_000_000)

    assert summary["provider"] == "fake"
    assert summary["interval_ms"] == telemetry._INTERVAL_MS
    assert summary["n_samples"] == 3
    assert summary["window_ms"] == 1000.0
    assert summary["rated_sm_clock_mhz"] == 2000
    assert summary["power_w"] == {"min": 100.0, "p50": 120.1, "max": 120.1}
    assert summary["sm_clock_mhz"] == {"min": 1950, "p50": 1990, "max": 1990}
    assert summary["counters"] == {"energy_j": 10.0, "avg_power_w": 10.0}
    assert summary["throttle_reasons"] == ["SwPowerCap"]
    assert summary["capped"] is True
    assert summary["sample_errors"] == 0
    assert "first_sample_error" not in summary


def test_poll_counts_errors_and_remembers_only_the_first_type(monkeypatch):
    provider = FakeProvider(
        [[RuntimeError("boom"), ValueError("worse"), sample(power=120.0)]],
        rated_mhz=2000,
        cap_reasons=NVML_CAPS,
    )

    samples = run_script(monkeypatch, provider)

    assert samples == [sample(power=120.0)]
    assert provider.sample_errors == 2
    assert provider.first_sample_error == "RuntimeError"
    summary = telemetry._summarize(provider, samples, {}, 500_000)
    assert summary["sample_errors"] == 2
    assert summary["first_sample_error"] == "RuntimeError"
    assert summary["capped"] is False
    assert "boom" not in str(summary)


def test_poll_resets_error_state_between_windows(monkeypatch):
    provider = FakeProvider(
        [
            [RuntimeError("boom"), sample()],
            [sample(clock=1950, reasons=["SwPowerCap"])],
        ],
        rated_mhz=2000,
        cap_reasons=NVML_CAPS,
    )

    first = telemetry._summarize(provider, run_script(monkeypatch, provider), {}, 1_000)
    assert first["sample_errors"] == 1
    assert first["first_sample_error"] == "RuntimeError"

    second_samples = run_script(monkeypatch, provider)
    second = telemetry._summarize(provider, second_samples, {}, 1_000)
    assert second["sample_errors"] == 0
    assert "first_sample_error" not in second
    assert provider.first_sample_error is None
    assert second["capped"] is True


def test_all_failed_samples_surface_as_errors_not_as_capped(monkeypatch):
    provider = FakeProvider([[RuntimeError("x"), OSError("y")]])

    samples = run_script(monkeypatch, provider)
    summary = telemetry._summarize(provider, samples, {}, 1_000)

    assert samples == []
    assert summary["n_samples"] == 0
    assert summary["capped"] is False
    assert summary["sample_errors"] == 2
    assert summary["first_sample_error"] == "RuntimeError"


def make_measure_harness(monkeypatch, provider, medians, *, retries=3, retry_sleep_ms=2.0):
    sleeps = []
    values = iter(medians)
    monkeypatch.setattr(telemetry, "_provider", lambda: provider)
    monkeypatch.setattr(telemetry, "_DIR", None)
    monkeypatch.setattr(telemetry, "_INTERVAL_MS", 0.0)
    monkeypatch.setattr(telemetry, "_RETRIES", retries)
    monkeypatch.setattr(telemetry, "_RETRY_SLEEP_MS", retry_sleep_ms)
    op = types.SimpleNamespace(type="gemm", backend="vllm", args={})

    def time_once(sleep_s):
        sleeps.append(sleep_s)
        assert provider._stop.wait(timeout=2), "scripted sampler did not finish"
        return next(values)

    def run():
        return telemetry.measure(op, time_once)

    return run, sleeps


def test_measure_retries_capped_attempts_with_doubling_sleeps(monkeypatch):
    provider = FakeProvider(
        [
            [sample(power=111.0, clock=1900, reasons=["SwPowerCap"])],
            [sample(power=222.0, clock=1900, reasons=["SwPowerCap"])],
            [sample(power=80.0, clock=1990)],
        ],
        rated_mhz=2000,
        cap_reasons=NVML_CAPS,
    )
    run, sleeps = make_measure_harness(monkeypatch, provider, [120.0, 130.0, 90.0])

    median_us, summary = run()

    assert median_us == 90.0
    assert sleeps == [0.0, 0.002, 0.004]
    assert summary["attempts"] == 3
    assert summary["inter_kernel_sleep_ms"] == 4.0
    assert summary["capped"] is False
    assert summary["power_w"]["p50"] == 80.0
    assert summary["sample_errors"] == 0


def test_measure_stops_at_the_first_uncapped_attempt(monkeypatch):
    provider = FakeProvider(
        [
            [sample(power=111.0, clock=1900, reasons=["SwPowerCap"])],
            [sample(power=95.0, clock=1990)],
        ],
        rated_mhz=2000,
        cap_reasons=NVML_CAPS,
    )
    run, sleeps = make_measure_harness(monkeypatch, provider, [120.0, 100.0])

    median_us, summary = run()

    assert median_us == 100.0
    assert sleeps == [0.0, 0.002]
    assert summary["attempts"] == 2
    assert summary["inter_kernel_sleep_ms"] == 2.0
    assert summary["capped"] is False
    assert summary["power_w"]["p50"] == 95.0


def test_measure_keeps_the_lowest_median_after_exhausting_retries(monkeypatch):
    capped = [sample(power=111.0, clock=1900, reasons=["SwPowerCap"])]
    provider = FakeProvider(
        [
            capped,
            [sample(power=222.0, clock=1900, reasons=["SwPowerCap"])],
            [sample(power=80.0, clock=1900, reasons=["SwPowerCap"])],
            [sample(power=150.0, clock=1900, reasons=["SwPowerCap"])],
        ],
        rated_mhz=2000,
        cap_reasons=NVML_CAPS,
    )
    run, sleeps = make_measure_harness(monkeypatch, provider, [130.0, 90.0, 110.0, 140.0])

    median_us, summary = run()

    assert median_us == 90.0
    assert sleeps == [0.0, 0.002, 0.004, 0.008]
    assert summary["attempts"] == 4
    assert summary["inter_kernel_sleep_ms"] == 2.0
    assert summary["capped"] is True
    assert summary["power_w"]["p50"] == 222.0


def test_measure_surfaces_sampling_errors_in_its_summary(monkeypatch):
    provider = FakeProvider(
        [[RuntimeError("first"), sample(power=75.0, clock=1990)]],
        rated_mhz=2000,
        cap_reasons=NVML_CAPS,
    )
    run, sleeps = make_measure_harness(monkeypatch, provider, [50.0])

    median_us, summary = run()

    assert median_us == 50.0
    assert sleeps == [0.0]
    assert summary["attempts"] == 1
    assert summary["capped"] is False
    assert summary["sample_errors"] == 1
    assert summary["first_sample_error"] == "RuntimeError"
