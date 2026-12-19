import json

from cotbridge.metrics import Metrics, RateMeter


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_rate_is_averaged_over_complete_seconds() -> None:
    clock = Clock()
    meter = RateMeter(clock)
    assert meter.rate() == 0.0
    for step in range(200):  # 5 Hz for 40 s
        clock.now = 100 + step / 5
        meter.tick()
        if step >= 5:
            assert meter.rate() == 5.0
    clock.now += 60
    assert meter.rate() == 0.0


def test_render_has_every_series_before_anything_happens() -> None:
    text = Metrics().render().decode()
    for series in (
        'cotbridge_messages_sent_total{kind="detection"} 0.0',
        'cotbridge_messages_dropped_total{reason="network"} 0.0',
        "cotbridge_send_rate_hz 0.0",
        "cotbridge_gps_fix_age_seconds NaN",
        "cotbridge_nmea_errors_total 0.0",
    ):
        assert series in text


def test_latency_histogram_clamps_clock_steps() -> None:
    metrics = Metrics()
    metrics.sent("self", latency=0.02)
    metrics.sent("self", latency=-5.0)
    sample = metrics.registry.get_sample_value
    assert sample("cotbridge_send_latency_seconds_count", {"kind": "self"}) == 2
    assert sample("cotbridge_send_latency_seconds_sum", {"kind": "self"}) == 0.02


def test_fix_age() -> None:
    clock = Clock()
    metrics = Metrics(clock)
    assert metrics.fix_age is None
    metrics.fix_received()
    clock.now += 3
    assert metrics.fix_age == 3


def test_snapshot_is_json_ready_and_has_percentiles() -> None:
    clock = Clock()
    metrics = Metrics(clock)
    assert metrics.snapshot()["latency_seconds"] == {"self": None, "detection": None}
    for milliseconds in range(1, 101):
        metrics.sent("self", latency=milliseconds / 1000)
    metrics.nmea_errors.inc()
    clock.now += 7
    stats = json.loads(json.dumps(metrics.snapshot(), allow_nan=False))
    assert stats["latency_seconds"]["self"] == {"p50": 0.05, "p95": 0.095}
    assert (stats["uptime_seconds"], stats["nmea_errors"]) == (7, 1)
