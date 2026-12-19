"""Prometheus metrics, and the state behind ``/healthz``."""

import math
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Final

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

_RATE_WINDOW_S: Final = 10
_LATENCY_SAMPLES: Final = 1000


class RateMeter:
    """Average events per second over the last ten complete seconds."""

    def __init__(self, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._monotonic = monotonic
        self._start = int(monotonic())
        self._buckets: deque[tuple[int, int]] = deque()

    def tick(self) -> None:
        second = int(self._monotonic())
        count = 0
        if self._buckets and self._buckets[-1][0] == second:
            count = self._buckets.pop()[1]
        self._buckets.append((second, count + 1))
        self._expire(second)

    def rate(self) -> float:
        now = int(self._monotonic())
        self._expire(now)
        seconds = min(_RATE_WINDOW_S, now - self._start)
        if seconds == 0:
            return 0.0
        return sum(count for second, count in self._buckets if second < now) / seconds

    def _expire(self, now: int) -> None:
        while self._buckets and self._buckets[0][0] < now - _RATE_WINDOW_S:
            self._buckets.popleft()


class Metrics:
    """Everything the bridge measures about itself.

    Uses its own registry rather than the global one, so instances (and tests) are independent.
    """

    def __init__(
        self, monotonic: Callable[[], float] = time.monotonic, *, has_detector: bool = False
    ) -> None:
        self._monotonic = monotonic
        self._frames = RateMeter(monotonic) if has_detector else None
        self._started_at = monotonic()
        self._last_fix_at: float | None = None
        self._recent_latency: dict[str, deque[float]] = {
            kind: deque(maxlen=_LATENCY_SAMPLES) for kind in ("self", "detection")
        }
        self._rate = RateMeter(monotonic)
        self.registry = CollectorRegistry()

        self._sent = Counter(
            "cotbridge_messages_sent",
            "CoT events handed to the network",
            ["kind"],
            registry=self.registry,
        )
        self._dropped = Counter(
            "cotbridge_messages_dropped",
            "CoT events not sent",
            ["reason"],
            registry=self.registry,
        )
        # NMEA times have 10 ms resolution, so latencies of kind "self" read up to 10 ms high.
        self._latency = Histogram(
            "cotbridge_send_latency_seconds",
            "Time from observation (GPS epoch or video frame) to UDP send",
            ["kind"],
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.nmea_errors = Counter(
            "cotbridge_nmea_errors", "NMEA sentences rejected", registry=self.registry
        )
        Gauge(
            "cotbridge_send_rate_hz",
            f"CoT events sent per second, averaged over {_RATE_WINDOW_S} s",
            registry=self.registry,
        ).set_function(self._rate.rate)
        Gauge(
            "cotbridge_gps_fix_age_seconds",
            "Time since the last GPS fix (NaN before the first)",
            registry=self.registry,
        ).set_function(lambda: float("nan") if self.fix_age is None else self.fix_age)

        if self._frames is not None:
            Gauge(
                "cotbridge_detector_fps",
                f"Video frames processed per second, averaged over {_RATE_WINDOW_S} s",
                registry=self.registry,
            ).set_function(self._frames.rate)
        self.detector_failures = Counter(
            "cotbridge_detector_failures",
            "Times the camera or detector stopped and had to be restarted",
            registry=self.registry,
        )

        # Create the series now, so that they read 0 rather than being absent.
        for kind in ("self", "detection", "delete"):
            self._sent.labels(kind)
        for reason in ("network", "rate_limit"):
            self._dropped.labels(reason)

    @property
    def fix_age(self) -> float | None:
        """Seconds since the last GPS fix, or ``None`` before the first."""
        return None if self._last_fix_at is None else self._monotonic() - self._last_fix_at

    def fix_received(self) -> None:
        self._last_fix_at = self._monotonic()

    @property
    def detector_fps(self) -> float | None:
        """Frames processed per second, or ``None`` if there is no detector."""
        return None if self._frames is None else self._frames.rate()

    def frame_processed(self) -> None:
        if self._frames is not None:
            self._frames.tick()

    def sent(self, kind: str, latency: float | None = None) -> None:
        self._sent.labels(kind).inc()
        self._rate.tick()
        if latency is not None:
            # A wall clock stepped backwards by NTP must not produce a negative latency.
            latency = max(0.0, latency)
            self._latency.labels(kind).observe(latency)
            self._recent_latency[kind].append(latency)

    def dropped(self, reason: str) -> None:
        self._dropped.labels(reason).inc()

    def snapshot(self) -> dict[str, Any]:
        """Return everything the map page displays, JSON-ready."""
        return {
            "uptime_seconds": self._monotonic() - self._started_at,
            "gps_fix_age_seconds": self.fix_age,
            "detector_fps": self.detector_fps,
            "send_rate_hz": self._rate.rate(),
            "latency_seconds": {
                kind: _percentiles(samples) for kind, samples in self._recent_latency.items()
            },
            "sent": _counts(self._sent, "kind"),
            "dropped": _counts(self._dropped, "reason"),
            "nmea_errors": self._total("cotbridge_nmea_errors_total"),
            "detector_failures": self._total("cotbridge_detector_failures_total"),
        }

    def _total(self, name: str) -> int:
        return int(self.registry.get_sample_value(name) or 0)

    def render(self) -> bytes:
        """Render the Prometheus text format."""
        return generate_latest(self.registry)


def _counts(counter: Counter, label: str) -> dict[str, int]:
    return {
        sample.labels[label]: int(sample.value)
        for metric in counter.collect()
        for sample in metric.samples
        if sample.name.endswith("_total")
    }


def _percentiles(samples: deque[float]) -> dict[str, float] | None:
    """Return the nearest-rank p50 and p95, or ``None`` without samples."""
    if not samples:
        return None
    ordered = sorted(samples)
    return {
        f"p{percent}": ordered[math.ceil(len(ordered) * percent / 100) - 1] for percent in (50, 95)
    }
