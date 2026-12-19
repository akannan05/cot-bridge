import asyncio
import xml.etree.ElementTree as ET
from datetime import UTC, datetime

import pytest

from cotbridge import transport
from cotbridge.metrics import Metrics
from cotbridge.track import TYPE_DETECTION, TYPE_SELF, Track
from cotbridge.transport import Publisher, RateLimiter

SELF = Track(
    uid="cotbridge-01",
    callsign="EDGE-1",
    cot_type=TYPE_SELF,
    lat=34.0,
    lon=-118.0,
    ce=5.0,
    course=90.0,
    speed=1.4,
    timestamp=datetime(2026, 12, 19, tzinfo=UTC),
)
DETECTION = Track(
    uid="det-1",
    callsign="person-1",
    cot_type=TYPE_DETECTION,
    lat=34.0,
    lon=-118.0,
    timestamp=datetime(2026, 12, 19, tzinfo=UTC),
)


class FakeSender:
    def __init__(self) -> None:
        self.events: list[ET.Element] = []
        self.up = True

    def send(self, datagram: bytes) -> bool:
        if self.up:
            self.events.append(ET.fromstring(datagram))
        return self.up


class FakeListener:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def on_track(self, track: Track, stale_seconds: float) -> None:
        self.calls.append(("track", track.uid))

    def on_delete(self, uid: str) -> None:
        self.calls.append(("delete", uid))


def make_publisher(
    sender: FakeSender,
    max_rate_hz: float = 1.0,
    metrics: Metrics | None = None,
    listener: FakeListener | None = None,
    delete_repeats: int = 0,
) -> Publisher:
    return Publisher(
        sender,
        metrics=metrics or Metrics(),
        listener=listener or FakeListener(),
        self_rate_hz=max_rate_hz,
        detection_rate_hz=max_rate_hz,
        self_stale_seconds=60,
        detection_stale_seconds=15,
        delete_repeats=delete_repeats,
    )


def test_rate_limiter_caps_a_fast_source() -> None:
    limiter = RateLimiter(2.0)
    allowed = sum(limiter.allow("a", i / 100) for i in range(1000))  # 100 Hz for 10 s
    assert 20 <= allowed <= 21


def test_rate_limiter_passes_a_jittery_source_at_exactly_the_limit() -> None:
    limiter = RateLimiter(1.0)
    assert all(limiter.allow("a", i + (0.02 if i % 2 else -0.02)) for i in range(100))


def test_rate_limiter_is_per_uid() -> None:
    limiter = RateLimiter(1.0)
    assert limiter.allow("a", 0)
    assert limiter.allow("b", 0)
    assert not limiter.allow("a", 0.1)


def test_rate_limiter_does_not_save_up_credit_while_idle() -> None:
    limiter = RateLimiter(1.0)
    limiter.allow("a", 0)
    assert [limiter.allow("a", 100 + i / 10) for i in range(5)] == [True] + [False] * 4


def test_detection_and_delete_events() -> None:
    sender, metrics, listener = FakeSender(), Metrics(), FakeListener()
    publisher = make_publisher(sender, metrics=metrics, listener=listener)
    publisher.publish_detection(DETECTION)
    publisher.publish_detection(DETECTION)  # rate limited
    publisher.delete(DETECTION)  # never rate limited
    assert [(e.get("type"), e.get("how")) for e in sender.events] == [
        ("a-u-G", "m-p"),
        ("t-x-d-d", "h-g-i-g-o"),
    ]
    stats = metrics.snapshot()
    assert stats["sent"] == {"self": 0, "detection": 1, "delete": 1}
    assert stats["dropped"] == {"network": 0, "rate_limit": 1}
    assert listener.calls == [("track", "det-1"), ("delete", "det-1")]


def _types_sent(publisher: Publisher, sender: FakeSender, seconds: float) -> list[str]:
    async def main() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(publisher.repeat_deletes(), seconds)

    asyncio.run(main())
    return [event.attrib["type"] for event in sender.events]


def test_deletes_are_repeated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport, "_DELETE_REPEAT_S", 0.02)
    sender, listener = FakeSender(), FakeListener()
    publisher = make_publisher(sender, listener=listener, delete_repeats=2)
    publisher.delete(DETECTION)
    assert len(sender.events) == 1  # The first one does not wait.
    assert _types_sent(publisher, sender, 0.3) == ["t-x-d-d"] * 3
    assert len({ET.tostring(event) for event in sender.events}) == 1
    assert listener.calls == [("delete", "det-1")]


def test_a_returning_object_is_not_deleted_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport, "_DELETE_REPEAT_S", 0.02)
    sender = FakeSender()
    publisher = make_publisher(sender, delete_repeats=2)
    publisher.publish_detection(DETECTION)
    publisher.delete(DETECTION)
    publisher.publish_detection(DETECTION)
    assert _types_sent(publisher, sender, 0.1) == ["a-u-G", "t-x-d-d", "a-u-G"]


def test_remaining_deletes_are_sent_at_shutdown() -> None:
    sender = FakeSender()
    publisher = make_publisher(sender, delete_repeats=2)
    publisher.delete(DETECTION)
    publisher.flush_deletes()
    publisher.flush_deletes()
    assert len(sender.events) == 3


def test_failed_sends_are_counted_but_still_shown_locally() -> None:
    sender, metrics, listener = FakeSender(), Metrics(), FakeListener()
    sender.up = False
    make_publisher(sender, metrics=metrics, listener=listener).publish_self(SELF)
    stats = metrics.snapshot()
    assert sum(stats["sent"].values()) == 0
    assert stats["dropped"] == {"network": 1, "rate_limit": 0}
    assert listener.calls == [("track", "cotbridge-01")]


def _run_heartbeat(publisher: Publisher, seconds: float) -> None:
    async def main() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(publisher.heartbeat(0.05), seconds)

    asyncio.run(main())


def test_heartbeat_repeats_the_last_position_marked_as_old() -> None:
    sender = FakeSender()
    publisher = make_publisher(sender, max_rate_hz=100)
    publisher.publish_self(SELF)
    _run_heartbeat(publisher, 0.13)

    assert len(sender.events) >= 2
    repeat = sender.events[-1]
    assert repeat.get("uid") == SELF.uid
    assert repeat.attrib["time"] > sender.events[0].attrib["time"]
    point = repeat.find("point")
    assert point is not None
    assert point.get("ce") == "9999999.0"
    assert repeat.find("detail/track") is None
    assert "GPS fix lost" in repeat.findtext("detail/remarks", "")


def test_heartbeat_is_silent_before_the_first_fix() -> None:
    sender = FakeSender()
    _run_heartbeat(make_publisher(sender), 0.12)
    assert sender.events == []


def test_heartbeat_does_not_report_lost_gps_when_only_the_network_is_down() -> None:
    sender = FakeSender()
    publisher = make_publisher(sender, max_rate_hz=100)

    async def main() -> None:
        heartbeat = asyncio.create_task(publisher.heartbeat(0.2))
        sender.up = False
        for _ in range(20):  # Fixes keep arriving for 0.4 s, but every send fails.
            publisher.publish_self(SELF)
            await asyncio.sleep(0.02)
        sender.up = True
        await asyncio.sleep(0.05)
        heartbeat.cancel()

    asyncio.run(main())
    assert sender.events == []
