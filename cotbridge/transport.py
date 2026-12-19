"""UDP delivery of CoT events: socket handling, per-uid rate limiting, heartbeat, deletes."""

import asyncio
import logging
import socket
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from ipaddress import IPv4Address
from typing import Protocol, Self

from cotbridge.cot import How, encode_delete, encode_track
from cotbridge.metrics import Metrics
from cotbridge.track import UNKNOWN_ACCURACY, Track

log = logging.getLogger(__name__)


class Sender(Protocol):
    def send(self, datagram: bytes) -> bool:
        """Send one datagram without blocking. Return whether it was handed to the network."""
        ...


class Listener(Protocol):
    """Told about every event published, for local display."""

    def on_track(self, track: Track, stale_seconds: float) -> None: ...

    def on_delete(self, uid: str) -> None: ...


class UdpSender:
    """Non-blocking IPv4 UDP sender for one multicast group or unicast host.

    When the kernel buffer is full the datagram is dropped, not queued: a late position is worse
    than a missing one, because the next update replaces it anyway.
    """

    def __init__(self, sock: socket.socket, address: tuple[str, int]) -> None:
        self._sock = sock
        self._address = address
        self._failing = False

    @classmethod
    async def open(cls, host: str, port: int, *, ttl: int, interface: str) -> Self:
        """Resolve ``host`` and open a socket.

        ``ttl`` and ``interface`` (the local IPv4 address to send from, ``0.0.0.0`` to let the
        OS choose) apply only if ``host`` is a multicast group.
        """
        loop = asyncio.get_running_loop()
        found = await loop.getaddrinfo(host, port, family=socket.AF_INET, type=socket.SOCK_DGRAM)
        address = (str(found[0][4][0]), port)

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setblocking(False)
            if IPv4Address(address[0]).is_multicast:
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, ttl)
                sock.setsockopt(
                    socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(interface)
                )
        except BaseException:
            sock.close()
            raise
        return cls(sock, address)

    def send(self, datagram: bytes) -> bool:
        try:
            self._sock.sendto(datagram, self._address)
        except OSError as error:  # Includes BlockingIOError: buffer full.
            if not self._failing:  # Log transitions only, not every message of an outage.
                log.warning("UDP send to %s:%d failing: %s", *self._address, error)
            self._failing = True
            return False
        if self._failing:
            log.info("UDP send to %s:%d recovered", *self._address)
            self._failing = False
        return True

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class RateLimiter:
    """Caps the long-run rate of each uid, tolerating timing jitter.

    Comparing against the previous send time alone would drop every other message of a source
    running exactly at the limit, whenever one arrived a millisecond early. Tracking the next
    *scheduled* slot, with half an interval of slack, avoids that.
    """

    def __init__(self, max_rate_hz: float) -> None:
        self._interval = 1.0 / max_rate_hz
        self._next_slot: dict[str, float] = {}

    def allow(self, uid: str, now: float) -> bool:
        slot = self._next_slot.get(uid, now)
        if now < slot - self._interval / 2:
            return False
        self._next_slot[uid] = max(now, slot) + self._interval
        return True

    def forget(self, uid: str) -> None:
        self._next_slot.pop(uid, None)


class Publisher:
    """Encodes tracks and sends them.

    The listener hears about events even when the network refuses them, so the local map keeps
    working while the link is down.
    """

    def __init__(
        self,
        sender: Sender,
        *,
        metrics: Metrics,
        listener: Listener,
        self_rate_hz: float,
        detection_rate_hz: float,
        self_stale_seconds: float,
        detection_stale_seconds: float,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sender = sender
        self._metrics = metrics
        self._listener = listener
        self._self_limiter = RateLimiter(self_rate_hz)
        self._detection_limiter = RateLimiter(detection_rate_hz)
        self._self_stale = self_stale_seconds
        self._detection_stale = detection_stale_seconds
        self._monotonic = monotonic
        self._last_self: Track | None = None
        self._last_self_at = 0.0

    def publish_self(self, track: Track) -> None:
        """Send the bridge's own position."""
        self._last_self = track
        # Recorded even if the send fails: the heartbeat reports lost GPS, not a lost network.
        self._last_self_at = self._monotonic()
        if self._allow(self._self_limiter, track):
            self._publish("self", track, How.GPS, self._self_stale)

    def publish_detection(self, track: Track) -> None:
        """Send a detected object."""
        if self._allow(self._detection_limiter, track):
            self._publish("detection", track, How.DERIVED, self._detection_stale)

    def delete(self, track: Track) -> None:
        """Tell viewers to remove a detected object. Never rate limited."""
        self._detection_limiter.forget(track.uid)
        self._listener.on_delete(track.uid)
        event = encode_delete(track, at=datetime.now(UTC), stale_seconds=self._detection_stale)
        self._send("delete", event)

    async def heartbeat(self, interval: float) -> None:
        """Keep the bridge's marker alive while no GPS fixes arrive. Runs until cancelled.

        The repeated position is marked as old, with unknown accuracy and no motion, so that it
        cannot be mistaken for a current fix.
        """
        while True:
            silent_for = self._monotonic() - self._last_self_at
            if self._last_self is None or silent_for < interval:
                remaining = interval if self._last_self is None else interval - silent_for
                await asyncio.sleep(remaining)
                continue
            repeat = replace(
                self._last_self,
                timestamp=datetime.now(UTC),
                ce=UNKNOWN_ACCURACY,
                le=UNKNOWN_ACCURACY,
                course=None,
                speed=None,
                remarks="GPS fix lost, last known position",
            )
            self._listener.on_track(repeat, self._self_stale)
            event = encode_track(repeat, how=How.GPS, stale_seconds=self._self_stale)
            self._send("self", event)
            self._last_self_at = self._monotonic()

    def _allow(self, limiter: RateLimiter, track: Track) -> bool:
        if limiter.allow(track.uid, self._monotonic()):
            return True
        self._metrics.dropped("rate_limit")
        return False

    def _publish(self, kind: str, track: Track, how: How, stale_seconds: float) -> None:
        self._listener.on_track(track, stale_seconds)
        event = encode_track(track, how=how, stale_seconds=stale_seconds)
        self._send(kind, event, observed_at=track.timestamp)

    def _send(self, kind: str, event: bytes, observed_at: datetime | None = None) -> None:
        if not self._sender.send(event):
            self._metrics.dropped("network")
            return
        latency = None
        if observed_at is not None:
            latency = (datetime.now(UTC) - observed_at).total_seconds()
        self._metrics.sent(kind, latency)
