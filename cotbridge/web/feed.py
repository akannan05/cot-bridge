"""Fans live tracks out to map clients."""

import asyncio
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from cotbridge.cot import format_time
from cotbridge.track import UNKNOWN_ACCURACY, Track


@dataclass(frozen=True, slots=True)
class _Live:
    track: Track
    expires_at: float


class Subscription:
    """One client's unread changes.

    Only the newest state of each track is kept. A client that cannot keep up therefore skips
    intermediate positions, instead of growing a backlog or slowing the bridge down.
    """

    def __init__(self, snapshot: dict[str, _Live], monotonic: Callable[[], float]) -> None:
        self._monotonic = monotonic
        self._pending: dict[str, _Live | None] = dict(snapshot)
        self._wake = asyncio.Event()
        if snapshot:
            self._wake.set()

    def push(self, uid: str, live: _Live | None) -> None:
        self._pending[uid] = live
        self._wake.set()

    async def next(self) -> list[dict[str, Any]]:
        """Wait for changes and return them as JSON-ready messages."""
        await self._wake.wait()
        self._wake.clear()
        pending, self._pending = self._pending, {}
        now = self._monotonic()
        return [_message(uid, live, now) for uid, live in pending.items()]


class Feed:
    """Holds the current tracks and notifies subscribers of changes."""

    def __init__(self, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._monotonic = monotonic
        self._live: dict[str, _Live] = {}
        self._subscriptions: set[Subscription] = set()

    @property
    def client_count(self) -> int:
        return len(self._subscriptions)

    def on_track(self, track: Track, stale_seconds: float) -> None:
        live = _Live(track, self._monotonic() + stale_seconds)
        if track.uid not in self._live:
            self._expire()
        self._live[track.uid] = live
        for subscription in self._subscriptions:
            subscription.push(track.uid, live)

    def on_delete(self, uid: str) -> None:
        self._live.pop(uid, None)
        for subscription in self._subscriptions:
            subscription.push(uid, None)

    @contextmanager
    def subscribe(self) -> Iterator[Subscription]:
        """Register a client. Its first messages are a snapshot of every current track."""
        self._expire()
        subscription = Subscription(dict(self._live), self._monotonic)
        self._subscriptions.add(subscription)
        try:
            yield subscription
        finally:
            self._subscriptions.discard(subscription)

    def _expire(self) -> None:
        now = self._monotonic()
        self._live = {uid: live for uid, live in self._live.items() if live.expires_at > now}


def _message(uid: str, live: _Live | None, now: float) -> dict[str, Any]:
    if live is None:
        return {"kind": "delete", "uid": uid}
    track = live.track
    return {
        "kind": "track",
        "uid": uid,
        "callsign": track.callsign,
        "type": track.cot_type,
        "lat": track.lat,
        "lon": track.lon,
        "hae": _known(track.hae),
        "ce": _known(track.ce),
        "course": track.course,
        "speed": track.speed,
        "remarks": track.remarks,
        "time": format_time(track.timestamp),
        # Relative, so that the browser's clock does not have to agree with ours.
        "stale_in": max(0.0, live.expires_at - now),
    }


def _known(value: float) -> float | None:
    return None if value == UNKNOWN_ACCURACY else value


class VideoFeed:
    """Passes encoded frames to viewers. Each viewer holds only the newest unread frame."""

    def __init__(self) -> None:
        self._viewers: set[asyncio.Queue[bytes]] = set()

    @property
    def has_viewers(self) -> bool:
        """Check this first: without viewers there is no need to encode anything."""
        return bool(self._viewers)

    def publish(self, frame: bytes) -> None:
        for queue in self._viewers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(frame)

    @contextmanager
    def watch(self) -> Iterator[asyncio.Queue[bytes]]:
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=1)
        self._viewers.add(queue)
        try:
            yield queue
        finally:
            self._viewers.discard(queue)
