"""Compares what entered the emulated link with what came out of it."""

import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Self

KINDS = ("self", "detection", "delete")
_TYPES = {"a-f-G-U-C": "self", "t-x-d-d": "delete"}
_SAMPLE_S = 0.1


@dataclass(frozen=True, slots=True)
class Message:
    at: float
    """When it arrived."""
    raw: str
    kind: str
    uid: str
    """The marker that this is about. For a delete, the one to remove."""
    time: float
    stale: float

    @classmethod
    def parse(cls, line: str) -> Self:
        record = json.loads(line)
        event = ET.fromstring(record["event"])
        link = event.find("detail/link")
        return cls(
            at=record["at"],
            raw=record["event"],
            kind=_TYPES.get(event.attrib["type"], "detection"),
            uid=event.attrib["uid"] if link is None else link.attrib["uid"],
            time=datetime.fromisoformat(event.attrib["time"]).timestamp(),
            stale=datetime.fromisoformat(event.attrib["stale"]).timestamp(),
        )


@dataclass(frozen=True, slots=True)
class Summary:
    duration_s: float
    sent: dict[str, int]
    delivered: dict[str, int]
    lag_ms: tuple[float, float]
    """p50 and p95 time from observation to arrival, for positions that arrived."""
    age_ms: tuple[float, float]
    """p50 and p95 age of the newest bridge position that the viewer has, at any moment."""
    clear_s: tuple[float, float, float]
    """p50, p95 and maximum time from sending a delete until the marker is gone."""
    cleared: int
    """Markers that the viewer showed and the bridge then deleted."""
    expired: int
    """How many of those stayed until they went stale, because the delete did not remove them."""


def analyse(sent: Sequence[Message], received: Sequence[Message]) -> Summary:
    arrived = Counter(m.raw for m in received)
    delivered = Counter(m.kind for m in sent if arrived[m.raw])
    totals = Counter(m.kind for m in sent)
    lags = [m.at - m.time for m in received if m.kind != "delete"]
    clears = clear_times(sent, received)
    times = [seconds for seconds, _ in clears]
    return Summary(
        duration_s=sent[-1].at - sent[0].at,
        sent={kind: totals[kind] for kind in KINDS},
        delivered={kind: delivered[kind] for kind in KINDS},
        lag_ms=(percentile(lags, 50) * 1000, percentile(lags, 95) * 1000),
        age_ms=_own_position_age(received),
        clear_s=(percentile(times, 50), percentile(times, 95), max(times)),
        cleared=len(clears),
        expired=sum(expired for _, expired in clears),
    )


def clear_times(sent: Iterable[Message], received: Iterable[Message]) -> list[tuple[float, bool]]:
    """For each deleted marker, return how long it outlived its delete, and whether it expired.

    The viewer is assumed to be simple: a delete removes the marker, any later arrival brings it
    back, and a marker that is not deleted goes away at its stale time. Markers that the viewer
    never showed are left out.
    """
    by_uid: dict[str, list[Message]] = {}
    for message in received:
        by_uid.setdefault(message.uid, []).append(message)
    previous: dict[str, float] = {}
    results = []
    for delete in sent:
        if delete.kind != "delete":
            continue
        # An object that comes back into range gets its old marker back, so look only at the
        # messages since the delete before this one.
        since = previous.get(delete.uid, 0.0)
        previous[delete.uid] = delete.time
        history = [m for m in by_uid.get(delete.uid, []) if since < m.time <= delete.time]
        updates = [m for m in history if m.kind != "delete"]
        if not updates:
            continue
        stale = max(m.stale for m in updates)
        removed = history[-1].at if history[-1].kind == "delete" else math.inf
        results.append((max(0.0, min(removed, stale) - delete.time), stale < removed))
    return results


def _own_position_age(received: Sequence[Message]) -> tuple[float, float]:
    positions = [m for m in received if m.kind == "self"]
    ages = []
    newest, index, now = positions[0].time, 0, positions[0].at
    while now < positions[-1].at:
        while positions[index].at <= now:
            newest = max(newest, positions[index].time)
            index += 1
        ages.append(now - newest)
        now += _SAMPLE_S
    return percentile(ages, 50) * 1000, percentile(ages, 95) * 1000


def percentile(values: Sequence[float], percent: float) -> float:
    """Return the nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)]
