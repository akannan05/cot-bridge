"""Simulated GPS receiver: replays a timestamped GPX track as NMEA sentences."""

import asyncio
import logging
import math
import xml.etree.ElementTree as ET
from bisect import bisect_right
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Final

from cotbridge.geo import distance_and_bearing
from cotbridge.inputs.nmea import KNOTS_TO_MPS, build_sentence

log = logging.getLogger(__name__)

_STATIONARY_MPS: Final = 0.5
"""Below this, position noise is as large as the movement, so the course would be random."""


@dataclass(frozen=True, slots=True)
class Waypoint:
    offset: float
    """Seconds since the start of the route."""
    lat: float
    lon: float
    altitude_msl: float


@dataclass(frozen=True, slots=True)
class Motion:
    """Where the simulated receiver is, and how it is moving."""

    lat: float
    lon: float
    altitude_msl: float
    speed_mps: float
    course: float | None
    """``None`` when stationary, as a real receiver reports it."""


class Route:
    """A track that can be sampled at any time, looping forever."""

    def __init__(self, waypoints: list[Waypoint]) -> None:
        if len(waypoints) < 2:
            raise ValueError("a route needs at least two points")
        offsets = [w.offset for w in waypoints]
        if offsets[0] != 0 or any(b <= a for a, b in pairwise(offsets)):
            raise ValueError("route times must start at zero and strictly increase")
        for w in waypoints:
            # Written so that NaN fails.
            if not (abs(w.lat) <= 90 and abs(w.lon) <= 180 and math.isfinite(w.altitude_msl)):
                raise ValueError(f"invalid waypoint {w}")
        self._waypoints = waypoints
        self._offsets = offsets

    @property
    def duration(self) -> float:
        """Seconds for one pass."""
        return self._offsets[-1]

    @classmethod
    def from_gpx(cls, path: Path) -> "Route":
        """Load every track point of a GPX file. Each needs ``<ele>`` and ``<time>``."""
        waypoints: list[Waypoint] = []
        start: datetime | None = None
        try:
            for point in ET.parse(path).iterfind(".//{*}trkpt"):
                when = datetime.fromisoformat(point.findtext("{*}time", ""))
                start = start or when
                waypoints.append(
                    Waypoint(
                        offset=(when - start).total_seconds(),
                        lat=float(point.attrib["lat"]),
                        lon=float(point.attrib["lon"]),
                        altitude_msl=float(point.findtext("{*}ele", "")),
                    )
                )
            return cls(waypoints)
        except (ET.ParseError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"cannot load GPX route {path}: {error}") from error

    def at(self, elapsed: float) -> Motion:
        """Interpolate the motion ``elapsed`` seconds into an endless replay."""
        elapsed %= self.duration
        index = bisect_right(self._offsets, elapsed)
        a, b = self._waypoints[index - 1], self._waypoints[index]
        seconds = b.offset - a.offset
        fraction = (elapsed - a.offset) / seconds
        distance, bearing = distance_and_bearing(a.lat, a.lon, b.lat, b.lon)
        speed = distance / seconds
        return Motion(
            lat=a.lat + (b.lat - a.lat) * fraction,
            lon=a.lon + (b.lon - a.lon) * fraction,
            altitude_msl=a.altitude_msl + (b.altitude_msl - a.altitude_msl) * fraction,
            speed_mps=speed,
            course=bearing if speed >= _STATIONARY_MPS else None,
        )


def to_nmea(motion: Motion, when: datetime, geoid_separation: float) -> tuple[str, str]:
    """Render one epoch as the ``$GPGGA`` and ``$GPRMC`` a receiver would send."""
    when = when.astimezone(UTC)
    clock = f"{when:%H%M%S}.{when.microsecond // 10_000:02d}"
    lat = _format_angle(motion.lat, "NS", width=2)
    lon = _format_angle(motion.lon, "EW", width=3)
    knots = motion.speed_mps / KNOTS_TO_MPS
    course = "" if motion.course is None else f"{motion.course:.1f}"
    # Quality 1 (GPS fix), 10 satellites and HDOP 1.0: a receiver with a clear view of the sky.
    gga = (
        f"GPGGA,{clock},{lat},{lon},1,10,1.0,{motion.altitude_msl:.1f},M,{geoid_separation:.1f},M,,"
    )
    rmc = f"GPRMC,{clock},A,{lat},{lon},{knots:.2f},{course},{when:%d%m%y},,,A"
    return build_sentence(gga), build_sentence(rmc)


async def replay(
    route: Route, *, start: float, rate_hz: float, geoid_separation: float
) -> AsyncIterator[str]:
    """Yield sentences forever, one GGA/RMC pair per epoch, stamped with the current time.

    The route begins at ``start``, on the event loop's clock.
    """
    loop = asyncio.get_running_loop()
    epoch = 0
    while True:
        # Deadlines are absolute, so time spent downstream does not accumulate as drift.
        due = start + epoch / rate_hz
        await asyncio.sleep(max(0.0, due - loop.time()))
        motion = route.at(loop.time() - start)
        for sentence in to_nmea(motion, datetime.now(UTC), geoid_separation):
            yield sentence
        # After a stall (e.g. laptop sleep), skip missed epochs instead of sending a burst.
        missed = int((loop.time() - due) * rate_hz)
        if missed:
            log.warning("GPS simulator fell behind, skipping %d epochs", missed)
        epoch += 1 + missed


def _format_angle(degrees: float, hemispheres: str, *, width: int) -> str:
    """Format as ``[d]ddmm.mmmmm,H``.

    Works in integer 1e-5 minutes (about 2 cm) so rounding can never produce "60.00000".
    """
    units = round(abs(degrees) * 60 * 100_000)
    whole, rest = divmod(units, 60 * 100_000)
    minutes, fraction = divmod(rest, 100_000)
    return f"{whole:0{width}d}{minutes:02d}.{fraction:05d},{hemispheres[degrees < 0]}"
