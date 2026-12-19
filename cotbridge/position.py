"""The bridge's own position and heading at any recent moment."""

from dataclasses import dataclass, replace
from datetime import datetime

from cotbridge.geo import destination_point
from cotbridge.track import Track


@dataclass(frozen=True, slots=True)
class Pose:
    track: Track
    heading: float
    """Direction of travel, degrees clockwise from true north."""


class OwnPosition:
    """Estimates the pose at the time of a video frame by dead reckoning from the last GPS fix.

    Fixes arrive far less often than frames. At 70 km/h, using a fix that is one second old would
    misplace every detected object by 19 m.
    """

    def __init__(self, max_age: float) -> None:
        """``max_age`` is the longest time, in seconds, to extrapolate for."""
        self._max_age = max_age
        self._fix: Track | None = None
        self._heading: float | None = None

    def update(self, fix: Track) -> None:
        self._fix = fix
        # GPS has no course while stationary, but a parked vehicle still faces the way it arrived.
        if fix.course is not None:
            self._heading = fix.course

    def at(self, when: datetime) -> Pose | None:
        """Return the pose at ``when``, or ``None`` if it is not known well enough."""
        fix, heading = self._fix, self._heading
        if fix is None or heading is None:
            return None
        elapsed = (when - fix.timestamp).total_seconds()
        if abs(elapsed) > self._max_age:
            return None
        if fix.course is not None and fix.speed is not None:
            lat, lon = destination_point(fix.lat, fix.lon, fix.course, fix.speed * elapsed)
            fix = replace(fix, lat=lat, lon=lon, timestamp=when)
        return Pose(fix, heading)
