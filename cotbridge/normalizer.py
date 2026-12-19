"""Converts source-specific readings into ``Track``."""

from typing import Final

from cotbridge.inputs.nmea import Fix
from cotbridge.track import TYPE_SELF, UNKNOWN_ACCURACY, Track

# Rule-of-thumb accuracy from HDOP, because NMEA GGA carries no error estimate of its own.
# 5 m is a typical consumer GPS range error; vertical error is usually about twice horizontal.
_HORIZONTAL_M_PER_HDOP: Final = 5.0
_VERTICAL_M_PER_HDOP: Final = 10.0


def track_from_fix(fix: Fix, *, uid: str, callsign: str) -> Track:
    """Build the bridge's own track from a GPS fix."""
    return Track(
        uid=uid,
        callsign=callsign,
        cot_type=TYPE_SELF,
        lat=fix.lat,
        lon=fix.lon,
        hae=UNKNOWN_ACCURACY if fix.hae is None else fix.hae,
        ce=UNKNOWN_ACCURACY if fix.hdop is None else fix.hdop * _HORIZONTAL_M_PER_HDOP,
        le=UNKNOWN_ACCURACY if fix.hdop is None else fix.hdop * _VERTICAL_M_PER_HDOP,
        course=fix.course,
        speed=fix.speed_mps,
        timestamp=fix.timestamp,
    )
