"""Converts source-specific readings into ``Track``."""

import math
from datetime import datetime
from typing import Final

from cotbridge.geo import GroundPoint, destination_point
from cotbridge.inputs.nmea import Fix
from cotbridge.track import TYPE_DETECTION, TYPE_SELF, UNKNOWN_ACCURACY, Track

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


def track_from_detection(
    own: Track,
    ground: GroundPoint,
    *,
    camera_heading: float,
    uid: str,
    callsign: str,
    remarks: str,
    timestamp: datetime,
) -> Track:
    """Place a detected object on the map, relative to the bridge's own position."""
    lat, lon = destination_point(own.lat, own.lon, camera_heading + ground.bearing, ground.distance)
    return Track(
        uid=uid,
        callsign=callsign,
        cot_type=TYPE_DETECTION,
        lat=lat,
        lon=lon,
        hae=own.hae,  # Flat ground: everything is at the bridge's altitude.
        # Independent errors add in quadrature. An unknown own position stays unknown.
        ce=own.ce if own.ce >= UNKNOWN_ACCURACY else math.hypot(own.ce, ground.error),
        le=own.le,
        timestamp=timestamp,
        remarks=remarks,
    )
