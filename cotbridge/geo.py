"""Geodesy on a spherical Earth (haversine).

Treating WGS84 as a sphere of mean radius gives distance errors of up to about 0.5%. That is
centimetres over the tens of metres handled here, far below GPS error.
"""

import math
from typing import Final

EARTH_RADIUS_M: Final = 6_371_008.8
"""IUGG mean Earth radius."""


def distance_and_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """Return metres and initial bearing (degrees from true north, 0 <= b < 360)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi, d_lambda = phi2 - phi1, math.radians(lon2 - lon1)

    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    distance = 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))

    east = math.sin(d_lambda) * math.cos(phi2)
    north = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    # The second modulo matters: a tiny negative angle % 360 rounds to exactly 360.0.
    return distance, math.degrees(math.atan2(east, north)) % 360.0 % 360.0
