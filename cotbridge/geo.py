"""Geodesy on a spherical Earth (haversine), and projection of camera pixels onto the ground.

Treating WGS84 as a sphere of mean radius gives distance errors of up to about 0.5%. That is
centimetres over the tens of metres handled here, far below GPS error.
"""

import math
from dataclasses import dataclass
from typing import Final

EARTH_RADIUS_M: Final = 6_371_008.8
"""IUGG mean Earth radius."""


@dataclass(frozen=True, slots=True)
class GroundPoint:
    """A point on the ground, relative to the camera."""

    distance: float
    bearing: float
    """Clockwise from the direction the camera faces, -180 to 180."""
    error: float
    """Estimated one-sigma position error in metres, from the camera's aim alone."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Camera:
    """Pinhole camera with square pixels and no lens distortion, above flat level ground."""

    pitch_deg: float
    """Tilt below the horizon."""
    height_m: float
    hfov_deg: float
    """Horizontal field of view."""
    max_range_m: float
    aim_error_deg: float
    """One-sigma uncertainty of the viewing direction, including bumps and slopes."""

    def locate(self, u: float, v: float, width: int, height: int) -> GroundPoint | None:
        """Project pixel ``(u, v)`` of a ``width`` x ``height`` image onto the ground.

        Returns ``None`` if the pixel is at or above the horizon, or beyond the maximum range.
        Close to the horizon a single pixel spans many metres, so results there mean nothing.
        """
        focal = width / 2 / math.tan(math.radians(self.hfov_deg) / 2)  # in pixels
        x, y = (u - width / 2) / focal, (v - height / 2) / focal
        pitch = math.radians(self.pitch_deg)

        # The ray through the pixel, (x, y, 1) in camera axes, tilted into level axes.
        down = math.sin(pitch) + y * math.cos(pitch)
        forward = math.cos(pitch) - y * math.sin(pitch)
        if down <= 0:
            return None
        scale = self.height_m / down
        distance = scale * math.hypot(x, forward)
        if distance > self.max_range_m:
            return None

        # Tilting the camera by a small angle moves the point by (h^2 + d^2) / h times the angle.
        # Turning it sideways moves the point by d times the angle.
        aim_error = math.radians(self.aim_error_deg)
        along = (self.height_m**2 + distance**2) / self.height_m * aim_error
        return GroundPoint(
            distance=distance,
            bearing=math.degrees(math.atan2(x, forward)),
            error=math.hypot(along, distance * aim_error),
        )


def destination_point(
    lat: float, lon: float, bearing: float, distance: float
) -> tuple[float, float]:
    """Return the latitude and longitude ``distance`` metres away along ``bearing``."""
    phi, theta, delta = math.radians(lat), math.radians(bearing), distance / EARTH_RADIUS_M
    sin_phi2 = math.sin(phi) * math.cos(delta) + math.cos(phi) * math.sin(delta) * math.cos(theta)
    d_lambda = math.atan2(
        math.sin(theta) * math.sin(delta) * math.cos(phi),
        math.cos(delta) - math.sin(phi) * sin_phi2,
    )
    longitude = (lon + math.degrees(d_lambda) + 540.0) % 360.0 - 180.0
    return math.degrees(math.asin(max(-1.0, min(1.0, sin_phi2)))), longitude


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
