from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from cotbridge.geo import distance_and_bearing
from cotbridge.position import OwnPosition
from cotbridge.track import TYPE_SELF, Track

NOW = datetime(2026, 12, 19, tzinfo=UTC)
FIX = Track(
    uid="cotbridge-01",
    callsign="EDGE-1",
    cot_type=TYPE_SELF,
    lat=37.721,
    lon=-122.472,
    course=30,
    speed=19,
    timestamp=NOW,
)


@pytest.mark.parametrize(
    ("seconds", "distance", "bearing"), [(1.0, 19, 30), (0.05, 0.95, 30), (-0.5, 9.5, 210)]
)
def test_dead_reckoning(seconds: float, distance: float, bearing: float) -> None:
    own = OwnPosition(max_age=2)
    own.update(FIX)
    pose = own.at(NOW + timedelta(seconds=seconds))
    assert pose is not None
    assert pose.heading == 30
    moved, direction = distance_and_bearing(FIX.lat, FIX.lon, pose.track.lat, pose.track.lon)
    assert moved == pytest.approx(distance, abs=1e-3)
    assert direction == pytest.approx(bearing, abs=0.01)


def test_heading_is_remembered_while_stationary() -> None:
    own = OwnPosition(max_age=2)
    own.update(FIX)
    own.update(replace(FIX, course=None, speed=0.0))
    pose = own.at(NOW + timedelta(seconds=1))
    assert pose is not None
    assert pose.heading == 30
    assert (pose.track.lat, pose.track.lon) == (FIX.lat, FIX.lon)


def test_unknown_before_the_first_fix_before_moving_and_after_losing_gps() -> None:
    own = OwnPosition(max_age=2)
    assert own.at(NOW) is None
    own.update(replace(FIX, course=None, speed=0.0))
    assert own.at(NOW) is None  # which way the camera faces is still unknown
    own.update(FIX)
    assert own.at(NOW + timedelta(seconds=2.1)) is None
