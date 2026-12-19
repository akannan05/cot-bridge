import dataclasses
import math
from datetime import UTC, datetime
from typing import Any

import pytest

from cotbridge.track import TYPE_DETECTION, Track

VALID: dict[str, Any] = {
    "uid": "det-1",
    "callsign": "person-1",
    "cot_type": TYPE_DETECTION,
    "lat": 34.0689,
    "lon": -118.4452,
    "timestamp": datetime(2026, 12, 19, 20, tzinfo=UTC),
}


def test_track_is_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        Track(**VALID).lat = 0.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "boundary",
    [{"lat": 90.0}, {"lat": -90.0}, {"lon": 180.0}, {"lon": -180.0}, {"course": 360.0}],
)
def test_boundary_values_are_accepted(boundary: dict[str, Any]) -> None:
    Track(**VALID | boundary)


@pytest.mark.parametrize(
    "bad",
    [
        {"uid": ""},
        {"uid": "  "},
        {"uid": "a\x00b"},
        {"cot_type": ""},
        {"cot_type": "a-u-G "},
        {"lat": 90.1},
        {"lat": math.nan},
        {"lon": -180.1},
        {"lon": math.inf},
        {"hae": math.nan},
        {"ce": -1.0},
        {"le": math.inf},
        {"speed": -0.1},
        {"speed": math.nan},
        {"course": 360.1},
        {"course": math.nan},
        {"timestamp": datetime(2026, 12, 19, 20)},  # noqa: DTZ001 - naive on purpose
    ],
    ids=repr,
)
def test_invalid_fields_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Track(**VALID | bad)
