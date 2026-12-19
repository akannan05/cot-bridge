import math
import re
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from cotbridge.cot import How, encode_delete, encode_track, format_time
from cotbridge.track import TYPE_DETECTION, TYPE_SELF, Track

NOW = datetime(2026, 12, 19, 20, 0, 0, tzinfo=UTC)

SELF = Track(
    uid="cotbridge-01",
    callsign="EDGE-1",
    cot_type=TYPE_SELF,
    lat=34.0689,
    lon=-118.4452,
    hae=90.0,
    ce=5.0,
    le=10.0,
    course=270.0,
    speed=1.2,
    timestamp=NOW,
    remarks="person 0.87",
)
DETECTION = Track(
    uid="det-1",
    callsign="person-1",
    cot_type=TYPE_DETECTION,
    lat=34.0689,
    lon=-118.4452,
    timestamp=NOW,
)

# Copied from the CoT spec section of AGENTS.md.
SPEC_EXAMPLE = """
<event version="2.0" uid="cotbridge-01" type="a-f-G-U-C"
       time="2026-12-19T20:00:00.000Z" start="2026-12-19T20:00:00.000Z"
       stale="2026-12-19T20:01:00.000Z" how="m-g">
  <point lat="34.0689" lon="-118.4452" hae="90.0" ce="5.0" le="10.0"/>
  <detail>
    <contact callsign="EDGE-1"/>
    <track course="270.0" speed="1.2"/>
    <remarks>person 0.87</remarks>
  </detail>
</event>
"""


def encode(track: Track, how: How = How.GPS, stale_seconds: float = 60.0) -> ET.Element:
    return ET.fromstring(encode_track(track, how=how, stale_seconds=stale_seconds))


def child(event: ET.Element, path: str) -> ET.Element:
    element = event.find(path)
    assert element is not None, f"missing {path}"
    return element


def test_matches_the_spec_example() -> None:
    actual = encode_track(SELF, how=How.GPS, stale_seconds=60.0).decode()
    assert ET.canonicalize(actual, strip_text=True) == ET.canonicalize(
        SPEC_EXAMPLE, strip_text=True
    )


def test_detection_has_derived_how_and_unknown_accuracy() -> None:
    event = encode(DETECTION, how=How.DERIVED, stale_seconds=15.0)
    assert event.get("type") == "a-u-G"
    assert event.get("how") == "m-p"
    point = child(event, "point")
    assert (point.get("ce"), point.get("le")) == ("9999999.0", "9999999.0")


@pytest.mark.parametrize(
    "partial", [{}, {"course": 90.0}, {"speed": 1.0}], ids=["neither", "course", "speed"]
)
def test_track_element_is_omitted_unless_fully_known(partial: dict[str, float]) -> None:
    assert encode(replace(DETECTION, **partial)).find("detail/track") is None


def test_stationary_track_is_still_reported() -> None:
    event = encode(replace(DETECTION, course=0.0, speed=0.0))
    assert child(event, "detail/track").attrib == {"course": "0.0", "speed": "0.0"}


def test_times_are_iso8601_utc_with_stale_after_start() -> None:
    pacific = timezone(timedelta(hours=-8))
    local = datetime(2026, 12, 19, 12, 0, 0, 123_987, tzinfo=pacific)
    event = encode(replace(SELF, timestamp=local), stale_seconds=15.0)

    for name in ("time", "start", "stale"):
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", event.attrib[name])
    assert event.get("start") == "2026-12-19T20:00:00.123Z"
    assert event.get("stale") == "2026-12-19T20:00:15.123Z"


def test_format_time_rejects_naive_datetimes() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        format_time(datetime(2026, 12, 19))  # noqa: DTZ001 - naive on purpose


@pytest.mark.parametrize("stale", [0.0, -1.0, 0.0001, math.nan, math.inf])
def test_stale_must_be_after_start(stale: float) -> None:
    with pytest.raises(ValueError, match="stale_seconds"):
        encode_track(SELF, how=How.GPS, stale_seconds=stale)


def test_smallest_stale_still_exceeds_start() -> None:
    event = encode(replace(SELF, timestamp=NOW.replace(microsecond=999)), stale_seconds=0.001)
    assert event.attrib["stale"] > event.attrib["start"]


def test_markup_in_text_round_trips() -> None:
    hostile = """</remarks><x a="1" b='2'>&amp; é 日本 🛰"""
    track = replace(SELF, uid="a<b>&\"'", callsign=hostile, remarks=hostile)
    event = encode(track)
    assert event.get("uid") == track.uid
    assert child(event, "detail/contact").get("callsign") == hostile
    assert child(event, "detail/remarks").text == hostile


def test_characters_illegal_in_xml_are_dropped() -> None:
    dirty = "a\x00b\x1bc\ufffed\ud800e"
    event = encode(replace(SELF, callsign=dirty, remarks=dirty))
    assert child(event, "detail/contact").get("callsign") == "abcde"
    assert child(event, "detail/remarks").text == "abcde"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.00001, "0.00001"),  # str() would give 1e-05, which is not a valid xs:decimal
        (-0.000000001, "0.0"),
        (34.0, "34.0"),
        (-12.34567891, "-12.3456789"),
        (10.0, "10.0"),
    ],
)
def test_coordinates_are_plain_decimals(value: float, expected: str) -> None:
    assert child(encode(replace(SELF, lat=value)), "point").get("lat") == expected


def test_delete_links_to_the_removed_track() -> None:
    later = NOW + timedelta(seconds=5)
    event = ET.fromstring(encode_delete(DETECTION, at=later, stale_seconds=15.0))
    assert event.get("type") == "t-x-d-d"
    assert event.get("uid") != DETECTION.uid
    assert event.get("start") == "2026-12-19T20:00:05.000Z"
    assert event.attrib["stale"] > event.attrib["start"]
    link = child(event, "detail/link")
    assert (link.get("uid"), link.get("type")) == (DETECTION.uid, DETECTION.cot_type)
    assert set(child(event, "point").attrib) == {"lat", "lon", "hae", "ce", "le"}
