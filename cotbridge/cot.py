"""Cursor on Target (CoT) 2.0 XML encoder.

Pure functions from a track to the bytes of one UDP datagram: no I/O and no clock reads, so
output depends only on the arguments.
"""

import math
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Final

from cotbridge.track import UNKNOWN_ACCURACY, Track

TYPE_DELETE: Final = "t-x-d-d"

# Anything outside XML 1.0's Char production. ElementTree escapes markup but writes these
# through unchanged, which would make the whole event unparseable.
_ILLEGAL_XML = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")

_MIN_STALE_SECONDS: Final = 0.001  # Timestamps carry milliseconds; less could equal start.


class How(StrEnum):
    """How a position was obtained (the CoT ``how`` attribute)."""

    GPS = "m-g"
    DERIVED = "m-p"
    UNSPECIFIED = "h-g-i-g-o"
    """Conventional value for events, such as deletes, that assert no measured position."""


def encode_track(track: Track, *, how: How, stale_seconds: float) -> bytes:
    """Encode ``track`` as a CoT event that expires ``stale_seconds`` after its timestamp."""
    event = _event(track.uid, track.cot_type, track.timestamp, how, stale_seconds)
    _point(event, track.lat, track.lon, track.hae, track.ce, track.le)

    detail = ET.SubElement(event, "detail")
    ET.SubElement(detail, "contact", callsign=_text(track.callsign))
    # CoT's <track> needs both attributes, so omit it rather than invent the missing one.
    if track.course is not None and track.speed is not None:
        ET.SubElement(
            detail, "track", course=_number(track.course, 2), speed=_number(track.speed, 2)
        )
    if track.remarks:
        ET.SubElement(detail, "remarks").text = _text(track.remarks)
    return _serialize(event)


def encode_delete(target: Track, *, at: datetime, stale_seconds: float) -> bytes:
    """Encode a ``t-x-d-d`` event telling viewers to remove ``target``'s marker.

    The event has its own uid, because it is a message about the marker rather than an update
    to it. The marker to remove is named by ``<link>``.
    """
    event = _event(f"{target.uid}.delete", TYPE_DELETE, at, How.UNSPECIFIED, stale_seconds)
    # <point> is mandatory in CoT, but a delete has no position: 0,0 with unknown accuracy.
    _point(event, 0.0, 0.0, UNKNOWN_ACCURACY, UNKNOWN_ACCURACY, UNKNOWN_ACCURACY)
    detail = ET.SubElement(event, "detail")
    ET.SubElement(detail, "link", uid=target.uid, type=target.cot_type, relation="p-p")
    return _serialize(event)


def format_time(moment: datetime) -> str:
    """Format an aware datetime as ``YYYY-MM-DDTHH:MM:SS.sssZ`` in UTC."""
    if moment.utcoffset() is None:
        raise ValueError("CoT times must be timezone-aware")
    return moment.astimezone(UTC).replace(tzinfo=None).isoformat(timespec="milliseconds") + "Z"


def _event(uid: str, cot_type: str, start: datetime, how: How, stale_seconds: float) -> ET.Element:
    if not _MIN_STALE_SECONDS <= stale_seconds < math.inf:
        raise ValueError(f"stale_seconds must be finite and >= 0.001, got {stale_seconds}")
    start_text = format_time(start)
    return ET.Element(
        "event",
        version="2.0",
        uid=uid,
        type=cot_type,
        time=start_text,
        start=start_text,
        stale=format_time(start + timedelta(seconds=stale_seconds)),
        how=how.value,
    )


def _point(event: ET.Element, lat: float, lon: float, hae: float, ce: float, le: float) -> None:
    ET.SubElement(
        event,
        "point",
        lat=_number(lat, 7),  # 7 decimal places is about 1 cm
        lon=_number(lon, 7),
        hae=_number(hae, 2),
        ce=_number(ce, 2),
        le=_number(le, 2),
    )


def _number(value: float, places: int) -> str:
    """Format as a plain decimal: never an exponent or ``-0.0``, always at least one place."""
    # Adding 0.0 turns the -0.0 that rounding can produce into 0.0.
    whole, _, fraction = f"{round(value, places) + 0.0:.{places}f}".partition(".")
    return f"{whole}.{fraction.rstrip('0') or '0'}"


def _text(value: str) -> str:
    return _ILLEGAL_XML.sub("", value)


def _serialize(event: ET.Element) -> bytes:
    datagram: bytes = ET.tostring(event, encoding="utf-8", xml_declaration=False)
    return datagram
