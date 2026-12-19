"""NMEA 0183 GGA and RMC: parsing, building, and pairing into complete fixes.

Input is treated as hostile: serial lines drop and corrupt bytes. Anything malformed raises
``NmeaError`` and nothing else, so callers need exactly one ``except``.
"""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Final

KNOTS_TO_MPS: Final = 1852 / 3600

# The standard allows 82 characters. Some receivers exceed it for extra precision.
_MAX_LENGTH: Final = 120
_SENTENCE = re.compile(r"\$([\x20-\x7e]+)\*([0-9A-Fa-f]{2})")
_DECIMAL = re.compile(r"-?[0-9]+(\.[0-9]*)?")
_TIME = re.compile(r"([0-9]{2})([0-9]{2})([0-9]{2})(?:\.([0-9]{1,6}))?")
_DATE = re.compile(r"([0-9]{2})([0-9]{2})([0-9]{2})")
_ANGLE = re.compile(r"([0-9]{2,3})([0-9]{2}(?:\.[0-9]*)?)")


class NmeaError(ValueError):
    """A sentence was malformed, corrupted or out of range."""


@dataclass(frozen=True, slots=True)
class Gga:
    """Position and quality. Only built when the receiver reports a fix."""

    time: time
    lat: float
    lon: float
    hdop: float | None
    altitude_msl: float | None
    geoid_separation: float | None


@dataclass(frozen=True, slots=True)
class Rmc:
    """Date and motion. Only built when the receiver flags the data as valid."""

    timestamp: datetime
    speed_mps: float | None
    course: float | None


@dataclass(frozen=True, slots=True)
class Fix:
    """A complete position report, merged from the GGA and RMC of one epoch."""

    timestamp: datetime
    lat: float
    lon: float
    hae: float | None
    hdop: float | None
    speed_mps: float | None
    course: float | None


def checksum(body: str) -> int:
    """XOR of every character between ``$`` and ``*``."""
    result = 0
    for char in body:
        result ^= ord(char)
    return result


def build_sentence(body: str) -> str:
    """Wrap ``body`` as a complete sentence, without the line ending."""
    return f"${body}*{checksum(body):02X}"


def parse(line: str) -> Gga | Rmc | None:
    """Parse one sentence from any talker (GP, GN, GL, ...).

    Returns ``None`` for well-formed input that carries no position: other sentence types, and
    GGA/RMC from a receiver that has no fix yet.
    """
    line = line.strip("\r\n ")
    match = _SENTENCE.fullmatch(line)
    if match is None or len(line) > _MAX_LENGTH:
        raise NmeaError(f"not an NMEA sentence: {line[:_MAX_LENGTH]!r}")
    body, expected = match[1], int(match[2], 16)
    if checksum(body) != expected:
        raise NmeaError(f"checksum mismatch: {line!r}")

    address, *fields = body.split(",")
    if len(address) != 5:
        return None
    if address.endswith("GGA"):
        return _parse_gga(fields)
    if address.endswith("RMC"):
        return _parse_rmc(fields)
    return None


class FixAssembler:
    """Pairs GGA with RMC. Neither is enough alone: GGA has no date, RMC has no altitude."""

    def __init__(self) -> None:
        self._gga: Gga | None = None
        self._rmc: Rmc | None = None

    def feed(self, line: str) -> Fix | None:
        """Add a sentence; return a fix when it completes a pair from the same epoch."""
        sentence = parse(line)
        if isinstance(sentence, Gga):
            self._gga = sentence
        elif isinstance(sentence, Rmc):
            self._rmc = sentence
        else:
            return None

        gga, rmc = self._gga, self._rmc
        if gga is None or rmc is None or gga.time != rmc.timestamp.time():
            return None
        self._gga = self._rmc = None

        hae = None
        if gga.altitude_msl is not None and gga.geoid_separation is not None:
            hae = gga.altitude_msl + gga.geoid_separation
        return Fix(
            timestamp=rmc.timestamp,
            lat=gga.lat,
            lon=gga.lon,
            hae=hae,
            hdop=gga.hdop,
            speed_mps=rmc.speed_mps,
            course=rmc.course,
        )


def _parse_gga(fields: list[str]) -> Gga | None:
    # time, lat, N/S, lon, E/W, quality, satellites, hdop, altitude, M, separation, M, age, station
    if len(fields) < 14:
        raise NmeaError(f"GGA has {len(fields)} fields, expected 14")
    if fields[5] not in set("0123456789"):
        raise NmeaError(f"bad GGA quality {fields[5]!r}")
    if fields[5] == "0":
        return None
    hdop = _optional_decimal(fields[7])
    if hdop is not None and hdop < 0:
        raise NmeaError(f"negative HDOP {hdop}")
    return Gga(
        time=_time(fields[0]),
        lat=_angle(fields[1], fields[2], "NS", 90.0),
        lon=_angle(fields[3], fields[4], "EW", 180.0),
        hdop=hdop,
        altitude_msl=_optional_decimal(fields[8]),
        geoid_separation=_optional_decimal(fields[10]),
    )


def _parse_rmc(fields: list[str]) -> Rmc | None:
    # time, status, lat, N/S, lon, E/W, speed (knots), course, date, magnetic variation...
    if len(fields) < 9:
        raise NmeaError(f"RMC has {len(fields)} fields, expected at least 9")
    if fields[1] == "V":
        return None
    if fields[1] != "A":
        raise NmeaError(f"bad RMC status {fields[1]!r}")
    knots, course = _optional_decimal(fields[6]), _optional_decimal(fields[7])
    if knots is not None and knots < 0:
        raise NmeaError(f"negative speed {knots}")
    if course is not None and not 0.0 <= course <= 360.0:
        raise NmeaError(f"course out of range: {course}")
    return Rmc(
        timestamp=datetime.combine(_date(fields[8]), _time(fields[0]), UTC),
        speed_mps=None if knots is None else knots * KNOTS_TO_MPS,
        course=course,
    )


def _optional_decimal(text: str) -> float | None:
    """Parse a decimal. Stricter than float(), which accepts 'nan', 'inf' and '1_0'."""
    if not text:
        return None
    if not _DECIMAL.fullmatch(text):
        raise NmeaError(f"bad number {text!r}")
    return float(text)


def _time(text: str) -> time:
    match = _TIME.fullmatch(text)
    if match is None:
        raise NmeaError(f"bad time {text!r}")
    try:
        return time(
            int(match[1]), int(match[2]), int(match[3]), int((match[4] or "").ljust(6, "0"))
        )
    except ValueError as error:
        raise NmeaError(f"bad time {text!r}") from error


def _date(text: str) -> date:
    match = _DATE.fullmatch(text)
    if match is None:
        raise NmeaError(f"bad date {text!r}")
    try:
        return date(2000 + int(match[3]), int(match[2]), int(match[1]))
    except ValueError as error:
        raise NmeaError(f"bad date {text!r}") from error


def _angle(text: str, hemisphere: str, hemispheres: str, limit: float) -> float:
    """Convert ``[d]ddmm.mmmm`` and a hemisphere letter to signed degrees."""
    match = _ANGLE.fullmatch(text)
    if match is None or len(hemisphere) != 1 or hemisphere not in hemispheres:
        raise NmeaError(f"bad coordinate {text!r},{hemisphere!r}")
    degrees, minutes = int(match[1]), float(match[2])
    value = degrees + minutes / 60
    if minutes >= 60 or value > limit:
        raise NmeaError(f"coordinate out of range {text!r}")
    return -value if hemisphere == hemispheres[1] else value
