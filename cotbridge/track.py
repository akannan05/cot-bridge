"""The one data model shared by every stage of the pipeline."""

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Final

UNKNOWN_ACCURACY: Final = 9999999.0
"""CoT's sentinel for an unknown ``ce``, ``le`` or ``hae``."""

TYPE_SELF: Final = "a-f-G-U-C"
"""Friendly ground unit, combat: the bridge's own position."""

TYPE_DETECTION: Final = "a-u-G"
"""Unknown ground: an object seen by the detector."""

_COT_TYPE = re.compile(r"[A-Za-z0-9]+(-[A-Za-z0-9.]+)*")


@dataclass(frozen=True, slots=True, kw_only=True)
class Track:
    """One object at one moment in time.

    Validation happens here, at construction, so later stages can trust any ``Track`` they get.

    Units are those of CoT: degrees (WGS84), metres, metres per second, and degrees clockwise
    from true north. ``course`` and ``speed`` are ``None`` when the source does not know them,
    which is different from a known speed of zero.
    """

    uid: str
    callsign: str
    cot_type: str
    lat: float
    lon: float
    timestamp: datetime
    hae: float = UNKNOWN_ACCURACY
    ce: float = UNKNOWN_ACCURACY
    le: float = UNKNOWN_ACCURACY
    course: float | None = None
    speed: float | None = None
    remarks: str = ""

    def __post_init__(self) -> None:
        # isprintable() also rejects control characters and lone surrogates, neither of which
        # can be represented in XML. A uid is an identity, so reject it rather than alter it.
        if not self.uid.strip() or not self.uid.isprintable():
            raise ValueError(f"uid must be non-empty printable text, got {self.uid!r}")
        if not _COT_TYPE.fullmatch(self.cot_type):
            raise ValueError(f"invalid CoT type {self.cot_type!r}")
        if self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")

        # These comparisons are written so that NaN fails them.
        if not -90.0 <= self.lat <= 90.0:
            raise ValueError(f"lat out of range: {self.lat}")
        if not -180.0 <= self.lon <= 180.0:
            raise ValueError(f"lon out of range: {self.lon}")
        if not math.isfinite(self.hae):
            raise ValueError(f"hae must be finite: {self.hae}")
        for name, value in (("ce", self.ce), ("le", self.le), ("speed", self.speed)):
            if value is not None and not 0.0 <= value < math.inf:
                raise ValueError(f"{name} must be finite and >= 0: {value}")
        if self.course is not None and not 0.0 <= self.course <= 360.0:
            raise ValueError(f"course out of range: {self.course}")
