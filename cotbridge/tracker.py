"""IoU tracker: keeps one identity per object from frame to frame.

Each box is matched to the track it overlaps most. There is no motion model, so an object that
moves more than about its own size between frames gets a new identity. At video frame rates that is
rare.
"""

import itertools
from collections import defaultdict
from dataclasses import dataclass, field

from cotbridge.inputs.detector import Box, Detection, label_group


@dataclass(slots=True)
class TrackedObject:
    """An object followed over time."""

    id: int
    detection: Detection
    """The most recent sighting."""
    last_seen: float
    hits: int = 1
    _votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    def __post_init__(self) -> None:
        self._votes[self.detection.label] += self.detection.confidence

    @property
    def label(self) -> str:
        """The label with the most accumulated confidence, which is steadier than the latest."""
        return max(self._votes, key=self._votes.__getitem__)

    def see(self, detection: Detection, now: float) -> None:
        self.detection = detection
        self.last_seen = now
        self.hits += 1
        self._votes[detection.label] += detection.confidence


@dataclass(frozen=True, slots=True)
class Changes:
    seen: list[TrackedObject]
    """Confirmed objects visible in this frame."""
    lost: list[TrackedObject]
    """Confirmed objects given up on in this frame. Each is reported once."""


class IouTracker:
    def __init__(self, *, min_iou: float, min_hits: int, lost_after: float) -> None:
        """Configure matching.

        An object is confirmed after ``min_hits`` sightings, which filters out one-frame false
        detections, and lost after ``lost_after`` seconds without one.
        """
        self._min_iou = min_iou
        self._min_hits = min_hits
        self._lost_after = lost_after
        self._tracks: list[TrackedObject] = []
        self._ids = itertools.count(1)

    @property
    def confirmed(self) -> list[TrackedObject]:
        return [track for track in self._tracks if track.hits >= self._min_hits]

    def clear(self) -> None:
        """Forget every object. Ids are never reused."""
        self._tracks.clear()

    def update(self, detections: list[Detection], now: float) -> Changes:
        """Process one frame. ``now`` is in seconds on any monotonic clock."""
        candidates = sorted(
            (
                (overlap, t, d)
                for t, track in enumerate(self._tracks)
                for d, detection in enumerate(detections)
                if label_group(track.detection.label) == label_group(detection.label)
                and (overlap := iou(track.detection.box, detection.box)) >= self._min_iou
            ),
            reverse=True,
        )
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for _, t, d in candidates:  # Best overlap first.
            if t not in matched_tracks and d not in matched_detections:
                matched_tracks.add(t)
                matched_detections.add(d)
                self._tracks[t].see(detections[d], now)

        expired = [t for t in self.confirmed if now - t.last_seen >= self._lost_after]
        self._tracks = [t for t in self._tracks if now - t.last_seen < self._lost_after]
        for d, detection in enumerate(detections):
            if d not in matched_detections:
                self._tracks.append(TrackedObject(next(self._ids), detection, now))
        return Changes(seen=[t for t in self.confirmed if t.last_seen == now], lost=expired)


def iou(a: Box, b: Box) -> float:
    """Intersection over union: 1 for identical boxes, 0 for disjoint ones."""
    width = min(a.right, b.right) - max(a.left, b.left)
    height = min(a.bottom, b.bottom) - max(a.top, b.top)
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    area_a = (a.right - a.left) * (a.bottom - a.top)
    area_b = (b.right - b.left) * (b.bottom - b.top)
    return overlap / (area_a + area_b - overlap)
