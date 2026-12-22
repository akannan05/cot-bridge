"""Turns per-frame detections into published markers: track, locate, publish, delete."""

from typing import Final

from cotbridge.geo import Camera
from cotbridge.normalizer import track_from_detection
from cotbridge.position import Pose
from cotbridge.track import Track
from cotbridge.tracker import IouTracker, TrackedObject
from cotbridge.transport import Publisher
from cotbridge.vision import Box, FrameResult, Sighting, label_group

_MARGIN: Final = 2.0
"""A box this close to the edge of the searched area, in pixels, is taken to be cut off by it."""

_MIN_VISIBLE: Final = 0.4
"""Least part of an object's estimated width that must be in view to place it when it is cut off at
the side. With less, positions were often worse than their estimated error."""

_TYPICAL_ASPECT: Final = {"car": 1.42, "person": 0.42}
"""Median width over height of whole boxes in the six recorded drives, by label group, as measured
by ``scripts/evaluate_cutoff.py``. Used for objects that are cut off from the start. There were too
few other objects to measure."""


class DetectionStage:
    def __init__(
        self,
        tracker: IouTracker,
        camera: Camera,
        publisher: Publisher,
        *,
        yaw: float,
        lost_after: float,
        uid_prefix: str,
    ) -> None:
        """``yaw`` is the camera's direction relative to the direction of travel.

        A marker is deleted after ``lost_after`` seconds without a new position.
        """
        self._tracker = tracker
        self._camera = camera
        self._publisher = publisher
        self._yaw = yaw
        self._lost_after = lost_after
        self._uid_prefix = uid_prefix
        self._published: dict[int, Track] = {}
        self._aspects: dict[int, float] = {}
        """Width over height of each object's box when it was last fully in view."""

    def process(self, frame: FrameResult, own: Pose | None) -> list[Sighting]:
        """Handle one frame, and return the objects in it.

        ``own`` is where the bridge was when the frame was taken, or ``None`` if that is not known.
        Objects cannot be placed on the map without it, but they are still tracked.
        """
        if frame.scene_changed:
            self.reset()
        now = frame.timestamp.timestamp()
        changes = self._tracker.update(frame.detections, now)
        for lost in changes.lost:
            self._remove(lost.id)
            self._aspects.pop(lost.id, None)
        sightings = []
        for seen in changes.seen:
            box = seen.detection.box
            if _cut_sides(box, frame) == (False, False) and box.bottom > box.top:
                self._aspects[seen.id] = (box.right - box.left) / (box.bottom - box.top)
            track = self._place(seen, frame, own) if own is not None else None
            sightings.append(Sighting(seen.detection.box, _name(seen), track is not None))
            if track is not None:
                self._published[seen.id] = track
                self._publisher.publish_detection(track)
        # An object can still be in view but out of range, or mostly out of the picture. Its marker
        # would then stay behind at the last known place.
        for id_, track in list(self._published.items()):
            if now - track.timestamp.timestamp() >= self._lost_after:
                self._remove(id_)
        return sightings

    def reset(self) -> None:
        """Forget every object and remove its marker."""
        self._tracker.clear()
        self._aspects.clear()
        for id_ in list(self._published):
            self._remove(id_)

    def _remove(self, id_: int) -> None:
        track = self._published.pop(id_, None)
        if track is not None:
            self._publisher.delete(track)

    def _place(self, seen: TrackedObject, frame: FrameResult, own: Pose) -> Track | None:
        """Work out where an object is, or return ``None`` if that is not possible."""
        box = seen.detection.box
        if box.bottom > frame.searched_to - _MARGIN:
            return None  # Where the object touches the ground is out of view.
        column = self._centre_column(seen, frame)
        if column is None:
            return None
        # The bottom centre of the box is where the object touches the ground.
        ground = self._camera.locate(column, box.bottom, frame.width, frame.height)
        if ground is None:
            return None
        return track_from_detection(
            own.track,
            ground,
            camera_heading=own.heading + self._yaw,
            uid=f"{self._uid_prefix}.{seen.id}",
            callsign=_name(seen),
            remarks=f"{seen.label} {seen.detection.confidence:.2f}",
            timestamp=frame.timestamp,
        )

    def _centre_column(self, seen: TrackedObject, frame: FrameResult) -> float | None:
        """Return the pixel column of the object's centre, or ``None`` if too little is in view.

        For an object cut off by the side of the picture, the box's full width is estimated from
        its height and aspect ratio: the one it had when last fully in view, or else a typical one.
        The bottom edge is kept, though the true one may be out of view too. This mostly adds error
        in range, which tests on a masked video found to stay within the estimated error.
        """
        box = seen.detection.box
        cut_left, cut_right = _cut_sides(box, frame)
        if not cut_left and not cut_right:
            return (box.left + box.right) / 2
        aspect = self._aspects.get(seen.id, _TYPICAL_ASPECT.get(label_group(seen.label)))
        if (cut_left and cut_right) or aspect is None:
            return None
        width = aspect * (box.bottom - box.top)
        if box.right - box.left < _MIN_VISIBLE * width:
            return None
        return box.right - width / 2 if cut_left else box.left + width / 2


def _name(seen: TrackedObject) -> str:
    return f"{seen.label}-{seen.id}"


def _cut_sides(box: Box, frame: FrameResult) -> tuple[bool, bool]:
    """Whether the box is cut off by the left side of the picture, and by the right."""
    return box.left < _MARGIN, box.right > frame.width - _MARGIN
