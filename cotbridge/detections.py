"""Turns per-frame detections into published markers: track, locate, publish, delete."""

from cotbridge.geo import Camera
from cotbridge.normalizer import track_from_detection
from cotbridge.position import Pose
from cotbridge.track import Track
from cotbridge.tracker import IouTracker, TrackedObject
from cotbridge.transport import Publisher
from cotbridge.vision import Box, FrameResult, Sighting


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
        sightings = []
        for seen in changes.seen:
            track = self._place(seen, frame, own) if own is not None else None
            sightings.append(Sighting(seen.detection.box, _name(seen), track is not None))
            if track is not None:
                self._published[seen.id] = track
                self._publisher.publish_detection(track)
        # An object can still be in view but out of range, or half out of the picture. Its marker
        # would then stay behind at the last known place.
        for id_, track in list(self._published.items()):
            if now - track.timestamp.timestamp() >= self._lost_after:
                self._remove(id_)
        return sightings

    def reset(self) -> None:
        """Forget every object and remove its marker."""
        self._tracker.clear()
        for id_ in list(self._published):
            self._remove(id_)

    def _remove(self, id_: int) -> None:
        track = self._published.pop(id_, None)
        if track is not None:
            self._publisher.delete(track)

    def _place(self, seen: TrackedObject, frame: FrameResult, own: Pose) -> Track | None:
        """Work out where an object is, or return ``None`` if that is not possible."""
        box = seen.detection.box
        if _cut_off(box, frame):
            return None
        # The bottom centre of the box is where the object touches the ground.
        ground = self._camera.locate(
            (box.left + box.right) / 2, box.bottom, frame.width, frame.height
        )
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


def _name(seen: TrackedObject) -> str:
    return f"{seen.label}-{seen.id}"


def _cut_off(box: Box, frame: FrameResult) -> bool:
    """Whether the box touches the side or bottom of the searched area.

    The rest of the object is then out of view, and with it the true bottom centre.
    """
    margin = 2.0
    return (
        box.left < margin
        or box.right > frame.width - margin
        or box.bottom > frame.searched_to - margin
    )
