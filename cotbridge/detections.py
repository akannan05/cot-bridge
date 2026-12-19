"""Turns per-frame detections into published markers: track, locate, publish, delete."""

from cotbridge.geo import Camera
from cotbridge.inputs.detector import FrameResult
from cotbridge.normalizer import track_from_detection
from cotbridge.track import Track
from cotbridge.tracker import IouTracker
from cotbridge.transport import Publisher


class DetectionStage:
    def __init__(
        self, tracker: IouTracker, camera: Camera, publisher: Publisher, *, uid_prefix: str
    ) -> None:
        self._tracker = tracker
        self._camera = camera
        self._publisher = publisher
        self._uid_prefix = uid_prefix
        self._published: dict[int, Track] = {}

    def process(self, frame: FrameResult, own: Track | None) -> None:
        """Handle one frame.

        ``own`` is the bridge's position, or ``None`` if it is not currently known. Objects cannot
        be placed on the map without it, but they are still tracked.
        """
        changes = self._tracker.update(frame.detections, frame.timestamp.timestamp())
        for lost in changes.lost:
            track = self._published.pop(lost.id, None)
            if track is not None:
                self._publisher.delete(track)
        if own is None:
            return
        for seen in changes.seen:
            box = seen.detection.box
            # The bottom centre of the box is where the object touches the ground.
            ground = self._camera.locate(
                (box.left + box.right) / 2, box.bottom, frame.width, frame.height
            )
            if ground is None:
                continue
            track = track_from_detection(
                own,
                ground,
                uid=f"{self._uid_prefix}.{seen.id}",
                callsign=f"{seen.label}-{seen.id}",
                remarks=f"{seen.label} {seen.detection.confidence:.2f}",
                timestamp=frame.timestamp,
            )
            self._published[seen.id] = track
            self._publisher.publish_detection(track)

    def close(self) -> None:
        """Remove every marker, so that none outlives the bridge."""
        for track in self._published.values():
            self._publisher.delete(track)
        self._published.clear()
