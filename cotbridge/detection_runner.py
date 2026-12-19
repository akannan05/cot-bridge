"""Runs the camera and the detector.

This module loads OpenCV and ONNX Runtime, which triple the memory use of the bridge. It is only
imported when detection is enabled.
"""

import asyncio
import logging
import secrets
from contextlib import aclosing

from cotbridge.config import Config
from cotbridge.detections import DetectionStage
from cotbridge.geo import Camera
from cotbridge.inputs.detector import Detector, Video, detect_frames
from cotbridge.metrics import Metrics
from cotbridge.position import OwnPosition
from cotbridge.preview import encode_preview
from cotbridge.tracker import IouTracker
from cotbridge.transport import Publisher
from cotbridge.web.feed import VideoFeed

log = logging.getLogger(__name__)

_RETRY_S = 5.0


class DetectionRunner:
    """Feeds video through the detector to the detection stage, and to the camera view."""

    def __init__(self, config: Config, preview: VideoFeed | None) -> None:
        """Open the model and the video, so that mistakes in the settings show up at startup."""
        settings = config.detection
        if not settings.model_path.is_file():
            raise FileNotFoundError(f"model not found: {settings.model_path} (run `make assets`)")
        self._view = (settings.view_top, settings.view_bottom)
        self._detector = Detector(
            settings.model_path,
            labels=settings.labels,
            confidence=settings.confidence,
            iou=settings.nms_iou,
            threads=settings.threads,
            view=self._view,
        )
        self._video = Video(settings.source, settings.fps)
        self._preview = preview

    async def run(
        self,
        config: Config,
        publisher: Publisher,
        own: OwnPosition,
        metrics: Metrics,
        *,
        start: float,
        period: float,
    ) -> None:
        """Process video until cancelled, restarting after failures.

        A broken camera must not stop the bridge from reporting its own position.
        """
        stage = _make_stage(config, publisher)
        try:
            while True:
                try:
                    await self._process(stage, own, metrics, start, period)
                except Exception:
                    log.exception("detector failed", extra={"retry_seconds": _RETRY_S})
                    metrics.detector_failures.inc()
                    stage.reset()
                    await asyncio.sleep(_RETRY_S)
        finally:
            stage.reset()  # So that no marker outlives the bridge.
            self._video.close()

    async def _process(
        self,
        stage: DetectionStage,
        own: OwnPosition,
        metrics: Metrics,
        start: float,
        period: float,
    ) -> None:
        if not self._video.is_open:
            # In a thread, because opening a camera can take seconds.
            await asyncio.to_thread(self._video.rewind)
        try:
            results = detect_frames(self._video, self._detector, start=start, period=period)
            async with aclosing(results) as frames:
                async for frame, image in frames:
                    metrics.frame_processed()
                    sightings = stage.process(frame, own.at(frame.timestamp))
                    if self._preview is not None and self._preview.has_viewers:
                        self._preview.publish(
                            await asyncio.to_thread(
                                encode_preview, image, frame, sightings, self._view
                            )
                        )
        except Exception:
            self._video.close()  # Start again with a fresh connection to the camera.
            raise


def _make_stage(config: Config, publisher: Publisher) -> DetectionStage:
    settings = config.detection
    return DetectionStage(
        IouTracker(
            min_iou=settings.track_iou,
            min_hits=settings.min_hits,
            lost_after=settings.lost_after_seconds,
        ),
        Camera(**config.camera.model_dump(exclude={"yaw_deg"})),
        publisher,
        yaw=config.camera.yaw_deg,
        lost_after=settings.lost_after_seconds,
        # Object numbers restart at 1 with the bridge. The random part stops a viewer from
        # confusing new objects with ones it still remembers from the previous run.
        uid_prefix=f"{config.bridge.uid}.{secrets.token_hex(2)}",
    )
