"""Measure how well objects cut off by the side of the picture are placed. Prints JSON.

There is no ground truth beyond the edge of a video, so this makes a narrower camera instead: the
outer quarter of each side of every frame is painted gray, which leaves the central half. Objects
that run past the edge of the central half are placed by the detection stage, as the bridge would
place them, and compared with where the full picture places them. The narrower camera keeps the
focal length, so every pixel looks along the same ray in both.

It also reports how many sightings the full picture puts on the map, with and without placing
objects that are cut off, and the typical box shapes that the detection stage falls back on.

Run it with `make evaluate-cutoff`. It needs every drive's video (`make assets DRIVE=all`) and takes
about a minute per drive.
"""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from cotbridge.config import Config
from cotbridge.detections import DetectionStage
from cotbridge.drives import load_manifest
from cotbridge.geo import Camera, destination_point, distance_and_bearing
from cotbridge.inputs.detector import Detector, Video
from cotbridge.position import Pose
from cotbridge.track import TYPE_SELF, Track
from cotbridge.tracker import IouTracker, iou
from cotbridge.vision import Box, Detection, FrameResult, label_group

_FRAMES = 1200  # One minute at 20 frames per second: a whole drive.
_MASK_GRAY = 114
_MIN_MATCH = 0.5  # IoU of a narrow box with the same object's full box, cut to the narrow view.
_MARGIN = 2.0  # As in the detection stage.
_MIN_BOXES = 20  # Fewer whole boxes than this give no useful median shape.
_START = datetime(2026, 1, 1, tzinfo=UTC)
# Facing north from the origin. An own error of 0 leaves only the camera's in each marker's ce.
_OWN = Pose(
    Track(
        uid="own",
        callsign="own",
        cot_type=TYPE_SELF,
        lat=0,
        lon=0,
        hae=0,
        ce=0,
        le=0,
        timestamp=_START,
    ),
    heading=0,
)


class _Recorder:
    """Stands in for the publisher, and keeps every placement of the current frame."""

    def __init__(self) -> None:
        self.placed: dict[str, Track] = {}

    def publish_detection(self, track: Track) -> None:
        self.placed[track.callsign] = track

    def delete(self, track: Track) -> None:
        pass


@dataclass
class _Totals:
    errors: list[float] = field(default_factory=list)
    """Metres between a cut-off object's marker and where the full picture puts it."""
    within_ce: int = 0
    sightings: int = 0
    placed: int = 0
    placed_whole: int = 0
    objects: set[tuple[str, str]] = field(default_factory=set)
    objects_whole: set[tuple[str, str]] = field(default_factory=set)
    aspects: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))


def _stage(config: Config, camera: Camera, recorder: _Recorder) -> DetectionStage:
    settings = config.detection
    return DetectionStage(
        IouTracker(
            min_iou=settings.track_iou,
            min_hits=settings.min_hits,
            lost_after=settings.lost_after_seconds,
        ),
        camera,
        recorder,  # type: ignore[arg-type]
        yaw=0,
        lost_after=settings.lost_after_seconds,
        uid_prefix="eval",
    )


def _narrow(camera: Camera, width: int, visible: int) -> Camera:
    """The same camera, seeing only the central ``visible`` columns of each ``width``."""
    focal = width / 2 / math.tan(math.radians(camera.hfov_deg) / 2)
    hfov = math.degrees(2 * math.atan(visible / 2 / focal))
    return Camera(
        pitch_deg=camera.pitch_deg,
        height_m=camera.height_m,
        hfov_deg=hfov,
        max_range_m=camera.max_range_m,
        aim_error_deg=camera.aim_error_deg,
    )


def _is_whole(box: Box, width: float) -> bool:
    return box.left >= _MARGIN and box.right <= width - _MARGIN


def _truth(
    box: Box, label: str, full: list[Detection], camera: Camera, frame: FrameResult, cut: int
) -> tuple[float, float] | None:
    """Where the full picture places the object in ``box`` (in narrow-view pixels), if it can."""
    in_full = Box(box.left + cut, box.top, box.right + cut, box.bottom)
    best, match = _MIN_MATCH, None
    for candidate in full:
        if label_group(candidate.label) != label_group(label):
            continue
        b = candidate.box
        overlap = iou(
            in_full, Box(max(b.left, cut), b.top, min(b.right, frame.width - cut), b.bottom)
        )
        if overlap >= best:
            best, match = overlap, b
    if (
        match is None
        or not _is_whole(match, frame.width)
        or match.bottom > frame.searched_to - _MARGIN
    ):
        return None
    ground = camera.locate((match.left + match.right) / 2, match.bottom, frame.width, frame.height)
    if ground is None:
        return None
    return destination_point(_OWN.track.lat, _OWN.track.lon, ground.bearing, ground.distance)


def evaluate(name: str, totals: _Totals) -> None:
    config = Config.load().with_drive(name)
    settings = config.detection
    detector = Detector(
        settings.model_path,
        labels=settings.labels,
        confidence=settings.confidence,
        iou=settings.nms_iou,
        threads=settings.threads,
        view=(settings.view_top, settings.view_bottom),
    )
    camera = Camera(**config.camera.model_dump(exclude={"yaw_deg"}))
    full_recorder, narrow_recorder = _Recorder(), _Recorder()
    full_stage = _stage(config, camera, full_recorder)
    narrow_stage: DetectionStage | None = None
    with Video(settings.source, settings.fps) as video:
        for index in range(_FRAMES):
            image, _ = video.read()
            rows, columns = image.shape[:2]
            cut = columns // 4
            visible = columns - 2 * cut
            if narrow_stage is None:
                narrow_stage = _stage(config, _narrow(camera, columns, visible), narrow_recorder)
            timestamp = _START + timedelta(seconds=index / video.fps)
            searched_to = detector.searched_rows(rows)[1]
            full = detector.detect(image)

            masked = image.copy()
            masked[:, :cut] = _MASK_GRAY
            masked[:, columns - cut :] = _MASK_GRAY
            narrow = []
            for detection in detector.detect(masked):
                b = detection.box
                left, right = max(b.left, cut) - cut, min(b.right, columns - cut) - cut
                if right - left > 2 * _MARGIN:
                    narrow.append(
                        Detection(
                            Box(left, b.top, right, b.bottom), detection.label, detection.confidence
                        )
                    )

            full_frame = FrameResult(
                timestamp=timestamp,
                width=columns,
                height=rows,
                searched_to=searched_to,
                detections=full,
            )
            full_recorder.placed.clear()
            for sighting in full_stage.process(full_frame, _OWN):
                totals.sightings += 1
                whole = _is_whole(sighting.box, columns)
                if whole and sighting.box.bottom > sighting.box.top:
                    b = sighting.box
                    group = label_group(sighting.name.rsplit("-", 1)[0])
                    totals.aspects[group].append((b.right - b.left) / (b.bottom - b.top))
                if sighting.placed:
                    totals.placed += 1
                    totals.objects.add((name, sighting.name))
                    if whole:
                        totals.placed_whole += 1
                        totals.objects_whole.add((name, sighting.name))

            narrow_frame = FrameResult(
                timestamp=timestamp,
                width=visible,
                height=rows,
                searched_to=searched_to,
                detections=narrow,
            )
            narrow_recorder.placed.clear()
            for sighting in narrow_stage.process(narrow_frame, _OWN):
                marker = narrow_recorder.placed.get(sighting.name)
                if marker is None or _is_whole(sighting.box, visible):
                    continue
                label = sighting.name.rsplit("-", 1)[0]
                truth = _truth(sighting.box, label, full, camera, full_frame, cut)
                if truth is None:
                    continue
                error = distance_and_bearing(marker.lat, marker.lon, *truth)[0]
                totals.errors.append(error)
                totals.within_ce += error <= marker.ce
    print(f"{name}: {len(totals.errors)} cut-off sightings so far", file=sys.stderr)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def summarise(drives: list[str], totals: _Totals) -> dict[str, Any]:
    errors = totals.errors
    return {
        "drives": drives,
        "cut_off_sightings": len(errors),
        "error_m": {
            "p50": round(statistics.median(errors), 2),
            "p95": round(_percentile(errors, 0.95), 2),
        },
        "within_camera_error_percent": round(100 * totals.within_ce / len(errors), 1),
        "sightings": totals.sightings,
        "placed_percent": {
            "whole_boxes_only": round(100 * totals.placed_whole / totals.sightings, 1),
            "with_cut_off_boxes": round(100 * totals.placed / totals.sightings, 1),
        },
        "objects_on_map": {
            "whole_boxes_only": len(totals.objects_whole),
            "with_cut_off_boxes": len(totals.objects),
        },
        "median_aspect": {
            group: {"median": round(statistics.median(values), 2), "boxes": len(values)}
            for group, values in sorted(totals.aspects.items())
            if len(values) >= _MIN_BOXES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--drive", action="append", help="a drive to use, repeatable (default: all)"
    )
    parser.add_argument("--output", type=Path, help="also write the JSON to this file")
    args = parser.parse_args()
    drives: list[str] = args.drive or list(load_manifest())
    totals = _Totals()
    for name in drives:
        evaluate(name, totals)
    result = json.dumps(summarise(drives, totals), indent=2)
    print(result)
    if args.output is not None:
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
