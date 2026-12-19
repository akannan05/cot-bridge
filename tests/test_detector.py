import asyncio
import time
from contextlib import aclosing
from pathlib import Path

import numpy as np
import pytest

from cotbridge.inputs.detector import (
    Detector,
    Image,
    Schedule,
    Video,
    detect_frames,
    letterbox,
    non_max_suppression,
)
from cotbridge.vision import Detection

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "models" / "yolo11n.onnx"
VIDEO = ROOT / "data" / "sf_drive.hevc"
needs_assets = pytest.mark.skipif(
    not (MODEL.exists() and VIDEO.exists()), reason="run `make assets` first"
)


def make_detector(confidence: float = 0.4) -> Detector:
    return Detector(MODEL, labels=["person", "car"], confidence=confidence, iou=0.45, threads=2)


def test_letterbox_keeps_the_aspect_ratio_and_centres() -> None:
    image = np.zeros((432, 768, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # pure blue, in OpenCV's BGR order
    tensor, scale, left, top = letterbox(image)
    assert tensor.shape == (1, 3, 384, 640)
    assert (scale, left, top) == (pytest.approx(640 / 768), 0, 12)
    assert tensor[0, :, 192, 320].tolist() == [0, 0, 1]  # RGB, scaled to 0-1
    assert tensor[0, :, 0, 320] == pytest.approx([114 / 255] * 3)


def test_letterbox_handles_portrait_images() -> None:
    tensor, _, left, top = letterbox(np.zeros((1280, 720, 3), dtype=np.uint8))
    assert tensor.shape == (1, 3, 640, 384)
    assert (left, top) == (12, 0)


def test_nms_keeps_the_best_of_each_overlapping_group() -> None:
    boxes = np.array(
        [[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32
    )
    scores = np.array([0.6, 0.9, 0.5, 0.7], dtype=np.float32)
    # Box 2 coincides with box 0 but is a different kind of object, like a rider on a bicycle.
    assert non_max_suppression(boxes, scores, np.array([0, 0, 1, 0]), 0.45) == [1, 3, 2]


@pytest.mark.parametrize("content", [None, b"not a model"], ids=["missing", "corrupt"])
def test_bad_model_gives_a_clear_error(tmp_path: Path, content: bytes | None) -> None:
    path = tmp_path / "model.onnx"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(ValueError, match="cannot load detection model"):
        Detector(path, labels=["person"], confidence=0.4, iou=0.45, threads=1)


def test_bad_video_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="video not found"):
        Video(str(tmp_path / "absent.mp4"))
    (tmp_path / "corrupt.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError, match="cannot open video"):
        Video(str(tmp_path / "corrupt.mp4"))


@needs_assets
def test_unknown_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="zeppelin"):
        Detector(MODEL, labels=["zeppelin"], confidence=0.4, iou=0.45, threads=1)


@needs_assets
def test_finds_the_car_in_the_sample_video() -> None:
    with Video(str(VIDEO)) as video:
        image, _ = video.read(skip=405)
    cars = [d for d in make_detector(0.6).detect(image) if d.box.right - d.box.left > 200]
    (car,) = cars
    assert car.label == "car"
    # Checked by eye against the frame: the silver car in the right-hand lane.
    assert car.box.left == pytest.approx(800, abs=20)
    assert car.box.right == pytest.approx(1075, abs=20)
    assert car.box.bottom == pytest.approx(515, abs=20)


@needs_assets
def test_empty_frame_has_no_detections() -> None:
    assert make_detector().detect(np.full((432, 768, 3), 128, dtype=np.uint8)) == []


@needs_assets
def test_video_loops_and_rewinds() -> None:
    with Video(str(VIDEO), fps=20) as video:
        assert video.fps == 20
        first, _ = video.read()
        wrapped, _ = video.read(skip=1300)  # past the end
        assert np.array_equal(first, wrapped)
        video.read(skip=3)
        video.rewind()
        assert np.array_equal(first, video.read()[0])


def play(schedule: Schedule, wake_times: list[float]) -> list[int]:
    """Return which frame of the file is shown at each wake-up."""
    shown, position = [], 0
    for now in wake_times:
        rewind, skip = schedule.advance(now)
        position = skip if rewind else position + skip
        shown.append(position)
        position += 1
    return shown


def test_schedule_plays_in_real_time_and_restarts_with_the_route() -> None:
    schedule = Schedule(start=100.0, period=0.5, fps=10)
    shown = []
    for _ in range(12):
        due = schedule.due()
        shown.append((round(due, 3), *play(schedule, [due])))
    # play() starts each call at position 0, so here it shows the number of frames skipped.
    assert [time for time, _ in shown] == [round(100 + i / 10, 3) for i in range(12)]
    assert all(skipped == 0 for _, skipped in shown)


@pytest.mark.parametrize(
    ("wake_times", "expected"),
    [
        ([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0, 1, 2, 3, 4, 0, 1]),
        ([0.0, 0.35, 0.4], [0, 3, 4]),
        ([0.0, 0.1, 0.72, 0.8], [0, 1, 2, 3]),  # slept through the restart
        ([0.0, 2.31], [0, 3]),  # slept through several
        ([0.25, 0.3], [2, 3]),  # started late
    ],
    ids=["on-time", "late", "across-restart", "several-restarts", "late-start"],
)
def test_schedule_shows_the_frame_that_matches_the_clock(
    wake_times: list[float], expected: list[int]
) -> None:
    assert play(Schedule(start=0.0, period=0.5, fps=10), wake_times) == expected


class SlowDetector(Detector):
    """Takes 0.3 s per frame. The video has 20 frames per second."""

    def __init__(self) -> None:
        self._view = (0.0, 1.0)

    def detect(self, image: Image) -> list[Detection]:
        time.sleep(0.3)
        return []


@pytest.mark.realtime
@needs_assets
def test_slow_detector_skips_frames_instead_of_falling_behind() -> None:
    async def main() -> tuple[float, int]:
        position = 0
        loop = asyncio.get_running_loop()

        class SpyVideo(Video):
            def read(self, skip: int = 0):  # type: ignore[no-untyped-def]  # noqa: ANN202
                nonlocal position
                position += skip + 1
                return super().read(skip)

        with SpyVideo(str(VIDEO), fps=20) as video:
            start = loop.time()
            results = detect_frames(video, SlowDetector(), start=start, period=59.95)
            async with aclosing(results) as frames:
                for _ in range(5):
                    started = loop.time() - start
                    await anext(frames)
        return started, position - 1

    started, frame_shown = asyncio.run(main())
    assert started > 1.2
    assert frame_shown / 20 == pytest.approx(started, abs=0.1)


@needs_assets
def test_searching_part_of_the_image_gives_boxes_in_full_image_coordinates() -> None:
    with Video(str(VIDEO)) as video:
        image, _ = video.read(skip=405)
    part = Detector(MODEL, labels=["car"], confidence=0.6, iou=0.45, threads=2, view=(0.3, 0.8))
    assert part.searched_rows(874) == (262, 699)
    (whole_car,), (part_car,) = (
        [d.box for d in detector.detect(image) if d.box.right - d.box.left > 200]
        for detector in (make_detector(0.6), part)
    )
    for edge in ("left", "top", "right", "bottom"):
        assert getattr(part_car, edge) == pytest.approx(getattr(whole_car, edge), abs=8)
