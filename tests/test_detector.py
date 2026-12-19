import asyncio
import time
from contextlib import aclosing
from pathlib import Path

import numpy as np
import pytest

from cotbridge.inputs.detector import (
    Detection,
    Detector,
    Image,
    Video,
    detect_frames,
    letterbox,
    non_max_suppression,
)

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "models" / "yolo11n.onnx"
VIDEO = ROOT / "data" / "sample.mp4"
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
def test_finds_the_person_in_the_sample_video() -> None:
    with Video(str(VIDEO)) as video:
        image, _ = video.read(skip=30)
    (person,) = make_detector().detect(image)
    assert person.label == "person"
    # Checked by eye against the frame: feet at about (543, 387).
    assert (person.box.left + person.box.right) / 2 == pytest.approx(560, abs=15)
    assert person.box.bottom == pytest.approx(390, abs=10)


@needs_assets
def test_empty_frame_has_no_detections() -> None:
    assert make_detector().detect(np.full((432, 768, 3), 128, dtype=np.uint8)) == []


@needs_assets
def test_video_loops() -> None:
    with Video(str(VIDEO)) as video:
        first, _ = video.read()
        again, _ = video.read(skip=700)  # past the end
        assert np.array_equal(first, again)


class SlowDetector(Detector):
    """Takes 0.3 s per frame. The video has 12 frames per second."""

    def __init__(self) -> None:
        pass

    def detect(self, image: Image) -> list[Detection]:
        time.sleep(0.3)
        return []


@needs_assets
def test_slow_detector_skips_frames_instead_of_falling_behind() -> None:
    skips = []

    class SpyVideo(Video):
        def read(self, skip: int = 0):  # type: ignore[no-untyped-def]  # noqa: ANN202
            skips.append(skip)
            return super().read(skip)

    async def main() -> None:
        with SpyVideo(str(VIDEO)) as video:
            async with aclosing(detect_frames(video, SlowDetector())) as frames:
                for _ in range(5):
                    await anext(frames)

    asyncio.run(main())
    # Each result takes 0.3 s, or 3.6 frames: of every 3 to 4 frames, all but one are skipped.
    assert skips[0] == 0
    assert all(2 <= skip <= 4 for skip in skips[1:])
