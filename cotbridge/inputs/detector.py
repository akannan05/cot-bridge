"""Object detection on a video file or webcam: YOLO through ONNX Runtime, on the CPU."""

import ast
import asyncio
import logging
import math
from collections.abc import AsyncGenerator, Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Self

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

log = logging.getLogger(__name__)

Image = NDArray[np.uint8]
Floats = NDArray[np.float32]

_INPUT_SIZE: Final = 640
_STRIDE: Final = 32
_PADDING_GRAY: Final = 114  # The value YOLO was trained with.

# The small model wavers between these for a single vehicle, so NMS and tracking treat them alike.
_SAME_OBJECT: Final = {"truck": "car", "bus": "car"}


@dataclass(frozen=True, slots=True)
class Box:
    """Pixel rectangle. Origin is the top left of the image, y points down."""

    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True, slots=True)
class Detection:
    box: Box
    label: str
    confidence: float


@dataclass(frozen=True, slots=True)
class FrameResult:
    """What was seen in one frame, and when the frame was taken."""

    timestamp: datetime
    width: int
    height: int
    detections: list[Detection]


def label_group(label: str) -> str:
    """Return the name shared by labels that may describe the same physical object."""
    return _SAME_OBJECT.get(label, label)


class Detector:
    """YOLO11 (or v8) detection model exported to ONNX without built-in NMS."""

    def __init__(
        self, model: Path, *, labels: Collection[str], confidence: float, iou: float, threads: int
    ) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # Without this, idle workers busy-wait between frames and burn CPU for nothing.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            self._session = ort.InferenceSession(
                str(model), options, providers=["CPUExecutionProvider"]
            )
            names = ast.literal_eval(self._session.get_modelmeta().custom_metadata_map["names"])
        except Exception as error:  # ONNX Runtime's exceptions share no public base class.
            raise ValueError(f"cannot load detection model {model}: {error}") from error
        unknown = set(labels) - set(names.values())
        if unknown:
            raise ValueError(f"model {model} has no classes named {sorted(unknown)}")

        self._input = self._session.get_inputs()[0].name
        self._class_ids = np.array([i for i, name in names.items() if name in labels])
        self._names: dict[int, str] = names
        groups = sorted({label_group(name) for name in names.values()})
        self._group_ids = {i: groups.index(label_group(name)) for i, name in names.items()}
        self._confidence = confidence
        self._iou = iou

    def detect(self, image: Image) -> list[Detection]:
        """Find objects in a BGR image."""
        tensor, scale, pad_x, pad_y = letterbox(image)
        output = np.asarray(self._session.run(None, {self._input: tensor})[0])[0]  # (84, anchors)

        scores = output[4:][self._class_ids]
        best = scores.argmax(axis=0)
        confidence = scores.max(axis=0)
        keep = confidence >= self._confidence
        if not keep.any():
            return []
        confidence = confidence[keep]
        class_ids = self._class_ids[best[keep]]

        center_x, center_y, width, height = output[:4, keep]
        boxes = np.stack(
            [
                center_x - width / 2,
                center_y - height / 2,
                center_x + width / 2,
                center_y + height / 2,
            ],
            axis=1,
        )
        # Undo the letterbox, then clip to the image.
        boxes = (boxes - [pad_x, pad_y, pad_x, pad_y]) / scale
        rows, columns = image.shape[:2]
        boxes = boxes.clip(0, [columns, rows, columns, rows]).astype(np.float32)

        groups = np.array([self._group_ids[int(i)] for i in class_ids])
        return [
            Detection(
                Box(*(float(edge) for edge in boxes[i])),
                self._names[int(class_ids[i])],
                float(confidence[i]),
            )
            for i in non_max_suppression(boxes, confidence, groups, self._iou)
        ]


def letterbox(image: Image) -> tuple[Floats, float, int, int]:
    """Scale to fit the model input, keeping the aspect ratio, and pad with gray.

    Pads only up to the next multiple of the model's stride instead of a full square, which makes
    a 16:9 frame 40% smaller and so faster. Returns the NCHW tensor, the scale, and the left and
    top padding.
    """
    rows, columns = image.shape[:2]
    scale = _INPUT_SIZE / max(rows, columns)
    new_rows, new_columns = max(1, round(rows * scale)), max(1, round(columns * scale))
    resized = cv2.resize(image, (new_columns, new_rows), interpolation=cv2.INTER_LINEAR)

    full_rows = math.ceil(new_rows / _STRIDE) * _STRIDE
    full_columns = math.ceil(new_columns / _STRIDE) * _STRIDE
    top, left = (full_rows - new_rows) // 2, (full_columns - new_columns) // 2
    canvas = np.full((full_rows, full_columns, 3), _PADDING_GRAY, dtype=np.uint8)
    canvas[top : top + new_rows, left : left + new_columns] = resized

    rgb = canvas[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(rgb, dtype=np.float32)[None] / np.float32(255), scale, left, top


def non_max_suppression(
    boxes: Floats, scores: Floats, groups: NDArray[Any], iou_threshold: float
) -> list[int]:
    """Drop boxes that overlap a better-scoring box of the same group.

    Returns the indices to keep, best score first.
    """
    order = np.argsort(-scores, kind="stable")
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        top_left = np.maximum(boxes[best, :2], boxes[rest, :2])
        bottom_right = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        overlap = (bottom_right - top_left).clip(0).prod(axis=1)
        union = areas[best] + areas[rest] - overlap
        duplicate = (overlap > iou_threshold * union) & (groups[rest] == groups[best])
        order = rest[~duplicate]
    return keep


class Video:
    """Frames from a file, replayed in a loop at its own speed, or from a webcam."""

    def __init__(self, source: str) -> None:
        """Open a file path, or a webcam given by its index (``"0"``)."""
        self.is_live = source.isdecimal()
        if not self.is_live and not Path(source).is_file():
            raise FileNotFoundError(f"video not found: {source}")
        self._source = source
        self._capture = cv2.VideoCapture(int(source) if self.is_live else source)
        if not self._capture.isOpened():
            raise ValueError(f"cannot open video source {source!r}")
        if self.is_live:
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Prefer fresh frames to old ones.
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps: float = fps if 0 < fps < 1000 else 30.0

    def read(self, skip: int = 0) -> tuple[Image, datetime]:
        """Return the next frame and its capture time, after skipping ``skip`` frames."""
        requested = datetime.now(UTC)
        for _ in range(skip):
            self._capture.grab()
        ok, image = self._capture.read()
        if not ok and not self.is_live:  # End of file: start again.
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, image = self._capture.read()
        if not ok:
            raise RuntimeError(f"video source {self._source!r} stopped delivering frames")
        # A webcam blocks until a frame is taken. A file's frame is "taken" when it falls due, so
        # that decoding counts towards latency.
        return np.asarray(image, dtype=np.uint8), datetime.now(UTC) if self.is_live else requested

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


async def detect_frames(video: Video, detector: Detector) -> AsyncGenerator[FrameResult, None]:
    """Yield results forever. Decoding and inference run in a worker thread.

    A file plays in real time. If inference cannot keep up, frames are skipped, as they would be
    with a camera, so that results never lag further and further behind.
    """

    def process(skip: int) -> FrameResult:
        image, timestamp = video.read(skip)
        rows, columns = image.shape[:2]
        return FrameResult(timestamp, columns, rows, detector.detect(image))

    loop = asyncio.get_running_loop()
    start = loop.time()
    index = 0  # of the next frame in the file
    # Leaving this block waits for the running frame, so the video is never closed under it.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector") as pool:
        while True:
            skip = 0
            if not video.is_live:
                await asyncio.sleep(max(0.0, start + index / video.fps - loop.time()))
                skip = max(0, int((loop.time() - start) * video.fps) - index)
                index += skip + 1
            yield await loop.run_in_executor(pool, process, skip)
