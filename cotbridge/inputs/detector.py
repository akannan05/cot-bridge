"""Object detection on a video file or webcam: YOLO through ONNX Runtime, on the CPU."""

import ast
import asyncio
import logging
import math
from collections.abc import AsyncGenerator, Collection
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Self

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from cotbridge.vision import Box, Detection, FrameResult, label_group

log = logging.getLogger(__name__)

Image = NDArray[np.uint8]
Floats = NDArray[np.float32]

_INPUT_SIZE: Final = 640
_STRIDE: Final = 32
_DECODER_THREADS: Final = 2
_PADDING_GRAY: Final = 114  # The value YOLO was trained with.

# Frames are small. Splitting a resize over every core costs more than it saves.
cv2.setNumThreads(1)


class Detector:
    """YOLO11 (or v8) detection model exported to ONNX without built-in NMS."""

    def __init__(
        self,
        model: Path,
        *,
        labels: Collection[str],
        confidence: float,
        iou: float,
        threads: int,
        view: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """Load the model.

        ``view`` is the part of the image to search, as top and bottom fractions of its height.
        Leaving out sky and the vehicle's own bonnet saves time without losing resolution.
        """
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
        self._view = view

    def searched_rows(self, height: int) -> tuple[int, int]:
        """Return the first row searched in an image, and the row after the last."""
        top, bottom = self._view
        return int(height * top), max(int(height * top) + 1, round(height * bottom))

    def detect(self, image: Image) -> list[Detection]:
        """Find objects in a BGR image."""
        first_row, end_row = self.searched_rows(image.shape[0])
        image = image[first_row:end_row]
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
        boxes[:, [1, 3]] += first_row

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
    new_rows, new_columns = max(1, int(rows * scale)), max(1, int(columns * scale))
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
    """Frames from a file or a webcam."""

    def __init__(self, source: str, fps: float | None = None) -> None:
        """Open a file path, or a webcam given by its index (``"0"``).

        ``fps`` overrides the frame rate stated by the file. Raw streams do not have one.
        """
        self.is_live = source.isdecimal()
        if not self.is_live and not Path(source).is_file():
            raise FileNotFoundError(f"video not found: {source}")
        self._source = source
        self._capture = self._open()
        stated = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps: float = fps or (stated if 0 < stated < 1000 else 30.0)

    def read(self, skip: int = 0) -> tuple[Image, datetime]:
        """Return the next frame and its capture time, after skipping ``skip`` frames."""
        requested = datetime.now(UTC)
        for _ in range(skip):
            self._capture.grab()
        ok, image = self._capture.read()
        if not ok and not self.is_live:  # End of file: start again.
            self.rewind()
            ok, image = self._capture.read()
        if not ok:
            raise RuntimeError(f"video source {self._source!r} stopped delivering frames")
        # A webcam blocks until a frame is taken. A file's frame is "taken" when it falls due, so
        # that decoding counts towards latency.
        return np.asarray(image, dtype=np.uint8), datetime.now(UTC) if self.is_live else requested

    @property
    def is_open(self) -> bool:
        return bool(self._capture.isOpened())

    def rewind(self) -> None:
        # Reopening works for every format. Raw streams cannot seek.
        self._capture.release()
        self._capture = self._open()

    def close(self) -> None:
        self._capture.release()

    def _open(self) -> cv2.VideoCapture:
        if self.is_live:
            capture = cv2.VideoCapture(int(self._source))
        else:
            # By default FFmpeg starts a thread per core, which wastes CPU on a video this size.
            capture = cv2.VideoCapture(
                self._source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, _DECODER_THREADS]
            )
        if not capture.isOpened():
            raise ValueError(f"cannot open video source {self._source!r}")
        if self.is_live:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Prefer fresh frames to old ones.
        return capture

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class Schedule:
    """Decides which frame of a file to show when, so that it stays in step with the GPS track.

    Both start at the same moment and start over together every ``period`` seconds. A video that is
    shorter than the period repeats by itself in the meantime.
    """

    def __init__(self, *, start: float, period: float, fps: float) -> None:
        self._start = start
        self._period = period
        self._fps = fps
        self._per_cycle = max(1, math.ceil(period * fps - 1e-6))
        self._next = (0, 0)

    def due(self) -> float:
        """When the next frame should be shown."""
        cycle, index = self._next
        return self._start + cycle * self._period + index / self._fps

    def advance(self, now: float) -> tuple[bool, int]:
        """Choose the frame to show at ``now``, and move on to the one after it.

        Returns whether to rewind first, and how many frames to skip.
        """
        cycle, index = self._next
        now_cycle, phase = divmod(max(0.0, now - self._start), self._period)
        # The small addition absorbs rounding when waking up exactly on time.
        now_index = min(self._per_cycle - 1, int(phase * self._fps + 1e-6))
        target = max((cycle, index), (int(now_cycle), now_index))
        rewind = target[0] != cycle or (index == 0 and cycle > 0)
        skip = target[1] - (0 if rewind else index)
        following = target[1] + 1
        self._next = (target[0], following) if following < self._per_cycle else (target[0] + 1, 0)
        return rewind, skip


async def detect_frames(
    video: Video, detector: Detector, *, start: float, period: float
) -> AsyncGenerator[tuple[FrameResult, Image], None]:
    """Yield results, with their images, forever. Decoding and inference run in a worker thread.

    A file plays in real time from ``start``, on the event loop's clock, and begins again every
    ``period`` seconds. If inference cannot keep up, frames are skipped, as they would be with a
    camera, so that results never lag further and further behind.
    """

    def process(rewind: bool, skip: int) -> tuple[FrameResult, Image]:
        if rewind:
            video.rewind()
        image, timestamp = video.read(skip)
        rows, columns = image.shape[:2]
        result = FrameResult(
            timestamp=timestamp,
            width=columns,
            height=rows,
            searched_to=detector.searched_rows(rows)[1],
            detections=detector.detect(image),
            scene_changed=rewind,
        )
        return result, image

    loop = asyncio.get_running_loop()
    schedule = Schedule(start=start, period=period, fps=video.fps)
    # Leaving this block waits for the running frame, so the video is never closed under it.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector") as pool:
        while True:
            rewind, skip = False, 0
            if not video.is_live:
                await asyncio.sleep(max(0.0, schedule.due() - loop.time()))
                rewind, skip = schedule.advance(loop.time())
            yield await loop.run_in_executor(pool, process, rewind, skip)
