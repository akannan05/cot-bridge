"""Encodes video frames for the web page."""

import json
import struct
from typing import Final

import cv2

from cotbridge.inputs.detector import Image
from cotbridge.vision import FrameResult, Sighting

_WIDTH: Final = 640
_JPEG_QUALITY: Final = 70


def encode_preview(
    image: Image, frame: FrameResult, sightings: list[Sighting], view: tuple[float, float]
) -> bytes:
    """Pack one frame as: JSON length (4 bytes, big endian), JSON, JPEG.

    The browser draws the boxes itself. Sending them together with their own frame keeps the two in
    step. All coordinates are fractions of the image size.
    """
    rows, columns = image.shape[:2]
    small = cv2.resize(image, (_WIDTH, max(1, round(rows * _WIDTH / columns))))
    ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    header = {
        "view": view,
        "objects": [
            {
                "box": [
                    round(s.box.left / frame.width, 4),
                    round(s.box.top / frame.height, 4),
                    round(s.box.right / frame.width, 4),
                    round(s.box.bottom / frame.height, 4),
                ],
                "name": s.name,
                "placed": s.placed,
            }
            for s in sightings
        ],
    }
    text = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack(">I", len(text)) + text + jpeg.tobytes()
