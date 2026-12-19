import asyncio
import itertools
import json
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from cotbridge import app, detection_runner
from cotbridge.config import Config
from cotbridge.inputs.detector import Image, Video
from cotbridge.preview import encode_preview
from cotbridge.transport import UdpSender
from cotbridge.vision import Box, FrameResult, Sighting

ROOT = Path(__file__).parent.parent
needs_assets = pytest.mark.skipif(
    not ((ROOT / "models/yolo11n.onnx").exists() and (ROOT / "data/sf_drive.hevc").exists()),
    reason="run `make assets` first",
)


@pytest.mark.realtime
@needs_assets
def test_a_broken_camera_does_not_stop_gps_and_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[float, str]] = []
    reads = 0
    real_read = Video.read

    def read(self: Video, skip: int = 0) -> tuple[Image, datetime]:
        nonlocal reads
        reads += 1
        if 10 <= reads < 12:  # fails, and fails again on the first retry
            raise RuntimeError("camera unplugged")
        return real_read(self, skip)

    def send(self: UdpSender, datagram: bytes) -> bool:
        event = ET.fromstring(datagram)
        sent.append((asyncio.get_running_loop().time(), event.attrib["type"]))
        return True

    monkeypatch.setattr(Video, "read", read)
    monkeypatch.setattr(UdpSender, "send", send)
    monkeypatch.setattr(detection_runner, "_RETRY_S", 0.4)
    config = Config.model_validate(
        {
            "gps": {"gpx_path": ROOT / "data/sf_drive.gpx", "rate_hz": 10},
            "detection": {
                "source": str(ROOT / "data/sf_drive.hevc"),
                "model_path": ROOT / "models/yolo11n.onnx",
            },
            "web": {"enabled": False},
        }
    )

    async def main() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(app.run(config), 3.0)

    asyncio.run(main())
    positions = [time for time, kind in sent if kind == "a-f-G-U-C"]
    gaps = [b - a for a, b in itertools.pairwise(positions)]
    assert max(gaps) < 0.3  # 10 Hz, without interruption
    assert reads > 15  # the video came back
    last_position = max(i for i, (_, kind) in enumerate(sent) if kind == "a-f-G-U-C")
    assert "a-u-G" in {kind for _, kind in sent}
    assert {kind for _, kind in sent[last_position + 1 :]} <= {"t-x-d-d"}


def test_vision_libraries_are_not_loaded_without_detection() -> None:
    code = "import sys, cotbridge.app; print({'cv2', 'onnxruntime'} & set(sys.modules))"
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert output.stdout.strip() == "set()"


def test_preview_packs_boxes_with_their_frame() -> None:
    image = np.zeros((874, 1164, 3), dtype=np.uint8)
    frame = FrameResult(
        timestamp=datetime.now(UTC), width=1164, height=874, searched_to=699, detections=[]
    )
    sightings = [Sighting(Box(291, 437, 582, 874), "car-1", True)]
    data = encode_preview(image, frame, sightings, (0.3, 0.8))
    (length,) = struct.unpack(">I", data[:4])
    assert json.loads(data[4 : 4 + length]) == {
        "view": [0.3, 0.8],
        "objects": [{"box": [0.25, 0.5, 0.5, 1.0], "name": "car-1", "placed": True}],
    }
    decoded = cv2.imdecode(np.frombuffer(data[4 + length :], np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (481, 640, 3)
