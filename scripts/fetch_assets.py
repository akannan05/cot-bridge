"""Download the detection model and sample video. They are not committed to the repository.

Uses only the standard library. Each file is pinned by SHA-256, so a changed or corrupted
download is rejected rather than used.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent


class Asset(NamedTuple):
    path: Path
    url: str
    sha256: str
    licence: str


ASSETS = [
    Asset(
        ROOT / "models" / "yolo11n.onnx",
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx",
        "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
        "AGPL-3.0, Ultralytics",
    ),
    Asset(
        ROOT / "data" / "sample.mp4",
        "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/"
        "57978890822836f2b4743852f04f62fc511757e4/person-bicycle-car-detection.mp4",
        "452b11b7e0efbd019f1d9570d0c790e90416ad4ad29eec6003872d08443140ef",
        "CC BY 4.0, Intel",
    ),
]


def fetch(asset: Asset) -> None:
    name = asset.path.relative_to(ROOT)
    if asset.path.exists() and _digest(asset.path.read_bytes()) == asset.sha256:
        print(f"{name}: already present")
        return
    with urllib.request.urlopen(asset.url, timeout=60) as response:
        content = response.read()
    if _digest(content) != asset.sha256:
        raise ValueError(f"{name}: checksum mismatch, not saved")
    # Rename into place, so that an interrupted run cannot leave half a file behind.
    partial = asset.path.with_suffix(".part")
    partial.write_bytes(content)
    partial.replace(asset.path)
    print(f"{name}: downloaded, {len(content) / 1e6:.1f} MB ({asset.licence})")


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


if __name__ == "__main__":
    try:
        for asset in ASSETS:
            fetch(asset)
    except (OSError, ValueError) as error:
        sys.exit(f"fetch failed: {error}")
