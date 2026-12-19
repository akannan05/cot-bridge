"""Download the detection model and sample video. They are not committed to the repository.

Uses only the standard library. Each file is pinned by SHA-256, so a changed or corrupted
download is rejected rather than used.
"""

import argparse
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
        Path("models/yolo11n.onnx"),
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx",
        "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
        "AGPL-3.0, Ultralytics",
    ),
    Asset(
        Path("data/sf_drive.hevc"),
        "https://raw.githubusercontent.com/commaai/comma2k19/"
        "4c7f1a6e1957745beadc1def0e7225f559b09a2a/Example_1/"
        "b0c9d2329ad1606b%7C2018-08-02--08-34-47/40/video.hevc",
        "1551393e01bea2dc149d7f01dcbea6e7909f1436b0ddcacf8a3bc5654335cb87",
        "MIT, comma.ai",
    ),
]


def fetch(asset: Asset, directory: Path) -> None:
    name = asset.path
    path = directory / asset.path
    if path.exists() and _digest(path.read_bytes()) == asset.sha256:
        print(f"{name}: already present")
        return
    content = _download(asset.url, str(name))
    if _digest(content) != asset.sha256:
        raise ValueError(f"{name}: checksum mismatch, not saved")
    # Rename into place, so that an interrupted run cannot leave half a file behind.
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(content)
    partial.replace(path)
    print(f"{name}: downloaded {len(content) / 1e6:.1f} MB ({asset.licence})")


def _download(url: str, name: str) -> bytes:
    content = bytearray()
    with urllib.request.urlopen(url, timeout=60) as response:
        size = int(response.headers.get("Content-Length") or 0)
        while chunk := response.read(1 << 18):
            content += chunk
            if sys.stderr.isatty() and size:
                print(f"\r{name}: {len(content) / size:4.0%} ", end="", file=sys.stderr)
    if sys.stderr.isatty():
        print("\r", end="", file=sys.stderr)
    return bytes(content)


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the detection model and sample video")
    parser.add_argument("--dir", type=Path, default=ROOT, help="where to put models/ and data/")
    directory = parser.parse_args().dir
    try:
        for asset in ASSETS:
            fetch(asset, directory)
    except (OSError, ValueError) as error:
        sys.exit(f"fetch failed: {error}")
