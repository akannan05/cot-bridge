"""Download the detection model and sample videos. They are not committed to the repository.

Uses only the standard library. Each file is pinned by SHA-256, so a changed or corrupted
download is rejected rather than used.
"""

import argparse
import hashlib
import sys
import tomllib
import urllib.request
import zlib
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent


class Asset(NamedTuple):
    path: Path
    url: str
    sha256: str
    licence: str
    part: tuple[int, int] | None = None
    """Offset and size of a compressed file inside a larger archive."""


MODEL = Asset(
    Path("models/yolo11n.onnx"),
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx",
    "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
    "AGPL-3.0, Ultralytics",
)


def drive_videos() -> dict[str, Asset]:
    """Return the video of every recorded drive."""
    drives = tomllib.loads((ROOT / "data" / "drives.toml").read_text(encoding="utf-8"))
    return {
        name: Asset(
            Path(f"data/{name}.hevc"),
            drive["video"]["url"],
            drive["video"]["sha256"],
            "MIT, comma.ai",
            (drive["video"]["offset"], drive["video"]["size"]),
        )
        for name, drive in drives.items()
    }


def fetch(asset: Asset, directory: Path) -> None:
    name = asset.path
    path = directory / asset.path
    if path.exists() and _digest(path.read_bytes()) == asset.sha256:
        print(f"{name}: already present")
        return
    content = _download(asset, str(name))
    if _digest(content) != asset.sha256:
        raise ValueError(f"{name}: checksum mismatch, not saved")
    # Rename into place, so that an interrupted run cannot leave half a file behind.
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(content)
    partial.replace(path)
    print(f"{name}: downloaded {len(content) / 1e6:.1f} MB ({asset.licence})")


def _download(asset: Asset, name: str) -> bytes:
    request = urllib.request.Request(asset.url)
    if asset.part is not None:
        offset, size = asset.part
        request.add_header("Range", f"bytes={offset}-{offset + size - 1}")
    content = bytearray()
    with urllib.request.urlopen(request, timeout=60) as response:
        if asset.part is not None and response.status != 206:
            raise ValueError(f"{name}: the server does not support partial downloads")
        size = int(response.headers.get("Content-Length") or 0)
        while chunk := response.read(1 << 18):
            content += chunk
            if sys.stderr.isatty() and size:
                print(f"\r{name}: {len(content) / size:4.0%} ", end="", file=sys.stderr)
    if sys.stderr.isatty():
        print("\r", end="", file=sys.stderr)
    if asset.part is None:
        return bytes(content)
    try:
        return zlib.decompress(content, wbits=-zlib.MAX_WBITS)  # Raw, as stored in a zip file.
    except zlib.error as error:
        raise ValueError(f"{name}: corrupted download: {error}") from error


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    videos = drive_videos()
    parser = argparse.ArgumentParser(description="Download the detection model and sample videos")
    parser.add_argument("--dir", type=Path, default=ROOT, help="where to put models/ and data/")
    parser.add_argument(
        "--drive", choices=[*videos, "all"], default="sf_drive", help="which video to download"
    )
    args = parser.parse_args()
    chosen = list(videos.values()) if args.drive == "all" else [videos[args.drive]]
    try:
        for asset in [MODEL, *chosen]:
            fetch(asset, args.dir)
    except (OSError, ValueError) as error:
        sys.exit(f"fetch failed: {error}")


if __name__ == "__main__":
    main()
