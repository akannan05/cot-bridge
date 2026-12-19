"""Add a drive from the comma2k19 dataset: its GPS track, and where to download the matching video.

    uv run python scripts/add_drive.py NAME SEGMENT DESCRIPTION

SEGMENT is a one-minute recording, such as "Chunk_1/b0c9d2329ad1606b|2018-08-02--08-34-47/40". The
dataset has 2019 of them: https://huggingface.co/datasets/commaai/comma2k19

Writes data/NAME.gpx and an entry in data/drives.toml. The first track point is the first video
frame, so the two stay in step when replayed together. Running it again for a known drive gives the
same result. Only the needed parts of the dataset's 9 GB archives are downloaded.
"""

import argparse
import hashlib
import io
import json
import math
import re
import struct
import sys
import tomllib
import urllib.request
import zipfile
from datetime import UTC, datetime, timedelta, timezone
from http.client import HTTPResponse
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

ARCHIVE = (
    "https://huggingface.co/datasets/commaai/comma2k19/resolve/"
    "4bff77c7254c654c28d4c2726186b4e825adccee/raw_data/{chunk}.zip"
)
DATA = Path(__file__).resolve().parent.parent / "data"
MANIFEST = DATA / "drives.toml"
HEADER = """\
# Recorded drives. Choose one with the `drive` setting. Written by scripts/add_drive.py.
#
# Derived from comma2k19, Copyright (c) 2018 comma.ai, MIT License. Each video is one compressed
# file inside a large archive: `offset` and `size` say which bytes to download.
"""

GEOID_SEPARATION_M = -32.5  # Approximate, around San Francisco. GPX altitude is above sea level.
PACIFIC = timezone(timedelta(hours=-7))
FPS = 20
EVERY_NTH_FRAME = 4  # 5 points per second
MIN_SPEED_MPS = 8.0  # Below this, the direction of travel is too noisy to compare the camera with.


class RemoteFile(io.RawIOBase):
    """A file on a web server, of which only the parts that are read get downloaded."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._position = 0
        with self._request(0, 0) as response:
            self._size = int(response.headers["Content-Range"].split("/")[1])

    def _request(self, first: int, last: int) -> HTTPResponse:
        headers = {"Range": f"bytes={first}-{last}"}
        request = urllib.request.Request(self._url, headers=headers)
        response: HTTPResponse = urllib.request.urlopen(request, timeout=60)
        return response

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = base + offset
        return self._position

    def readinto(self, buffer: bytearray | memoryview) -> int:
        count = min(len(buffer), self._size - self._position)
        if count <= 0:
            return 0
        with self._request(self._position, self._position + count - 1) as response:
            content = response.read()
        buffer[: len(content)] = content
        self._position += len(content)
        return len(content)


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert earth-centred coordinates to WGS84 latitude, longitude and ellipsoid height."""
    a, f = 6_378_137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    p = math.hypot(x, y)
    lat, height = math.atan2(z, p * (1 - e2)), 0.0
    for _ in range(6):  # Converges to well under a millimetre.
        n = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        height = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - e2 * n / (n + height)))
    return math.degrees(lat), math.degrees(math.atan2(y, x)), height


def camera_angles(orientations: Floats, velocities: Floats) -> tuple[float, float]:
    """Return the camera's yaw and pitch, in degrees, relative to the direction of travel.

    Yaw is positive to the right, and pitch is positive below the horizon.
    """
    w, x, y, z = orientations.T  # Quaternions from camera axes (forward, right, down) to ECEF.
    to_ecef = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    forward, right, down = np.einsum("jin,nj->in", to_ecef, velocities)
    moving = np.linalg.norm(velocities, axis=1) > MIN_SPEED_MPS
    if moving.sum() < 5 * FPS:
        raise ValueError("the car hardly moves, so the camera angles cannot be worked out")
    yaw = -np.degrees(np.median(np.arctan2(right[moving], forward[moving])))
    pitch = -np.degrees(np.median(np.arctan2(down[moving], forward[moving])))
    return round(float(yaw), 1), round(float(pitch), 1)


def start_time(segment: str) -> datetime:
    """Work out roughly when a segment was recorded, from the local time in its name."""
    match = re.search(r"\|(\d{4}-\d\d-\d\d--\d\d-\d\d-\d\d)/(\d+)$", segment)
    if match is None:
        raise ValueError(f"not a segment: {segment!r}")
    route = datetime.strptime(match[1], "%Y-%m-%d--%H-%M-%S").replace(tzinfo=PACIFIC)
    return (route + timedelta(minutes=int(match[2]))).astimezone(UTC)


def to_gpx(title: str, positions: Floats, times: Floats, start: datetime) -> str:
    frames = [*range(0, len(times) - 1, EVERY_NTH_FRAME), len(times) - 1]
    points = []
    for frame in frames:
        lat, lon, height = ecef_to_geodetic(*(float(v) for v in positions[frame]))
        when = start + timedelta(seconds=float(times[frame] - times[0]))
        points.append(
            f'      <trkpt lat="{lat:.7f}" lon="{lon:.7f}">'
            f"<ele>{height - GEOID_SEPARATION_M:.2f}</ele>"
            f"<time>{when.replace(tzinfo=None).isoformat(timespec='milliseconds')}Z</time></trkpt>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="cot-bridge" xmlns="http://www.topografix.com/GPX/1/1">\n'
        "  <metadata>\n"
        f"    <name>{title}</name>\n"
        "    <desc>Real drive, recorded together with the sample video. Derived from comma2k19, "
        "Copyright (c) 2018 comma.ai, MIT License. The date is approximate.</desc>\n"
        '    <link href="https://github.com/commaai/comma2k19"/>\n'
        "  </metadata>\n"
        "  <trk>\n    <trkseg>\n" + "\n".join(points) + "\n    </trkseg>\n  </trk>\n</gpx>\n"
    )


def add(name: str, segment: str, description: str) -> None:
    start = start_time(segment)
    url = ARCHIVE.format(chunk=segment.split("/")[0])
    remote = io.BufferedReader(RemoteFile(url), 1 << 20)
    with zipfile.ZipFile(remote) as archive:

        def pose(kind: str) -> Floats:
            content = archive.read(f"{segment}/global_pose/frame_{kind}")
            array: Floats = np.load(io.BytesIO(content), allow_pickle=False)
            if not np.isfinite(array).all():
                raise ValueError(f"the recording has gaps in its {kind}")
            return array

        positions, times = pose("positions"), pose("times")
        if np.abs(np.diff(times) - 1 / FPS).max() > 0.5 / FPS:
            raise ValueError("the recording has missing video frames")
        yaw, pitch = camera_angles(pose("orientations"), pose("velocities"))

        video = archive.getinfo(f"{segment}/video.hevc")
        if video.compress_type != zipfile.ZIP_DEFLATED:
            raise ValueError("the video is not stored as expected")
        # The content follows a local header, whose last two fields give the length of the rest.
        remote.seek(video.header_offset)
        name_length, extra_length = struct.unpack("<HH", remote.read(30)[26:])
        offset = video.header_offset + 30 + name_length + extra_length
        sha256 = hashlib.sha256(archive.read(video)).hexdigest()

    (DATA / f"{name}.gpx").write_text(to_gpx(description, positions, times, start))
    drives = tomllib.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    drives[name] = {
        "description": description,
        "segment": segment,
        "camera_yaw_deg": yaw,
        "camera_pitch_deg": pitch,
        "video_fps": FPS,
        "video": {"url": url, "offset": offset, "size": video.compress_size, "sha256": sha256},
    }
    MANIFEST.write_text(HEADER + "".join(_to_toml(key, drives[key]) for key in drives))
    print(f"{name}: yaw {yaw}, pitch {pitch}, video {video.file_size / 1e6:.1f} MB")


def _to_toml(name: str, drive: dict[str, Any]) -> str:
    lines = [f"\n[{name}]"]
    lines += [f"{k} = {json.dumps(v)}" for k, v in drive.items() if k != "video"]
    lines += [f"video.{k} = {json.dumps(v)}" for k, v in drive["video"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Add a drive from the comma2k19 dataset")
    parser.add_argument("name", help="lower case letters, digits and underscores")
    parser.add_argument(
        "segment", help='such as "Chunk_1/b0c9d2329ad1606b|2018-08-02--08-34-47/40"'
    )
    parser.add_argument("description")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", args.name):
        parser.error("name may only contain lower case letters, digits and underscores")
    if re.search(r"[<>&]", args.description):
        parser.error("description may not contain <, > or &")
    try:
        add(args.name, args.segment.strip("/"), args.description)
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"cannot add {args.name}: {error}")


if __name__ == "__main__":
    main()
