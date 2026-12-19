"""Create data/sf_drive.gpx from the pose data recorded with the sample video.

Only needed to reproduce the committed file. The first track point is the first video frame, so
the two stay in step when replayed together.
"""

import hashlib
import io
import math
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SEGMENT = (
    "https://raw.githubusercontent.com/commaai/comma2k19/"
    "4c7f1a6e1957745beadc1def0e7225f559b09a2a/Example_1/"
    "b0c9d2329ad1606b%7C2018-08-02--08-34-47/40/global_pose/"
)
POSITIONS_SHA256 = "85864c9632030f5b6f0a6a8a78f2c9079e7555725d38a28ae029ed5dd4fc9057"
TIMES_SHA256 = "2bec8428f9302b30a7edef3b86de0bc797c77e6964f404b3d982af1ce4dfcb5d"
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "sf_drive.gpx"

GEOID_SEPARATION_M = -32.5  # Approximate, for San Francisco. GPX altitude is above sea level.
EVERY_NTH_FRAME = 4  # 20 fps video, so 5 points per second
# The recording's route name gives the date and local time. Only time differences matter here.
START = datetime(2018, 8, 2, 16, 14, 47, tzinfo=UTC)


def load(name: str, sha256: str) -> NDArray[np.float64]:
    with urllib.request.urlopen(SEGMENT + name, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"{name}: checksum mismatch")
    array: NDArray[np.float64] = np.load(io.BytesIO(content), allow_pickle=False)
    return array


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


def main() -> None:
    positions = load("frame_positions", POSITIONS_SHA256)
    times = load("frame_times", TIMES_SHA256)
    frames = [*range(0, len(times) - 1, EVERY_NTH_FRAME), len(times) - 1]
    points = []
    for frame in frames:
        lat, lon, height = ecef_to_geodetic(*(float(v) for v in positions[frame]))
        when = START + timedelta(seconds=float(times[frame] - times[0]))
        points.append(
            f'      <trkpt lat="{lat:.7f}" lon="{lon:.7f}">'
            f"<ele>{height - GEOID_SEPARATION_M:.2f}</ele>"
            f"<time>{when.replace(tzinfo=None).isoformat(timespec='milliseconds')}Z</time></trkpt>"
        )
    OUTPUT.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="cot-bridge" xmlns="http://www.topografix.com/GPX/1/1">\n'
        "  <metadata>\n"
        "    <name>San Francisco drive</name>\n"
        "    <desc>Real drive, recorded together with the sample video. Derived from comma2k19, "
        "Copyright (c) 2018 comma.ai, MIT License. The date is approximate.</desc>\n"
        '    <link href="https://github.com/commaai/comma2k19"/>\n'
        "  </metadata>\n"
        "  <trk>\n    <trkseg>\n" + "\n".join(points) + "\n    </trkseg>\n  </trk>\n</gpx>\n"
    )
    print(f"{OUTPUT.name}: {len(points)} points")


if __name__ == "__main__":
    main()
