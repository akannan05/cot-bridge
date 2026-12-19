"""Measure how fast the bridge is on this machine. Prints JSON.

Run it inside the Docker image with `make benchmark`.

- detector: decoding and detection without waiting for the next frame to be due, so the most frames
  per second that this machine could handle
- messages: encoding positions and sending them over UDP on loopback, as fast as possible
- demo: the whole bridge as `docker compose up` runs it, with nobody watching the page
"""

import argparse
import asyncio
import itertools
import json
import os
import platform
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import websockets

from cotbridge.config import Config
from cotbridge.cot import How, encode_track
from cotbridge.inputs.detector import Detector, Video
from cotbridge.track import TYPE_DETECTION, Track
from cotbridge.transport import UdpSender

_PORT = 8099
_WARM_UP_S = 15.0  # The bridge's own rates are averages over ten seconds.


def detector_fps(seconds: float) -> float:
    settings = Config.load().detection
    detector = Detector(
        settings.model_path,
        labels=settings.labels,
        confidence=settings.confidence,
        iou=settings.nms_iou,
        threads=settings.threads,
        view=(settings.view_top, settings.view_bottom),
    )
    with Video(settings.source, settings.fps) as video:
        for _ in range(5):
            detector.detect(video.read()[0])
        start = time.perf_counter()
        for frames in itertools.count(1):
            detector.detect(video.read()[0])
            elapsed = time.perf_counter() - start
            if elapsed >= seconds:
                return frames / elapsed
    raise AssertionError


async def messages_per_second(seconds: float) -> float:
    track = Track(
        uid="cotbridge-01.bench.1",
        callsign="car-1",
        cot_type=TYPE_DETECTION,
        lat=37.721,
        lon=-122.4723,
        ce=8.0,
        remarks="car 0.87",
        timestamp=datetime.now(UTC),
    )
    with await UdpSender.open("127.0.0.1", 9999, ttl=1, interface="127.0.0.1") as sender:
        start = time.perf_counter()
        for sent in itertools.count(1):
            fresh = replace(track, timestamp=datetime.now(UTC))
            sender.send(encode_track(fresh, how=How.DERIVED, stale_seconds=15))
            elapsed = time.perf_counter() - start
            if elapsed >= seconds:
                return sent / elapsed
    raise AssertionError


async def demo(seconds: float) -> dict[str, Any]:
    environment = {
        **os.environ,
        "COTBRIDGE_WEB__PORT": str(_PORT),
        "COTBRIDGE_TRANSPORT__HOST": "127.0.0.1",
    }
    bridge = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "cotbridge", env=environment, stderr=asyncio.subprocess.DEVNULL
    )
    try:
        await _status(give_up_after=120)
        await asyncio.sleep(_WARM_UP_S)
        before, cpu, start = await _status(), _cpu_seconds(bridge.pid), time.perf_counter()
        await asyncio.sleep(seconds)
        cpu, elapsed = _cpu_seconds(bridge.pid) - cpu, time.perf_counter() - start
        after = await _status()
        memory_kb = _memory_kb(bridge.pid)
    finally:
        bridge.terminate()
        await bridge.wait()
    sent = sum(after["sent"].values()) - sum(before["sent"].values())
    latency = after["latency_seconds"]["detection"] or {"p50": None, "p95": None}
    return {
        "cpu_percent_of_one_core": round(100 * cpu / elapsed, 1),
        "memory_mb": round(memory_kb / 1000),
        "messages_per_second": round(sent / elapsed, 1),
        "detector_fps": round(after["detector_fps"], 1),
        "detection_to_send_ms": {k: v and round(1000 * v, 1) for k, v in latency.items()},
    }


async def _status(give_up_after: float = 5) -> dict[str, Any]:
    async with asyncio.timeout(give_up_after):
        while True:
            try:
                async with websockets.connect(f"ws://127.0.0.1:{_PORT}/ws") as page:
                    while True:
                        message = json.loads(await page.recv())
                        if isinstance(message, dict):
                            return message
            except OSError:
                await asyncio.sleep(0.2)  # Not up yet.


def _cpu_seconds(pid: int) -> float:
    with open(f"/proc/{pid}/stat") as stat:
        fields = stat.read().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def _memory_kb(pid: int) -> int:
    with open(f"/proc/{pid}/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmRSS:"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure how fast the bridge is")
    parser.add_argument("--seconds", type=float, default=60, help="length of the demo run")
    seconds = parser.parse_args().seconds
    results = {
        "architecture": platform.machine(),
        "detector_max_fps": round(detector_fps(min(seconds, 20)), 1),
        "max_messages_per_second": round(asyncio.run(messages_per_second(min(seconds, 10)))),
        "demo": asyncio.run(demo(seconds)),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
