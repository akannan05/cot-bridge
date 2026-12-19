import asyncio
import json
import socket
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest
import websockets
from fastapi.testclient import TestClient

from cotbridge.app import run
from cotbridge.config import Config
from cotbridge.metrics import Metrics
from cotbridge.track import TYPE_DETECTION, Track
from cotbridge.web.feed import Feed, Subscription, VideoFeed
from cotbridge.web.server import WebServer, create_app

GPX = Path(__file__).parent.parent / "data" / "sf_drive.gpx"
TRACK = Track(
    uid="det-1",
    callsign="person-1",
    cot_type=TYPE_DETECTION,
    lat=34.0,
    lon=-118.0,
    timestamp=datetime(2026, 12, 19, tzinfo=UTC),
)


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


def drain(subscription: Subscription) -> list[dict[str, Any]]:
    async def wait() -> list[dict[str, Any]]:
        return await asyncio.wait_for(subscription.next(), 0.01)

    try:
        return asyncio.run(wait())
    except TimeoutError:
        return []


def test_new_client_gets_a_snapshot_of_live_tracks_only() -> None:
    clock = Clock()
    feed = Feed(clock)
    feed.on_track(TRACK, 5)
    feed.on_track(replace(TRACK, uid="det-2"), 60)
    clock.now += 10
    with feed.subscribe() as subscription:
        (message,) = drain(subscription)
    assert (message["uid"], message["stale_in"]) == ("det-2", 50)
    assert (message["hae"], message["ce"]) == (None, None)  # not the 9999999 sentinel


def test_slow_client_gets_only_the_latest_state() -> None:
    feed = Feed(Clock())
    with feed.subscribe() as subscription:
        for step in range(1000):
            feed.on_track(replace(TRACK, lat=step / 100), 60)
        feed.on_track(replace(TRACK, uid="det-2"), 60)
        feed.on_delete("det-2")
        messages = drain(subscription)
    assert [m["uid"] for m in messages] == ["det-1", "det-2"]
    assert messages[0]["lat"] == 9.99
    assert messages[1] == {"kind": "delete", "uid": "det-2"}


def test_slow_video_viewer_gets_only_the_newest_frame() -> None:
    video = VideoFeed()
    assert not video.has_viewers
    with video.watch() as queue:
        for number in range(10):
            video.publish(bytes([number]))
        assert queue.qsize() == 1
        assert queue.get_nowait() == b"\x09"


def make_client(feed: Feed, metrics: Metrics) -> TestClient:
    return TestClient(create_app(feed, metrics, gps_timeout=10))


def test_healthz_follows_the_gps_fix() -> None:
    clock = Clock()
    metrics = Metrics(clock)
    client = make_client(Feed(), metrics)
    assert client.get("/healthz").status_code == 503
    metrics.fix_received()
    clock.now += 2
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "gps_fix_age_seconds": 2, "detector_fps": None}
    clock.now += 10
    assert client.get("/healthz").status_code == 503


def test_pages_are_served() -> None:
    client = make_client(Feed(), Metrics())
    assert "/static/vendor/leaflet/leaflet.js" in client.get("/").text
    assert client.get("/static/vendor/leaflet/leaflet.js").status_code == 200
    metrics = client.get("/metrics")
    assert metrics.headers["content-type"].startswith("text/plain; version=")
    assert "cotbridge_messages_sent_total" in metrics.text


def test_websocket_checks_origin_and_releases_clients() -> None:
    # Uses the real server: Starlette's test client cancels handlers instead of letting them end.
    feed = Feed()
    feed.on_track(TRACK, 60)
    video = VideoFeed()
    server = WebServer(create_app(feed, Metrics(), gps_timeout=10, video=video), "127.0.0.1", 0)
    address = f"127.0.0.1:{server.port}"

    async def main() -> None:
        task = asyncio.create_task(server.serve())
        async with websockets.connect(f"ws://{address}/ws", origin=f"http://{address}") as client:
            first, second = [json.loads(await client.recv()) for _ in range(2)]
            assert first[0]["uid"] == "det-1"
            assert second["healthy"] is False  # no GPS fix yet
            assert second["sent"] == {"self": 0, "detection": 0, "delete": 0}
            assert feed.client_count == 1
        async with websockets.connect(f"ws://{address}/ws/video") as client:
            await asyncio.sleep(0.05)
            assert video.has_viewers
            video.publish(b"frame")
            assert await client.recv() == b"frame"
        for path in ("/ws", "/ws/video"):
            with pytest.raises(websockets.InvalidStatus):
                await websockets.connect(f"ws://{address}{path}", origin="http://evil.example")
        await asyncio.sleep(0.1)
        assert feed.client_count == 0
        assert not video.has_viewers
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())


@pytest.mark.realtime
def test_whole_bridge_serves_the_map_and_stops_with_a_client_connected() -> None:
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    config = Config.model_validate(
        {
            "gps": {"gpx_path": GPX, "rate_hz": 10},
            "transport": {"host": "127.0.0.1", "port": 9},
            "web": {"port": port},
            "detection": {"enabled": False},
        }
    )

    async def main() -> None:
        bridge = asyncio.create_task(run(config))
        await asyncio.sleep(0.5)
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as client:
            positions: list[dict[str, Any]] = []
            while len(positions) < 5:
                message = json.loads(await client.recv())
                if isinstance(message, list):  # bridge status is an object
                    positions += message
            async with httpx2.AsyncClient(base_url=f"http://127.0.0.1:{port}") as http:
                assert (await http.get("/healthz")).status_code == 200

            bridge.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(bridge, 1.5)  # under the 2 s forced-close timeout
            with pytest.raises(websockets.ConnectionClosed):
                while True:
                    await client.recv()

        assert {p["uid"] for p in positions} == {"cotbridge-01"}
        assert len({p["lat"] for p in positions}) == 5

    asyncio.run(main())
