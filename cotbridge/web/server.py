"""HTTP server: ``/`` (the page), its WebSocket feeds, ``/healthz`` and ``/metrics``."""

import asyncio
import contextlib
import json
import logging
import socket
from collections.abc import Callable, Coroutine, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST

from cotbridge.drives import DriveSwitch
from cotbridge.metrics import Metrics
from cotbridge.web.feed import Feed, Subscription, VideoFeed

log = logging.getLogger(__name__)

_STATIC = Path(__file__).parent / "static"
_STATUS_INTERVAL_S = 1.0


def create_app(
    feed: Feed,
    metrics: Metrics,
    *,
    gps_timeout: float,
    video: VideoFeed | None = None,
    drives: DriveSwitch | None = None,
) -> FastAPI:
    """Build the web app. GPS is unhealthy after ``gps_timeout`` seconds without a fix."""
    # The interactive API docs load scripts from a CDN, and there is no API to explore.
    app = FastAPI(title="cot-bridge", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

    def status() -> dict[str, Any]:
        stats = metrics.snapshot()
        age = stats["gps_fix_age_seconds"]
        return {
            "healthy": age is not None and age < gps_timeout,
            "video": video is not None,
            "drives": None if drives is None else drives.status(),
            **stats,
        }

    def choose_drive(message: str) -> None:
        """Handle ``{"drive": name}``, the only thing that the page sends."""
        try:
            name = json.loads(message)["drive"]
        except (ValueError, TypeError, KeyError, RecursionError):
            name = None
        if drives is None or not drives.choose(name):
            log.warning("refused a request from the page")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        now = status()
        body = {
            "status": "ok" if now["healthy"] else "unhealthy",
            "gps_fix_age_seconds": now["gps_fix_age_seconds"],
            "detector_fps": now["detector_fps"],
        }
        return JSONResponse(body, status_code=200 if now["healthy"] else 503)

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(metrics.render(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.websocket("/ws")
    async def tracks(websocket: WebSocket) -> None:
        if await _accept(websocket):
            with feed.subscribe() as subscription:
                await _run_until_disconnect(
                    websocket,
                    _send_changes(websocket, subscription),
                    _send_status(websocket, status),
                    on_message=choose_drive,
                )

    if video is not None:

        @app.websocket("/ws/video")
        async def frames(websocket: WebSocket) -> None:
            if await _accept(websocket):
                with video.watch() as queue:
                    await _run_until_disconnect(websocket, _send_frames(websocket, queue))

    return app


async def _accept(websocket: WebSocket) -> bool:
    """Accept a connection from our own page, and refuse any other website.

    Browsers let any website open a WebSocket to localhost. Without this check, a page in another
    tab could read live positions and video.
    """
    origin = websocket.headers.get("origin")
    if origin is not None and urlsplit(origin).netloc != websocket.headers.get("host"):
        log.warning("refused cross-origin WebSocket", extra={"origin": origin})
        await websocket.close(code=1008)
        return False
    await websocket.accept()
    return True


async def _run_until_disconnect(
    websocket: WebSocket,
    *senders: Coroutine[Any, Any, None],
    on_message: Callable[[str], None] = lambda _: None,
) -> None:
    try:
        async with asyncio.TaskGroup() as tasks:
            for sender in senders:
                tasks.create_task(sender)
            tasks.create_task(_receive(websocket, on_message))
    except* WebSocketDisconnect:
        pass


async def _send_frames(websocket: WebSocket, queue: asyncio.Queue[bytes]) -> None:
    while True:
        await websocket.send_bytes(await queue.get())


async def _send_changes(websocket: WebSocket, subscription: Subscription) -> None:
    while True:
        await websocket.send_json(await subscription.next())


async def _send_status(websocket: WebSocket, status: Callable[[], dict[str, Any]]) -> None:
    """Send the metrics panel's numbers: an object, where track changes are a list."""
    while True:
        await websocket.send_json(status())
        await asyncio.sleep(_STATUS_INTERVAL_S)


async def _receive(websocket: WebSocket, on_message: Callable[[str], None]) -> None:
    """Pass on messages. This also notices a client leaving while there is nothing to send it."""
    while True:
        on_message(await websocket.receive_text())


class WebServer:
    """Runs the web app inside the bridge's own event loop."""

    def __init__(self, app: FastAPI, host: str, port: int) -> None:
        # Binding here makes "port in use" an ordinary OSError. uvicorn would exit the process.
        self._socket = socket.create_server((host, port))
        self.port: int = self._socket.getsockname()[1]
        self._server = _Server(
            uvicorn.Config(
                app,
                log_config=None,  # Keep our JSON logging.
                access_log=False,
                ws="websockets-sansio",
                timeout_graceful_shutdown=2,
            )
        )

    async def serve(self) -> None:
        """Serve until cancelled, then close client connections before returning."""
        task = asyncio.create_task(self._server.serve(sockets=[self._socket]))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            self._server.should_exit = True
            await task
            raise
        finally:
            self._socket.close()
        raise RuntimeError("web server stopped unexpectedly")


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        """Leave SIGINT and SIGTERM to the bridge, which stops every stage."""
        yield
