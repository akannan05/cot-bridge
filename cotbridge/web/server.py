"""HTTP server: ``/`` (map), ``/ws`` (track feed), ``/healthz`` and ``/metrics``."""

import asyncio
import contextlib
import logging
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST

from cotbridge.metrics import Metrics
from cotbridge.web.feed import Feed, Subscription

log = logging.getLogger(__name__)

_STATIC = Path(__file__).parent / "static"
_STATUS_INTERVAL_S = 1.0


def create_app(feed: Feed, metrics: Metrics, *, gps_timeout: float) -> FastAPI:
    """Build the web app. GPS is unhealthy after ``gps_timeout`` seconds without a fix."""
    # The interactive API docs load scripts from a CDN, and there is no API to explore.
    app = FastAPI(title="cot-bridge", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

    def status() -> dict[str, Any]:
        stats = metrics.snapshot()
        age = stats["gps_fix_age_seconds"]
        return {"healthy": age is not None and age < gps_timeout, **stats}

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
        # Browsers let any website open a WebSocket to localhost. Without this check, a page in
        # another tab could read live positions.
        origin = websocket.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != websocket.headers.get("host"):
            log.warning("refused cross-origin WebSocket", extra={"origin": origin})
            await websocket.close(code=1008)
            return
        await websocket.accept()
        with feed.subscribe() as subscription:
            try:
                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(_send_changes(websocket, subscription))
                    tasks.create_task(_send_status(websocket, status))
                    tasks.create_task(_wait_for_disconnect(websocket))
            except* WebSocketDisconnect:
                pass

    return app


async def _send_changes(websocket: WebSocket, subscription: Subscription) -> None:
    while True:
        await websocket.send_json(await subscription.next())


async def _send_status(websocket: WebSocket, status: Callable[[], dict[str, Any]]) -> None:
    """Send the metrics panel's numbers: an object, where track changes are a list."""
    while True:
        await websocket.send_json(status())
        await asyncio.sleep(_STATUS_INTERVAL_S)


async def _wait_for_disconnect(websocket: WebSocket) -> None:
    """Notice a client leaving even while there is nothing to send it."""
    while True:
        await websocket.receive_text()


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
