"""Wires the stages together and runs them."""

import asyncio
import logging
import signal
from typing import TYPE_CHECKING

from cotbridge.config import Config
from cotbridge.drives import DriveSwitch
from cotbridge.inputs.gps_sim import Route, replay
from cotbridge.inputs.nmea import FixAssembler, NmeaError
from cotbridge.metrics import Metrics
from cotbridge.normalizer import track_from_fix
from cotbridge.position import OwnPosition
from cotbridge.transport import Publisher, UdpSender
from cotbridge.web.feed import Feed, VideoFeed
from cotbridge.web.server import WebServer, create_app

if TYPE_CHECKING:
    from cotbridge.detection_runner import DetectionRunner

log = logging.getLogger(__name__)

_MAX_EXTRAPOLATION_S = 2.0  # Covers one missed fix at the slowest GPS rate, 1 Hz.


async def run(config: Config) -> None:
    """Run the bridge until cancelled."""
    route = Route.from_gpx(config.gps.gpx_path)
    preview = VideoFeed() if config.detection.enabled and config.web.video else None
    runner = _open_detection(config, preview)
    metrics = Metrics(has_detector=runner is not None)
    switch = DriveSwitch(config.gps.gpx_path, needs_video=config.detection.enabled)
    feed = Feed()
    transport = config.transport
    with await UdpSender.open(
        transport.host,
        transport.effective_port,
        ttl=transport.ttl,
        interface=str(transport.interface),
    ) as sender:
        publisher = Publisher(
            sender,
            metrics=metrics,
            listener=feed,
            self_rate_hz=config.bridge.max_rate_hz,
            detection_rate_hz=config.detection.max_rate_hz,
            self_stale_seconds=config.bridge.stale_seconds,
            detection_stale_seconds=config.detection.stale_seconds,
            delete_repeats=config.detection.delete_repeats,
        )
        web = None
        if config.web.enabled:
            # GPS counts as lost at the same moment for /healthz and for the heartbeat.
            app = create_app(
                feed,
                metrics,
                gps_timeout=config.bridge.heartbeat_seconds,
                video=preview,
                drives=switch,
            )
            web = WebServer(app, config.web.host, config.web.port)
            # 0.0.0.0 means every interface. It is not an address that a browser can open.
            host = "127.0.0.1" if config.web.host == "0.0.0.0" else config.web.host
            log.info("map available", extra={"url": f"http://{host}:{web.port}/"})
        log.info(
            "sending CoT",
            extra={
                "host": transport.host,
                "port": transport.effective_port,
                "gps_rate_hz": config.gps.rate_hz,
            },
        )
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(
                    _play_drives(config, route, runner, switch, preview, publisher, metrics)
                )
                tasks.create_task(publisher.heartbeat(config.bridge.heartbeat_seconds))
                tasks.create_task(publisher.repeat_deletes())
                if web is not None:
                    tasks.create_task(web.serve())
        finally:
            publisher.flush_deletes()
            stats = metrics.snapshot()
            log.info("stopped", extra={key: stats[key] for key in ("sent", "dropped")})


async def run_until_signalled(config: Config) -> None:
    """Run the bridge, shutting down cleanly on SIGINT or SIGTERM (``docker stop``)."""
    task = asyncio.create_task(run(config))
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, task.cancel)
    try:
        await task
    except asyncio.CancelledError:
        log.info("shut down by signal")


def _open_detection(config: Config, preview: VideoFeed | None) -> "DetectionRunner | None":
    if not config.detection.enabled:
        return None
    from cotbridge.detection_runner import DetectionRunner  # Heavy, so only loaded when needed.

    return DetectionRunner(config, preview)


async def _play_drives(
    config: Config,
    route: Route,
    runner: "DetectionRunner | None",
    switch: DriveSwitch,
    preview: VideoFeed | None,
    publisher: Publisher,
    metrics: Metrics,
) -> None:
    """Play the configured drive, then whichever one is chosen next. Runs until cancelled."""
    while True:
        async with asyncio.TaskGroup() as tasks:
            playing = tasks.create_task(_play(config, route, runner, publisher, metrics))
            while True:
                name = await switch.next()
                # The old drive keeps playing while the new one is opened.
                try:
                    config = config.with_drive(name)
                    route = Route.from_gpx(config.gps.gpx_path)
                    runner = await asyncio.to_thread(_open_detection, config, preview)
                    break
                except (OSError, ValueError) as error:
                    log.warning("cannot play drive", extra={"drive": name, "error": str(error)})
            playing.cancel()  # This also deletes its markers.
        switch.current = name
        log.info("playing drive", extra={"drive": name})


async def _play(
    config: Config,
    route: Route,
    runner: "DetectionRunner | None",
    publisher: Publisher,
    metrics: Metrics,
) -> None:
    own = OwnPosition(max_age=_MAX_EXTRAPOLATION_S)
    # GPS and video replay from the same instant, so that they match.
    start = asyncio.get_running_loop().time()
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(_gps_stage(config, route, start, publisher, metrics, own))
        if runner is not None:
            tasks.create_task(
                runner.run(config, publisher, own, metrics, start=start, period=route.duration)
            )


async def _gps_stage(
    config: Config,
    route: Route,
    start: float,
    publisher: Publisher,
    metrics: Metrics,
    own: OwnPosition,
) -> None:
    assembler = FixAssembler()
    sentences = replay(
        route,
        start=start,
        rate_hz=config.gps.rate_hz,
        geoid_separation=config.gps.geoid_separation_m,
    )
    async for sentence in sentences:
        try:
            fix = assembler.feed(sentence)
        except NmeaError as error:
            metrics.nmea_errors.inc()
            log.warning("ignoring bad NMEA", extra={"error": str(error)})
            continue
        if fix is not None:
            metrics.fix_received()
            track = track_from_fix(fix, uid=config.bridge.uid, callsign=config.bridge.callsign)
            own.update(track)
            publisher.publish_self(track)
