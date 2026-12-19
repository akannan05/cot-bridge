"""Wires the stages together and runs them."""

import asyncio
import logging
import signal

from cotbridge.config import Config
from cotbridge.inputs.gps_sim import Route, replay
from cotbridge.inputs.nmea import FixAssembler, NmeaError
from cotbridge.metrics import Metrics
from cotbridge.normalizer import track_from_fix
from cotbridge.transport import Publisher, UdpSender
from cotbridge.web.feed import Feed
from cotbridge.web.server import WebServer, create_app

log = logging.getLogger(__name__)


async def run(config: Config) -> None:
    """Run the bridge until cancelled."""
    route = Route.from_gpx(config.gps.gpx_path)
    metrics = Metrics()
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
            max_rate_hz=transport.max_rate_hz,
            self_stale_seconds=config.bridge.stale_seconds,
            detection_stale_seconds=config.detection.stale_seconds,
        )
        web = None
        if config.web.enabled:
            # GPS counts as lost at the same moment for /healthz and for the heartbeat.
            app = create_app(feed, metrics, gps_timeout=config.bridge.heartbeat_seconds)
            web = WebServer(app, config.web.host, config.web.port)
            log.info("map available", extra={"url": f"http://{config.web.host}:{web.port}/"})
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
                tasks.create_task(_gps_stage(config, route, publisher, metrics))
                tasks.create_task(publisher.heartbeat(config.bridge.heartbeat_seconds))
                if web is not None:
                    tasks.create_task(web.serve())
        finally:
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


async def _gps_stage(config: Config, route: Route, publisher: Publisher, metrics: Metrics) -> None:
    assembler = FixAssembler()
    sentences = replay(
        route, rate_hz=config.gps.rate_hz, geoid_separation=config.gps.geoid_separation_m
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
            publisher.publish_self(
                track_from_fix(fix, uid=config.bridge.uid, callsign=config.bridge.callsign)
            )
