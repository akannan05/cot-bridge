import asyncio
import math
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cotbridge.inputs.gps_sim import Motion, Route, Waypoint, replay, to_nmea
from cotbridge.inputs.nmea import FixAssembler

GPX = Path(__file__).parent.parent / "data" / "ucla_walk.gpx"
NOW = datetime(2026, 12, 19, 20, 0, 0, 250_000, tzinfo=UTC)

# 10 s north, then 10 s standing still.
ROUTE = Route([Waypoint(0, 0, 0, 100), Waypoint(10, 0.001, 0, 110), Waypoint(20, 0.001, 0, 110)])


def test_interpolates_between_waypoints() -> None:
    motion = ROUTE.at(5)
    assert motion.lat == pytest.approx(0.0005)
    assert motion.altitude_msl == pytest.approx(105)
    assert motion.speed_mps == pytest.approx(11.12, abs=0.01)
    assert motion.course == pytest.approx(0)


def test_stationary_has_zero_speed_and_no_course() -> None:
    motion = ROUTE.at(15)
    assert (motion.speed_mps, motion.course) == (0, None)


def test_route_loops() -> None:
    assert ROUTE.at(ROUTE.duration) == ROUTE.at(0)
    assert ROUTE.at(25) == ROUTE.at(5)


@pytest.mark.parametrize(
    "waypoints",
    [
        [],
        [Waypoint(0, 0, 0, 0)],
        [Waypoint(0, 0, 0, 0), Waypoint(0, 1, 1, 0)],
        [Waypoint(0, 0, 0, 0), Waypoint(1, math.nan, 0, 0)],
        [Waypoint(0, 0, 0, 0), Waypoint(1, 91, 0, 0)],
    ],
    ids=["empty", "single", "time-not-increasing", "nan", "out-of-range"],
)
def test_unusable_routes_are_rejected(waypoints: list[Waypoint]) -> None:
    with pytest.raises(ValueError):
        Route(waypoints)


def test_bundled_route_is_a_walk_that_ends_where_it_starts() -> None:
    route = Route.from_gpx(GPX)
    first, last = route.at(0), route.at(route.duration - 0.001)
    assert (last.lat, last.lon) == (
        pytest.approx(first.lat, abs=1e-5),
        pytest.approx(first.lon, abs=1e-5),
    )
    for second in range(int(route.duration)):
        motion = route.at(second)
        assert 34.06 < motion.lat < 34.08
        assert -118.45 < motion.lon < -118.43
        assert motion.speed_mps == pytest.approx(1.4, abs=0.1)


@pytest.mark.parametrize("content", ["", "<gpx/>", "<gpx><trkpt lat='1' lon='1'/></gpx>"])
def test_bad_gpx_gives_a_clear_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.gpx"
    path.write_text(content)
    with pytest.raises(ValueError, match=r"cannot load GPX route .*bad\.gpx"):
        Route.from_gpx(path)


@pytest.mark.parametrize(
    ("lat", "lon"), [(34.0689, -118.4452), (-33.85, 151.2), (59.99999999, -0.00001), (90, 180)]
)
def test_nmea_round_trip(lat: float, lon: float) -> None:
    motion = Motion(lat=lat, lon=lon, altitude_msl=130, speed_mps=1.4, course=359.99)
    assembler = FixAssembler()
    gga, rmc = to_nmea(motion, NOW, geoid_separation=-35)
    assert len(gga) <= 80  # 82 with the line ending
    assert assembler.feed(gga) is None
    fix = assembler.feed(rmc)
    assert fix is not None
    assert fix.timestamp == NOW
    assert (fix.lat, fix.lon) == (pytest.approx(lat, abs=1e-7), pytest.approx(lon, abs=1e-7))
    assert fix.hae == pytest.approx(95)
    assert fix.speed_mps == pytest.approx(1.4, abs=0.01)


async def _collect(seconds: float, rate_hz: float) -> int:
    count = 0

    async def consume() -> None:
        nonlocal count
        async for _ in replay(ROUTE, rate_hz=rate_hz, geoid_separation=0):
            count += 1

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(consume(), seconds)
    return count


def test_replay_runs_at_the_configured_rate() -> None:
    # Epochs at 0, 0.1, ... 1.0 s, two sentences each. Allow one epoch of scheduling slack.
    assert 20 <= asyncio.run(_collect(1.05, rate_hz=10)) <= 22


def test_replay_skips_missed_epochs_instead_of_bursting() -> None:
    async def stall() -> float:
        loop = asyncio.get_running_loop()
        sentences = replay(ROUTE, rate_hz=10, geoid_separation=0)
        await anext(sentences)
        await anext(sentences)
        await asyncio.sleep(0.55)  # A slow consumer misses the epochs at 0.1 to 0.5 s.
        started = loop.time()
        for _ in range(6):
            await anext(sentences)
        return loop.time() - started

    # Three epochs on the 10 Hz grid span at least 0.2 s. A burst would take almost none.
    assert asyncio.run(stall()) > 0.19
