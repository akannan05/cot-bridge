import math
import random
from datetime import UTC, datetime, time

import pytest

from cotbridge.inputs.nmea import (
    FixAssembler,
    Gga,
    NmeaError,
    Rmc,
    build_sentence,
    checksum,
    parse,
)

# Widely published reference sentences, with checksums we did not compute ourselves.
GGA = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47"
RMC = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A"


def test_parses_reference_gga() -> None:
    gga = parse(GGA + "\r\n")
    assert isinstance(gga, Gga)
    assert gga.time == time(12, 35, 19)
    assert gga.lat == pytest.approx(48 + 7.038 / 60)
    assert gga.lon == pytest.approx(11 + 31 / 60)
    assert (gga.hdop, gga.altitude_msl, gga.geoid_separation) == (0.9, 545.4, 46.9)


def test_parses_reference_rmc() -> None:
    rmc = parse(RMC)
    assert isinstance(rmc, Rmc)
    assert rmc.timestamp == datetime(2094, 3, 23, 12, 35, 19, tzinfo=UTC)
    assert rmc.speed_mps == pytest.approx(11.5236, abs=1e-3)
    assert rmc.course == 84.4


def test_southern_and_western_hemispheres_are_negative() -> None:
    gga = parse(build_sentence("GNGGA,000000.25,3351.000,S,15112.000,W,1,08,1.0,5,M,20,M,,"))
    assert isinstance(gga, Gga)
    assert (gga.lat, gga.lon) == (pytest.approx(-33.85), pytest.approx(-151.2))
    assert gga.time == time(0, 0, 0, 250_000)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "garbage",
        "$",
        "$*00",
        GGA[:-3],  # no checksum
        GGA[:-2] + "48",  # wrong checksum
        GGA.replace("545.4", "945.4"),  # corrupted payload
        GGA[:30],  # truncated
        GGA + GGA,  # lost line ending
        "\x00\xff" + GGA,
        build_sentence("GPGGA"),
        build_sentence("GPGGA,1,2,3"),
        build_sentence("GPRMC,123519,A"),
        build_sentence("GPGGA,123519,nan,N,01131.000,E,1,08,0.9,1,M,1,M,,"),
        build_sentence("GPGGA,123519,4807.038,X,01131.000,E,1,08,0.9,1,M,1,M,,"),
        build_sentence("GPGGA,123519,4807.038,,01131.000,E,1,08,0.9,1,M,1,M,,"),
        build_sentence("GPGGA,123519,9100.000,N,01131.000,E,1,08,0.9,1,M,1,M,,"),
        build_sentence("GPGGA,123519,4860.000,N,01131.000,E,1,08,0.9,1,M,1,M,,"),
        build_sentence("GPGGA,123519,4807.038,N,01131.000,E,,08,0.9,1,M,1,M,,"),
        build_sentence("GPGGA,123519,4807.038,N,01131.000,E,1,08,inf,1,M,1,M,,"),
        build_sentence("GPGGA,123519,4807.038,N,01131.000,E,1,08,-1,1,M,1,M,,"),
        build_sentence("GPGGA,253519,4807.038,N,01131.000,E,1,08,0.9,1,M,1,M,,"),
        build_sentence("GPGGA,,4807.038,N,01131.000,E,1,08,0.9,1,M,1,M,,"),
        build_sentence("GPRMC,123519,X,,,,,1,1,230394,,"),
        build_sentence("GPRMC,123519,A,,,,,1,1,320194,,"),
        build_sentence("GPRMC,123519,A,,,,,1,361,230394,,"),
        build_sentence("GPRMC,123519,A,,,,,-1,1,230394,,"),
        build_sentence("GPRMC,123519,A,,,,," + "9" * 400 + ",1,230394,,"),
    ],
)
def test_malformed_sentences_are_rejected(line: str) -> None:
    with pytest.raises(NmeaError):
        parse(line)


def test_random_corruption_never_raises_anything_else() -> None:
    rng = random.Random(0)
    for _ in range(20_000):
        chars = list(rng.choice([GGA, RMC])[1:-3])
        for _ in range(rng.randint(1, 4)):
            chars[rng.randrange(len(chars))] = chr(rng.randrange(256))
        # A valid checksum over corrupt content gets past the first line of defence.
        body = "".join(chars)
        try:
            result = parse(f"${body}*{checksum(body) & 0xFF:02X}")
        except NmeaError:
            continue
        if isinstance(result, Gga):
            assert abs(result.lat) <= 90
            assert abs(result.lon) <= 180
        elif isinstance(result, Rmc):
            assert result.speed_mps is None or math.isfinite(result.speed_mps)


@pytest.mark.parametrize(
    "body",
    [
        "GPGSV,3,1,11,03,03,111,00",
        "PUBX,00",
        "GPGGA,123519,,,,,0,00,,,M,,M,,",  # no fix yet
        "GPRMC,123519,V,,,,,,,230394,,",
    ],
)
def test_sentences_without_a_position_are_ignored(body: str) -> None:
    assert parse(build_sentence(body)) is None


@pytest.mark.parametrize("pair", [(GGA, RMC), (RMC, GGA)], ids=["gga-first", "rmc-first"])
def test_assembler_merges_a_pair_into_one_fix(pair: tuple[str, str]) -> None:
    assembler = FixAssembler()
    assert assembler.feed(pair[0]) is None
    fix = assembler.feed(pair[1])
    assert fix is not None
    assert fix.hae == pytest.approx(545.4 + 46.9)  # sea level plus geoid separation
    assert fix.course == 84.4
    assert assembler.feed(pair[1]) is None  # both halves were consumed


def test_assembler_does_not_merge_different_epochs() -> None:
    assembler = FixAssembler()
    assembler.feed(GGA)
    assert assembler.feed(build_sentence("GPRMC,123520,A,,,,,1,1,230394,,")) is None


def test_assembler_recovers_after_a_bad_sentence() -> None:
    assembler = FixAssembler()
    with pytest.raises(NmeaError):
        assembler.feed(GGA[:-1] + "0")
    assembler.feed(GGA)
    assert assembler.feed(RMC) is not None
