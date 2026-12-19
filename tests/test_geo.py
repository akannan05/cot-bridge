from dataclasses import replace

import pytest

from cotbridge.geo import Camera, destination_point, distance_and_bearing

ONE_DEGREE_M = 111_195.08  # 2 * pi * 6371008.8 / 360


@pytest.mark.parametrize(
    ("to", "distance", "bearing"),
    [
        ((1.0, 0.0), ONE_DEGREE_M, 0.0),
        ((0.0, 1.0), ONE_DEGREE_M, 90.0),
        ((-1.0, 0.0), ONE_DEGREE_M, 180.0),
        ((0.0, -1.0), ONE_DEGREE_M, 270.0),
        ((0.0, 0.0), 0.0, 0.0),
    ],
    ids=["north", "east", "south", "west", "same"],
)
def test_cardinal_directions(to: tuple[float, float], distance: float, bearing: float) -> None:
    assert distance_and_bearing(0.0, 0.0, *to) == (
        pytest.approx(distance, abs=0.01),
        pytest.approx(bearing),
    )


def test_a_degree_of_longitude_halves_at_60_north() -> None:
    distance, _ = distance_and_bearing(60.0, 0.0, 60.0, 1.0)
    assert distance == pytest.approx(ONE_DEGREE_M / 2, rel=1e-4)


def test_bearing_is_never_360() -> None:
    _, bearing = distance_and_bearing(0.0, 0.0, 1.0, -1e-17)
    assert bearing == 0.0


@pytest.mark.parametrize(
    ("bearing", "expected"),
    [(0, (1, 0)), (90, (0, 1)), (180, (-1, 0)), (270, (0, -1))],
    ids=["north", "east", "south", "west"],
)
def test_destination_one_degree_away(bearing: float, expected: tuple[float, float]) -> None:
    assert destination_point(0, 0, bearing, ONE_DEGREE_M) == pytest.approx(expected, abs=1e-6)


def test_destination_crosses_the_antimeridian() -> None:
    assert destination_point(0, 179.5, 90, ONE_DEGREE_M)[1] == pytest.approx(-179.5, abs=1e-6)


@pytest.mark.parametrize("bearing", [1.0, 33.0, 181.0, 359.0])
def test_destination_inverts_distance_and_bearing(bearing: float) -> None:
    there = destination_point(34.0723, -118.4422, bearing, 25.0)
    assert distance_and_bearing(34.0723, -118.4422, *there) == (
        pytest.approx(25.0, abs=1e-6),
        pytest.approx(bearing, abs=1e-4),
    )


# 10 m up, tilted 45 degrees, 90 degree field of view. In a 200 px wide image the focal length is
# 100 px, so being 100 px off centre means a ray 45 degrees off axis.
CAMERA = Camera(heading_deg=0, pitch_deg=45, height_m=10, hfov_deg=90, max_range_m=1000)


@pytest.mark.parametrize(
    ("u", "v", "distance", "bearing"),
    [
        # Centre: the ray drops 45 degrees, so it lands as far out as the camera is high.
        (100, 100, 10.0, 0.0),
        # 45 degrees to the side: 10 m forward and 10 * sqrt(2) m sideways (the slant range).
        (200, 100, 17.3205, 54.7356),
        (0, 100, 17.3205, 305.2644),
        # 100 px lower: tilt 45 + 45 = 90 degrees, straight down.
        (100, 200, 0.0, None),
        # 50 px lower: tilt 45 + atan(0.5) = 71.565 degrees, and 10 / tan(71.565) = 3.3333.
        (100, 150, 3.3333, 0.0),
    ],
    ids=["centre", "right", "left", "straight-down", "below-centre"],
)
def test_pixel_to_ground_by_hand(
    u: float, v: float, distance: float, bearing: float | None
) -> None:
    ground = CAMERA.locate(u, v, 200, 200)
    assert ground is not None
    assert ground.distance == pytest.approx(distance, abs=1e-3)
    if bearing is not None:
        assert ground.bearing == pytest.approx(bearing, abs=1e-3)


def test_heading_rotates_the_bearing() -> None:
    ground = replace(CAMERA, heading_deg=350).locate(200, 100, 200, 200)
    assert ground is not None
    assert ground.bearing == pytest.approx(350 + 54.7356 - 360, abs=1e-3)


@pytest.mark.parametrize("v", [0, -50], ids=["horizon", "sky"])
def test_pixels_that_never_meet_the_ground(v: float) -> None:
    assert CAMERA.locate(100, v, 200, 200) is None


def test_points_beyond_the_maximum_range_are_ignored() -> None:
    assert replace(CAMERA, max_range_m=9.9).locate(100, 100, 200, 200) is None


def test_error_matches_a_camera_that_is_one_degree_off() -> None:
    expected = CAMERA.locate(100, 60, 200, 200)
    tilted = replace(CAMERA, pitch_deg=44).locate(100, 60, 200, 200)
    assert expected is not None
    assert tilted is not None
    assert expected.error == pytest.approx(tilted.distance - expected.distance, rel=0.1)
