import pytest

from cotbridge.geo import distance_and_bearing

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
