import json
from datetime import UTC, datetime, timedelta

import pytest

from cotbridge.cot import How, encode_delete, encode_track
from cotbridge.track import Track
from netem.analysis import Message, analyse, clear_times, percentile
from netem.relay import load_profile, netem_commands

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _track(uid: str, seconds: float, cot_type: str = "a-u-G") -> Track:
    when = T0 + timedelta(seconds=seconds)
    return Track(
        uid=uid, callsign=uid, cot_type=cot_type, lat=1.0, lon=2.0, hae=0.0, timestamp=when
    )


def _message(event: bytes, at: float) -> Message:
    return Message.parse(json.dumps({"at": T0.timestamp() + at, "event": event.decode()}))


def _update(uid: str, seconds: float, at: float) -> Message:
    return _message(encode_track(_track(uid, seconds), how=How.DERIVED, stale_seconds=15), at)


def _own(seconds: float, at: float) -> Message:
    track = _track("me", seconds, "a-f-G-U-C")
    return _message(encode_track(track, how=How.GPS, stale_seconds=60), at)


def _delete(uid: str, seconds: float, at: float) -> Message:
    when = T0 + timedelta(seconds=seconds)
    return _message(encode_delete(_track(uid, 0), at=when, stale_seconds=15), at)


def test_messages_are_read_back_from_real_events() -> None:
    assert _own(1, 2).kind == "self"
    assert (_update("car", 1, 2).kind, _update("car", 1, 2).uid) == ("detection", "car")
    delete = _delete("car", 3, 4)
    assert (delete.kind, delete.uid) == ("delete", "car")
    assert (delete.time, delete.at, delete.stale) == tuple(T0.timestamp() + s for s in (3, 4, 18))


def test_a_delivered_delete_clears_the_marker_on_arrival() -> None:
    sent = [_update("car", 0, 0), _delete("car", 2, 2)]
    received = [_update("car", 0, 0.5), _delete("car", 2, 2.5)]
    assert clear_times(sent, received) == [(pytest.approx(0.5), False)]


def test_a_lost_delete_leaves_the_marker_until_it_goes_stale() -> None:
    sent = [_update("car", 0, 0), _delete("car", 2, 2)]
    assert clear_times(sent, [_update("car", 0, 0.5)]) == [(pytest.approx(13), True)]


def test_a_position_that_arrives_after_the_delete_brings_the_marker_back() -> None:
    sent = [_update("car", 0, 0), _update("car", 1, 1), _delete("car", 2, 2)]
    received = [_update("car", 0, 0.5), _delete("car", 2, 2.1), _update("car", 1, 2.2)]
    assert clear_times(sent, received) == [(pytest.approx(14), True)]


def test_a_repeated_delete_counts_from_the_first_one() -> None:
    sent = [_update("car", 0, 0), *(_delete("car", 2, at) for at in (2, 3, 4))]
    received = [_update("car", 0, 0.5), _delete("car", 2, 3.5), _delete("car", 2, 4.5)]
    assert clear_times(sent, received) == [(pytest.approx(1.5), False)]
    own = [_own(0, 0), _own(1, 1)]
    summary = analyse([*own, *sent], [_own(0, 0.1), _own(1, 1.1), *received])
    assert (summary.sent["delete"], summary.delivered["delete"]) == (3, 2)


def test_each_appearance_of_a_marker_is_judged_separately() -> None:
    sent = [_update("car", 0, 0), _delete("car", 2, 2), _update("car", 8, 8), _delete("car", 9, 9)]
    received = [
        _update("car", 0, 0.5),
        _delete("car", 2, 2.5),
        _update("car", 8, 8.5),
        _delete("car", 9, 9.25),
    ]
    assert clear_times(sent, received) == [
        (pytest.approx(0.5), False),
        (pytest.approx(0.25), False),
    ]


def test_a_marker_whose_object_came_back_did_not_linger() -> None:
    sent = [_update("car", 0, 0), _delete("car", 2, 2), _update("car", 2.5, 2.5)]
    assert clear_times(sent, [_update("car", 0, 0.5), _update("car", 2.5, 3)]) == []


def test_an_object_can_come_back_in_the_same_millisecond() -> None:
    sent = [_update("car", 0, 0), _delete("car", 2, 2), _update("car", 2, 2.03)]
    received = [_update("car", 0, 0.1), _delete("car", 2, 2.1), _update("car", 2, 2.13)]
    assert clear_times(sent, received) == [(pytest.approx(0.1), False)]


def test_markers_that_were_never_shown_are_left_out() -> None:
    sent = [_update("car", 0, 0), _delete("car", 2, 2)]
    assert clear_times(sent, [_delete("car", 2, 2.5)]) == []


def test_summary() -> None:
    sent = [_own(0, 0), _own(1, 1), _own(2, 2), _update("car", 2, 2), _delete("car", 4, 4)]
    received = [_own(0, 0.1), _own(2, 2.1), _update("car", 2, 2.3), _delete("car", 4, 4.1)]
    summary = analyse(sent, received)
    assert summary.sent == {"self": 3, "detection": 1, "delete": 1}
    assert summary.delivered == {"self": 2, "detection": 1, "delete": 1}
    assert summary.lag_ms == (pytest.approx(100), pytest.approx(300))
    # The position from 0 s is all that the viewer has until 2.1 s.
    assert summary.age_ms[1] == pytest.approx(2000, abs=110)
    assert (summary.cleared, summary.expired) == (1, 0)


@pytest.mark.parametrize(("percent", "expected"), [(50, 5), (95, 10), (100, 10), (1, 1)])
def test_percentile(percent: float, expected: float) -> None:
    assert percentile([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], percent) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("good", "netem delay 20ms"),
        ("degraded", "netem delay 150ms 50ms loss 5%"),
        ("bad", "netem delay 500ms 150ms loss 20%"),
    ],
)
def test_profiles_become_tc_commands(name: str, expected: str) -> None:
    _, netem, only_cot = netem_commands(load_profile(name), "eth0")
    assert netem.endswith(expected)
    assert "dport 4242" in only_cot


def test_unknown_profile() -> None:
    with pytest.raises(ValueError, match="unknown profile"):
        load_profile("perfect")
