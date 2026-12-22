import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from cotbridge.detections import DetectionStage
from cotbridge.geo import Camera, distance_and_bearing
from cotbridge.metrics import Metrics
from cotbridge.position import Pose
from cotbridge.track import TYPE_SELF, Track
from cotbridge.tracker import IouTracker
from cotbridge.transport import Publisher
from cotbridge.vision import Box, Detection, FrameResult
from cotbridge.web.feed import Feed

START = datetime(2026, 12, 19, tzinfo=UTC)
OWN_TRACK = Track(
    uid="cotbridge-01",
    callsign="EDGE-1",
    cot_type=TYPE_SELF,
    lat=34.0723,
    lon=-118.4422,
    hae=100,
    ce=5,
    le=10,
    timestamp=START,
)
# Travelling north-east, with a camera that points 45 degrees to the right: it looks east.
OWN = Pose(OWN_TRACK, heading=45)
YAW = 45
# Bottom centre at the middle of a 200 x 200 image.
PERSON = Detection(Box(90, 60, 110, 100), "person", 0.87)


class FakeSender:
    def __init__(self) -> None:
        self.events: list[ET.Element] = []

    def send(self, datagram: bytes) -> bool:
        self.events.append(ET.fromstring(datagram))
        return True


def make_stage(sender: FakeSender) -> DetectionStage:
    return DetectionStage(
        IouTracker(min_iou=0.3, min_hits=1, lost_after=1.0),
        Camera(pitch_deg=45, height_m=10, hfov_deg=90, max_range_m=100, aim_error_deg=1),
        Publisher(
            sender,
            metrics=Metrics(),
            listener=Feed(),
            self_rate_hz=100,
            detection_rate_hz=100,
            self_stale_seconds=60,
            detection_stale_seconds=15,
            delete_repeats=0,
        ),
        yaw=YAW,
        lost_after=1.0,
        uid_prefix="cotbridge-01.ab12",
    )


def frame(seconds: float, *detections: Detection) -> FrameResult:
    return FrameResult(
        timestamp=START + timedelta(seconds=seconds),
        width=200,
        height=200,
        searched_to=190,
        detections=list(detections),
    )


def test_detection_becomes_a_marker_in_the_right_place() -> None:
    sender = FakeSender()
    make_stage(sender).process(frame(0, PERSON), OWN)
    (event,) = sender.events
    assert (event.get("type"), event.get("how")) == ("a-u-G", "m-p")
    assert event.get("uid") == "cotbridge-01.ab12.1"
    assert event.findtext("detail/remarks") == "person 0.87"
    contact, point = event.find("detail/contact"), event.find("point")
    assert contact is not None
    assert point is not None
    assert contact.get("callsign") == "person-1"
    # The camera looks east, and the centre of its view is 10 m away.
    there = float(point.attrib["lat"]), float(point.attrib["lon"])
    distance, bearing = distance_and_bearing(OWN_TRACK.lat, OWN_TRACK.lon, *there)
    assert distance == pytest.approx(10, abs=0.05)
    assert bearing == pytest.approx(90, abs=0.2)
    assert 5 < float(point.attrib["ce"]) < 6  # a little worse than the bridge's own 5 m


def test_lost_object_is_deleted_once() -> None:
    sender = FakeSender()
    stage = make_stage(sender)
    stage.process(frame(0, PERSON), OWN)
    stage.process(frame(0.5), OWN)
    stage.process(frame(2), None)  # even if the position is unknown by then
    stage.process(frame(3), OWN)
    assert [e.get("type") for e in sender.events] == ["a-u-G", "t-x-d-d"]
    link = sender.events[1].find("detail/link")
    assert link is not None
    assert link.get("uid") == sender.events[0].get("uid")


def test_nothing_is_published_without_a_position() -> None:
    sender = FakeSender()
    stage = make_stage(sender)
    stage.process(frame(0, PERSON), None)
    stage.process(frame(5), None)  # lost, but no viewer ever knew about it
    assert sender.events == []


def test_objects_above_the_horizon_are_not_published() -> None:
    sender = FakeSender()
    in_the_sky = Detection(Box(90, -20, 110, 0), "person", 0.9)
    make_stage(sender).process(frame(0, in_the_sky), OWN)
    assert sender.events == []


def test_reset_removes_all_markers() -> None:
    sender = FakeSender()
    stage = make_stage(sender)
    stage.process(frame(0, PERSON, Detection(Box(10, 60, 30, 100), "person", 0.9)), OWN)
    stage.reset()
    stage.reset()
    assert [e.get("type") for e in sender.events] == ["a-u-G"] * 2 + ["t-x-d-d"] * 2


def test_a_jump_in_the_video_starts_afresh() -> None:
    sender = FakeSender()
    stage = make_stage(sender)
    stage.process(frame(0, PERSON), OWN)
    # The same box, but in a different scene: not the same person.
    stage.process(replace(frame(0.1, PERSON), scene_changed=True), OWN)
    assert [(e.get("type"), e.get("uid")) for e in sender.events] == [
        ("a-u-G", "cotbridge-01.ab12.1"),
        ("t-x-d-d", "cotbridge-01.ab12.1.delete"),
        ("a-u-G", "cotbridge-01.ab12.2"),
    ]


@pytest.mark.parametrize(
    ("box", "label"),
    [
        (Box(0, 60, 20, 100), "car"),  # 35% of a typical car's width
        (Box(180, 60, 200, 100), "car"),
        (Box(0, 60, 200, 100), "car"),  # cut off on both sides
        (Box(0, 60, 20, 100), "bicycle"),  # no typical width to go by
        (Box(90, 160, 110, 190), "car"),  # cut off at the bottom
    ],
    ids=str,
)
def test_objects_mostly_out_of_view_are_not_placed(box: Box, label: str) -> None:
    sender = FakeSender()
    make_stage(sender).process(frame(0, Detection(box, label, 0.9)), OWN)
    assert sender.events == []


def bearing_from_camera(event: ET.Element) -> float:
    """Where the marker is, clockwise from the direction the camera faces (east)."""
    point = event.find("point")
    assert point is not None
    there = float(point.attrib["lat"]), float(point.attrib["lon"])
    return distance_and_bearing(OWN_TRACK.lat, OWN_TRACK.lon, *there)[1] - 90


def column_bearing(u: float) -> float:
    """The bearing of pixel column ``u`` on the image's middle row, as the test camera sees it."""
    ground = Camera(pitch_deg=45, height_m=10, hfov_deg=90, max_range_m=100, aim_error_deg=1)
    point = ground.locate(u, 100, 200, 200)
    assert point is not None
    return point.bearing


def test_object_cut_off_at_the_side_keeps_the_width_it_had_in_full_view() -> None:
    sender = FakeSender()
    stage = make_stage(sender)
    # Twice as wide as high. Seen before the position is known, so it is not yet on the map.
    stage.process(frame(0, Detection(Box(10, 60, 90, 100), "car", 0.9)), None)
    # It moves left, out of the picture. 50 of its 80 pixels are still in view.
    stage.process(frame(0.1, Detection(Box(0, 60, 50, 100), "car", 0.9)), OWN)
    (event,) = sender.events
    assert bearing_from_camera(event) == pytest.approx(column_bearing(10), abs=0.2)


@pytest.mark.parametrize(("left", "right", "centre"), [(0, 12, 3.6), (188, 200, 196.4)])
def test_object_cut_off_from_the_start_is_given_a_typical_width(
    left: float, right: float, centre: float
) -> None:
    sender = FakeSender()
    # A typical person is 0.42 times as wide as high: 16.8 pixels here.
    make_stage(sender).process(frame(0, Detection(Box(left, 60, right, 100), "person", 0.9)), OWN)
    (event,) = sender.events
    assert bearing_from_camera(event) == pytest.approx(column_bearing(centre), abs=0.2)


def test_marker_is_deleted_when_an_object_in_view_can_no_longer_be_placed() -> None:
    sender = FakeSender()
    stage = make_stage(sender)
    stage.process(frame(0, PERSON), OWN)
    for step in range(1, 12):  # still seen, but the position is unknown for 1.1 s
        stage.process(frame(step / 10, PERSON), None)
    assert [e.get("type") for e in sender.events] == ["a-u-G", "t-x-d-d"]
    stage.process(frame(1.2, PERSON), OWN)  # and it can come back
    assert sender.events[-1].get("uid") == sender.events[0].get("uid")


def test_sightings_say_which_objects_are_on_the_map() -> None:
    cut_off = Detection(Box(0, 60, 20, 100), "car", 0.9)
    sightings = make_stage(FakeSender()).process(frame(0, PERSON, cut_off), OWN)
    assert [(s.name, s.placed) for s in sightings] == [("person-1", True), ("car-2", False)]
