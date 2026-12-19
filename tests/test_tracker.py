import pytest

from cotbridge.inputs.detector import Box, Detection
from cotbridge.tracker import IouTracker, iou


def seen_at(x: float, label: str = "person", confidence: float = 0.8) -> Detection:
    return Detection(Box(x, 0, x + 10, 20), label, confidence)


def make_tracker(min_hits: int = 1) -> IouTracker:
    return IouTracker(min_iou=0.3, min_hits=min_hits, lost_after=1.0)


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (Box(0, 0, 10, 10), 1.0),
        (Box(5, 0, 15, 10), 50 / 150),
        (Box(10, 0, 20, 10), 0.0),
        (Box(50, 50, 60, 60), 0.0),
        (Box(3, 3, 3, 3), 0.0),
    ],
    ids=["same", "half", "touching", "apart", "empty"],
)
def test_iou(other: Box, expected: float) -> None:
    assert iou(Box(0, 0, 10, 10), other) == pytest.approx(expected)


def test_moving_objects_keep_their_ids_whatever_the_detection_order() -> None:
    tracker = make_tracker()
    ids = set()
    for step in range(20):
        left, right = seen_at(step * 2), seen_at(200 - step * 2)
        seen = tracker.update([left, right] if step % 2 else [right, left], step / 10).seen
        ids.add(tuple(t.id for t in sorted(seen, key=lambda t: t.detection.box.left)))
    assert len(ids) == 1


def test_best_overlap_wins() -> None:
    tracker = make_tracker()
    (first,) = tracker.update([seen_at(0)], 0.0).seen
    seen = tracker.update([seen_at(4), seen_at(1)], 0.1).seen
    assert next(t for t in seen if t.id == first.id).detection.box.left == 1


def test_brief_false_detections_are_never_reported() -> None:
    tracker = make_tracker(min_hits=3)
    assert tracker.update([seen_at(0)], 0.0).seen == []
    assert tracker.update([seen_at(0)], 0.1).seen == []
    assert tracker.update([], 5.0).lost == []
    for step in range(3):
        changes = tracker.update([seen_at(0)], 6 + step / 10)
    assert len(changes.seen) == 1


def test_short_gaps_are_bridged_and_long_ones_reported_lost_once() -> None:
    tracker = make_tracker()
    (track,) = tracker.update([seen_at(0)], 0.0).seen
    gap = tracker.update([], 0.9)
    assert (gap.seen, gap.lost) == ([], [])
    assert [t.id for t in tracker.update([seen_at(1)], 0.95).seen] == [track.id]
    assert [t.id for t in tracker.update([], 2.0).lost] == [track.id]
    assert tracker.update([], 2.1).lost == []
    (again,) = tracker.update([seen_at(1)], 2.2).seen
    assert again.id != track.id


def test_a_vehicle_that_changes_label_keeps_its_id_and_majority_label() -> None:
    tracker = make_tracker()
    ids = set()
    for step, label in enumerate(["car", "car", "truck", "car", "bus"]):
        (track,) = tracker.update([seen_at(0, label)], step / 10).seen
        ids.add(track.id)
    assert len(ids) == 1
    assert track.label == "car"


def test_different_kinds_of_object_are_never_matched() -> None:
    tracker = make_tracker()
    (person,) = tracker.update([seen_at(0)], 0.0).seen
    (bicycle,) = tracker.update([seen_at(0, "bicycle")], 0.1).seen
    assert person.id != bicycle.id
