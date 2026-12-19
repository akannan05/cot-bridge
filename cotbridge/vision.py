"""Plain data passed from the detector to the rest of the pipeline.

Separate from the detector so that using these types does not load OpenCV and ONNX Runtime.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Final

# The small model wavers between these for a single vehicle, so NMS and tracking treat them alike.
_SAME_OBJECT: Final = {"truck": "car", "bus": "car"}


@dataclass(frozen=True, slots=True)
class Box:
    """Pixel rectangle. Origin is the top left of the image, y points down."""

    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True, slots=True)
class Detection:
    box: Box
    label: str
    confidence: float


@dataclass(frozen=True, slots=True, kw_only=True)
class FrameResult:
    """What was seen in one frame, and when the frame was taken."""

    timestamp: datetime
    width: int
    height: int
    searched_to: float
    """Lowest pixel row searched. Anything below it is unseen."""
    detections: list[Detection]
    scene_changed: bool = False
    """The video jumped, so nothing from earlier frames is still relevant."""


@dataclass(frozen=True, slots=True)
class Sighting:
    """A followed object in the current frame, for display."""

    box: Box
    name: str
    placed: bool
    """Whether it could be put on the map."""


def label_group(label: str) -> str:
    """Return the name shared by labels that may describe the same physical object."""
    return _SAME_OBJECT.get(label, label)
