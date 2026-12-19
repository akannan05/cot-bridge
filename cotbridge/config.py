"""Configuration: YAML file, overridden by ``COTBRIDGE_*`` environment variables.

Nested fields use a double underscore: ``gps.rate_hz`` is ``COTBRIDGE_GPS__RATE_HZ``.
Unknown keys are errors, so a typo cannot silently leave a default in place.
"""

import os
from ipaddress import IPv4Address
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from cotbridge import drives

Seconds = Annotated[float, Field(ge=0.1, le=86_400)]
RateHz = Annotated[float, Field(gt=0.0, le=100.0)]

_MULTICAST_PORT = 6969
_UNICAST_PORT = 4242


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BridgeConfig(_Section):
    """Identity and timing of the bridge's own marker."""

    uid: str = Field("cotbridge-01", min_length=1)
    callsign: str = Field("EDGE-1", min_length=1)
    stale_seconds: Seconds = 60.0
    heartbeat_seconds: Seconds = 10.0
    max_rate_hz: RateHz = 10.0

    @field_validator("uid")
    @classmethod
    def _uid_is_printable(cls, value: str) -> str:
        if not value.strip() or not value.isprintable():
            raise ValueError("uid must be non-empty printable text")
        return value

    @model_validator(mode="after")
    def _heartbeat_beats_stale(self) -> Self:
        if self.heartbeat_seconds >= self.stale_seconds:
            raise ValueError("heartbeat_seconds must be less than stale_seconds")
        return self


class GpsConfig(_Section):
    """Simulated GPS receiver."""

    gpx_path: Path = Path("data/sf_drive.gpx")
    rate_hz: float = Field(5.0, ge=1.0, le=10.0)
    geoid_separation_m: float = Field(-32.5, ge=-110.0, le=90.0)
    """Ellipsoid-to-sea-level offset. About -32.5 m in San Francisco."""


class CameraConfig(_Section):
    """How the camera is mounted, at the bridge's position.

    The defaults describe the sample video. The README explains where they come from.
    """

    yaw_deg: float = Field(-0.8, ge=-180.0, le=180.0)
    """Direction relative to the direction of travel. Positive is to the right."""
    pitch_deg: float = Field(3.8, ge=0.0, le=90.0)
    """Below the horizon."""
    height_m: float = Field(1.45, gt=0.0, le=1000.0)
    hfov_deg: float = Field(65.2, ge=5.0, le=160.0)
    max_range_m: float = Field(40.0, gt=0.0)
    aim_error_deg: float = Field(0.8, ge=0.0, le=45.0)
    """One-sigma uncertainty of the viewing direction. Sets the reported accuracy."""


class DetectionConfig(_Section):
    """Object detector and tracker."""

    enabled: bool = True
    source: str = Field("data/sf_drive.hevc", min_length=1)
    """A video file, or a webcam index such as ``"0"``. A file should have been recorded together
    with ``gps.gpx_path``: the two start, and start over, at the same moment."""
    fps: float | None = Field(20.0, gt=0.0, le=240.0)
    """Overrides the frame rate stated by the video. The sample is a raw stream without one."""
    model_path: Path = Path("models/yolo11n.onnx")
    labels: tuple[str, ...] = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
    confidence: float = Field(0.4, gt=0.0, le=1.0)
    nms_iou: float = Field(0.45, gt=0.0, le=1.0)
    threads: int = Field(2, ge=1, le=64)
    view_top: float = Field(0.3, ge=0.0, lt=1.0)
    view_bottom: float = Field(0.8, gt=0.0, le=1.0)
    """Part of the image to search, as fractions of its height. The defaults leave out the sky and
    the bonnet in the sample video, which saves about 40% of the CPU time."""
    min_hits: int = Field(3, ge=1)
    """Sightings needed before an object is reported."""
    track_iou: float = Field(0.3, gt=0.0, le=1.0)
    lost_after_seconds: Seconds = 1.0
    stale_seconds: Seconds = 15.0
    max_rate_hz: RateHz = 2.0
    """Per object. Lower than the video frame rate, to save bandwidth."""
    delete_repeats: int = Field(2, ge=0, le=10)
    """Extra copies of each delete, one second apart, in case the first is lost."""

    @field_validator("source", mode="before")
    @classmethod
    def _accept_bare_index(cls, value: object) -> object:
        return str(value) if isinstance(value, int) and not isinstance(value, bool) else value

    @model_validator(mode="after")
    def _view_is_not_empty(self) -> Self:
        if self.view_top >= self.view_bottom:
            raise ValueError("view_top must be less than view_bottom")
        return self


class TransportConfig(_Section):
    """Where events go. A multicast ``host`` (224.0.0.0/4) selects multicast."""

    host: str = Field("239.2.3.1", min_length=1)
    port: int | None = Field(None, ge=1, le=65_535)
    """Defaults to 6969 for multicast and 4242 for unicast."""
    ttl: int = Field(1, ge=0, le=255)
    interface: IPv4Address = IPv4Address("127.0.0.1")
    """Local address to multicast from. Loopback by default, so positions stay on this machine
    until that is changed on purpose. ``0.0.0.0`` lets the OS choose."""

    @property
    def effective_port(self) -> int:
        if self.port is not None:
            return self.port
        try:
            multicast = IPv4Address(self.host).is_multicast
        except ValueError:  # A hostname.
            multicast = False
        return _MULTICAST_PORT if multicast else _UNICAST_PORT


class WebConfig(_Section):
    """Map, health and metrics server. There is no login, so it is local-only by default."""

    enabled: bool = True
    host: str = Field("127.0.0.1", min_length=1)
    port: int = Field(8080, ge=1, le=65_535)
    video: bool = True
    """Offer the camera view. Frames are only encoded while someone is watching."""


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="COTBRIDGE_", env_nested_delimiter="__", extra="forbid", frozen=True
    )

    drive: str | None = None
    """A recorded drive from ``data/drives.toml``. It takes the place of the GPS track, the video
    and the camera angles in the file. Environment variables still override those one by one."""
    bridge: BridgeConfig = BridgeConfig()
    gps: GpsConfig = GpsConfig()
    camera: CameraConfig = CameraConfig()
    detection: DetectionConfig = DetectionConfig()
    transport: TransportConfig = TransportConfig()
    web: WebConfig = WebConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # YAML values arrive as init arguments. Listing env first lets it override them.
        return env_settings, init_settings

    @classmethod
    def load(cls, path: Path | None = None) -> Self:
        """Load from ``path`` (if given) and the environment.

        Raises ``OSError`` if the file cannot be read and ``ValueError`` if it is invalid.
        """
        data: object = None
        if path is not None:
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            except yaml.YAMLError as error:
                raise ValueError(f"{path} is not valid YAML: {error}") from error
        if data is None:  # No file, or an empty one.
            data = {}
        if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
            raise ValueError(f"{path} must contain a mapping at the top level")
        drive = os.environ.get("COTBRIDGE_DRIVE") or data.get("drive")
        if drive is not None:
            settings = _drive_settings(str(drive))
            data = {**data, **{key: {**(data.get(key) or {}), **settings[key]} for key in settings}}
            data["drive"] = str(drive)
        return cls(**data)

    def with_drive(self, name: str) -> Self:
        """Return a copy that plays another recorded drive."""
        values = _drive_settings(name)
        sections = {key: getattr(self, key).model_copy(update=values[key]) for key in values}
        return self.model_copy(update={**sections, "drive": name})


def _drive_settings(name: str) -> dict[str, dict[str, Any]]:
    manifest = drives.load_manifest()
    if name not in manifest:
        raise ValueError(f"unknown drive {name!r}, choose from {', '.join(manifest)}")
    drive = manifest[name]
    return {
        "gps": {"gpx_path": drives.track_path(name)},
        "camera": {"yaw_deg": drive["camera_yaw_deg"], "pitch_deg": drive["camera_pitch_deg"]},
        "detection": {"source": str(drives.video_path(name)), "fps": drive["video_fps"]},
    }
