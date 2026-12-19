"""Configuration: YAML file, overridden by ``COTBRIDGE_*`` environment variables.

Nested fields use a double underscore: ``gps.rate_hz`` is ``COTBRIDGE_GPS__RATE_HZ``.
Unknown keys are errors, so a typo cannot silently leave a default in place.
"""

from ipaddress import IPv4Address
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

Seconds = Annotated[float, Field(ge=0.1, le=86_400)]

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

    gpx_path: Path = Path("data/ucla_walk.gpx")
    rate_hz: float = Field(1.0, ge=1.0, le=10.0)
    geoid_separation_m: float = Field(-35.0, ge=-110.0, le=90.0)
    """Ellipsoid-to-sea-level offset. About -35 m in Los Angeles."""


class DetectionConfig(_Section):
    stale_seconds: Seconds = 15.0


class TransportConfig(_Section):
    """Where events go. A multicast ``host`` (224.0.0.0/4) selects multicast."""

    host: str = Field("239.2.3.1", min_length=1)
    port: int | None = Field(None, ge=1, le=65_535)
    """Defaults to 6969 for multicast and 4242 for unicast."""
    ttl: int = Field(1, ge=0, le=255)
    interface: IPv4Address = IPv4Address("127.0.0.1")
    """Local address to multicast from. Loopback by default, so positions stay on this machine
    until that is changed on purpose. ``0.0.0.0`` lets the OS choose."""
    max_rate_hz: float = Field(10.0, gt=0.0, le=100.0)
    """Per uid."""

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


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="COTBRIDGE_", env_nested_delimiter="__", extra="forbid", frozen=True
    )

    bridge: BridgeConfig = BridgeConfig()
    gps: GpsConfig = GpsConfig()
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
        return cls(**data)
