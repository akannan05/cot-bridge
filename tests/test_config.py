from pathlib import Path
from typing import Any

import pytest

from cotbridge import drives
from cotbridge.config import Config, TransportConfig
from cotbridge.inputs.gps_sim import Route

EXAMPLE = Path(__file__).parent.parent / "config.example.yaml"


def test_example_file_documents_the_defaults() -> None:
    assert Config.load(EXAMPLE) == Config.load()


def test_environment_overrides_yaml_field_by_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("gps: {rate_hz: 2, geoid_separation_m: -10}")
    monkeypatch.setenv("COTBRIDGE_GPS__RATE_HZ", "5")
    gps = Config.load(path).gps
    assert (gps.rate_hz, gps.geoid_separation_m) == (5, -10)


def test_a_drive_brings_its_own_gps_video_and_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COTBRIDGE_DRIVE", "night_city")
    monkeypatch.setenv("COTBRIDGE_CAMERA__YAW_DEG", "5")
    config = Config.load(EXAMPLE)
    assert config.gps.gpx_path == Path("data/night_city.gpx")
    assert config.detection.source == "data/night_city.hevc"
    assert config.camera.pitch_deg == 3.6
    assert config.camera.yaw_deg == 5  # The environment still wins.
    assert config.camera.height_m == 1.45  # Not part of a drive.


def test_the_default_settings_are_those_of_the_default_drive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COTBRIDGE_DRIVE", "sf_drive")
    assert Config.load() == Config(drive="sf_drive")


def test_switching_drives_later_gives_the_same_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    switched = Config.load().with_drive("highway")
    monkeypatch.setenv("COTBRIDGE_DRIVE", "highway")
    assert switched == Config.load()


def test_unknown_drive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COTBRIDGE_DRIVE", "moon")
    with pytest.raises(ValueError, match="choose from sf_drive, "):
        Config.load()


@pytest.mark.parametrize("name", drives.load_manifest())
def test_every_drive_has_a_track_as_long_as_its_video(name: str) -> None:
    assert Route.from_gpx(drives.track_path(name)).duration == pytest.approx(60, abs=0.2)


@pytest.mark.parametrize(
    ("host", "port", "expected"),
    [
        ("239.2.3.1", None, 6969),
        ("192.168.1.5", None, 4242),
        ("viewer", None, 4242),
        ("239.2.3.1", 7000, 7000),
    ],
)
def test_port_defaults_follow_the_address_type(host: str, port: int | None, expected: int) -> None:
    assert TransportConfig(host=host, port=port).effective_port == expected


@pytest.mark.parametrize(
    "data",
    [
        {"gps": {"rate_hz": 0.5}},
        {"gps": {"rate_hz": 11}},
        {"gps": {"rate_hzz": 1}},
        {"gsp": {}},
        {"bridge": {"uid": ""}},
        {"bridge": {"stale_seconds": 10, "heartbeat_seconds": 10}},
        {"transport": {"interface": "eth0"}},
        {"transport": {"port": 0}},
        {"camera": {"hfov_deg": 180}},
        {"detection": {"confidence": 0}},
        {"detection": {"view_top": 0.8, "view_bottom": 0.8}},
    ],
    ids=str,
)
def test_invalid_settings_are_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Config.model_validate(data)


@pytest.mark.parametrize("content", ["- a", "a: [", "1: 2"])
def test_files_that_are_not_mappings_are_rejected(tmp_path: Path, content: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match=r"config\.yaml"):
        Config.load(path)


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        Config.load(tmp_path / "absent.yaml")


def test_webcam_index_may_be_written_as_a_number() -> None:
    assert Config.model_validate({"detection": {"source": 0}}).detection.source == "0"
