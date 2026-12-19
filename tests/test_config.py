from pathlib import Path
from typing import Any

import pytest

from cotbridge.config import Config, TransportConfig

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
