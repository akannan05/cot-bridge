import asyncio
import json
import socket
from pathlib import Path
from typing import Any

import pytest
import websockets

from cotbridge import drives
from cotbridge.app import run
from cotbridge.config import Config
from cotbridge.drives import DriveSwitch


def test_drives_are_offered_once_their_video_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "drives.toml"
    manifest.write_text('[a]\ndescription = "A"\n[b]\ndescription = "B"\n')
    monkeypatch.setattr(drives, "MANIFEST", manifest)
    switch = DriveSwitch(tmp_path / "a.gpx", needs_video=True)
    assert not switch.choose("b")
    (tmp_path / "b.hevc").touch()
    assert switch.status() == {
        "current": "a",
        "choices": [
            {"name": "a", "description": "A", "ready": False},
            {"name": "b", "description": "B", "ready": True},
        ],
    }
    assert switch.choose("b")
    assert not switch.choose("../b")
    assert not switch.choose(None)
    assert DriveSwitch(tmp_path / "a.gpx", needs_video=False).choose("b")


def test_the_latest_choice_wins() -> None:
    async def main() -> str:
        switch = DriveSwitch(drives.track_path("sf_drive"), needs_video=False)
        switch.choose("highway")
        switch.choose("night_city")
        return await asyncio.wait_for(switch.next(), 1)

    assert asyncio.run(main()) == "night_city"


def test_your_own_recording_cannot_be_switched_away(tmp_path: Path) -> None:
    switch = DriveSwitch(tmp_path / "mine.gpx", needs_video=False)
    assert switch.status() == {"current": None, "choices": []}
    assert not switch.choose("highway")


def test_the_page_can_switch_drives() -> None:
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    config = Config.model_validate(
        {
            "gps": {"rate_hz": 10},
            "transport": {"host": "127.0.0.1", "port": 9},
            "web": {"port": port},
            "detection": {"enabled": False},
        }
    )

    async def main() -> None:
        bridge = asyncio.create_task(run(config))
        await asyncio.sleep(0.5)
        async with (
            asyncio.timeout(20),
            websockets.connect(f"ws://127.0.0.1:{port}/ws") as page,
        ):

            async def wait_for(drive: str) -> None:
                """Wait until the bridge says that it plays a drive, and is where that starts."""
                start = config.with_drive(drive).gps.gpx_path.read_text()
                latitude = float(start.split('lat="')[1].split('"')[0])
                playing = False
                while True:
                    message: Any = json.loads(await page.recv())
                    if isinstance(message, dict):
                        playing = message["drives"]["current"] == drive
                    elif playing and abs(message[0]["lat"] - latitude) < 0.002:
                        return

            await wait_for("sf_drive")
            for nonsense in ("", "[]", "null", '{"drive": 1}', '{"drive": "moon"}'):
                await page.send(nonsense)
            await page.send('{"drive": "highway"}')
            await wait_for("highway")
            await page.send('{"drive": "sf_drive"}')
            await wait_for("sf_drive")
        bridge.cancel()
        with pytest.raises(asyncio.CancelledError):
            await bridge

    asyncio.run(main())
