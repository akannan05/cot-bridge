"""Recorded drives, and switching between them while the bridge runs."""

import asyncio
import tomllib
from pathlib import Path
from typing import Any

MANIFEST = Path("data/drives.toml")


def load_manifest() -> dict[str, dict[str, Any]]:
    return tomllib.loads(MANIFEST.read_text(encoding="utf-8"))


def track_path(name: str) -> Path:
    return MANIFEST.with_name(f"{name}.gpx")


def video_path(name: str) -> Path:
    return MANIFEST.with_name(f"{name}.hevc")


class DriveSwitch:
    """Offers the recorded drives to viewers, and passes on which one they choose."""

    def __init__(self, gpx_path: Path, *, needs_video: bool) -> None:
        """``gpx_path`` is the track being played.

        If it is not one of the recorded drives, then there is nothing to choose from: a bridge
        with a real camera or its own recording must not be switched to a replay by a viewer.
        """
        drives = load_manifest() if MANIFEST.is_file() else {}
        playing = gpx_path.resolve()
        self.current = next((n for n in drives if track_path(n).resolve() == playing), None)
        self._drives = drives if self.current else {}
        self._needs_video = needs_video
        self._chosen: str | None = None
        self._wake = asyncio.Event()

    def status(self) -> dict[str, Any]:
        """Describe the choice for the page, JSON-ready."""
        return {
            "current": self.current,
            "choices": [
                {"name": name, "description": drive["description"], "ready": self._is_ready(name)}
                for name, drive in self._drives.items()
            ],
        }

    def choose(self, name: object) -> bool:
        """Ask for another drive. Returns whether that is possible."""
        if not isinstance(name, str) or name not in self._drives or not self._is_ready(name):
            return False
        self._chosen = name
        self._wake.set()
        return True

    async def next(self) -> str:
        """Wait until a drive other than the current one is chosen."""
        while True:
            await self._wake.wait()
            self._wake.clear()
            if self._chosen is not None and self._chosen != self.current:
                return self._chosen

    def _is_ready(self, name: str) -> bool:
        # Downloads are renamed into place, so a video that exists is complete.
        return not self._needs_video or video_path(name).is_file()
