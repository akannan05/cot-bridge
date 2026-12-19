import hashlib
import importlib.util
import re
import threading
import zlib
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "fetch_assets.py"
spec = importlib.util.spec_from_file_location("fetch_assets", SCRIPT)
assert spec is not None and spec.loader is not None
fetch_assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_assets)

VIDEO = bytes(range(256)) * 40
_deflate = zlib.compressobj(0, zlib.DEFLATED, -zlib.MAX_WBITS)
PACKED = _deflate.compress(VIDEO) + _deflate.flush()
ARCHIVE = b"before" + PACKED + b"after"


class FlakyServer(BaseHTTPRequestHandler):
    """Promises everything that is asked for, but hangs up after 4000 bytes."""

    def do_GET(self) -> None:
        match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers["Range"])
        assert match is not None
        body = ARCHIVE[int(match[1]) : int(match[2]) + 1 if match[2] else None]
        self.send_response(206 if self.path == "/file" else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[:4000])

    def log_message(self, format: str, *args: object) -> None: ...


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(fetch_assets, "_RETRY_S", 0)
    with ThreadingHTTPServer(("127.0.0.1", 0), FlakyServer) as http:
        threading.Thread(target=http.serve_forever).start()
        yield f"http://127.0.0.1:{http.server_port}"
        http.shutdown()


@pytest.mark.parametrize(
    ("part", "expected"), [(None, ARCHIVE), ((6, len(PACKED)), VIDEO)], ids=["whole", "part"]
)
def test_a_download_continues_after_the_connection_drops(
    server: str, tmp_path: Path, part: tuple[int, int] | None, expected: bytes
) -> None:
    digest = hashlib.sha256(expected).hexdigest()
    asset = fetch_assets.Asset(Path("data/x"), f"{server}/file", digest, "MIT", part)
    fetch_assets.fetch(asset, tmp_path)
    assert (tmp_path / "data/x").read_bytes() == expected


def test_a_wrong_file_is_not_saved(server: str, tmp_path: Path) -> None:
    asset = fetch_assets.Asset(Path("x"), f"{server}/file", "0" * 64, "MIT")
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch_assets.fetch(asset, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_missing_file_is_not_retried(server: str, tmp_path: Path) -> None:
    asset = fetch_assets.Asset(Path("x"), f"{server}/missing", "0" * 64, "MIT")
    with pytest.raises(OSError, match="404"):
        fetch_assets.fetch(asset, tmp_path)
