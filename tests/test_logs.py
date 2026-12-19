import json
import logging
import sys

from cotbridge.logs import JsonFormatter


def test_extras_and_exceptions_become_one_json_line() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.getLogger("x").makeRecord(
            "x", logging.ERROR, "f", 1, "failed %d", (3,), sys.exc_info(), extra={"uid": "a\nb"}
        )
    line = JsonFormatter().format(record)
    assert "\n" not in line
    entry = json.loads(line)
    assert entry.keys() == {"time", "level", "logger", "message", "uid", "exception"}
    assert (entry["level"], entry["message"], entry["uid"]) == ("error", "failed 3", "a\nb")
    assert "boom" in entry["exception"]
