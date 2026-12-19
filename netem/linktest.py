"""Measures how CoT delivery holds up on an emulated radio link. Needs Docker.

Replays the drive through the relay, then writes results/linktest.md. Results of other profiles are
kept, so that running each profile once fills the whole table.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from netem.analysis import KINDS, Message, analyse
from netem.relay import load_profile, profile_names

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SERVICES = ("link-bridge", "relay", "viewer")


def compose(*args: str, profile: str, capture: bool = False) -> str:
    done = subprocess.run(
        ["docker", "compose", "--profile", "linktest", *args],
        cwd=ROOT,
        env={**os.environ, "PROFILE": profile},
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return done.stdout or ""


def measure(profile: str, seconds: float) -> dict[str, Any]:
    """Run the containers for a while, and return the summary."""

    def log_of(service: str) -> str:
        return compose("logs", "--no-log-prefix", service, profile=profile, capture=True)

    try:
        compose("up", "-d", "--build", "--force-recreate", *SERVICES, profile=profile)
        print(f"{profile}: replaying for {seconds:g} s", flush=True)
        time.sleep(seconds)
        compose("stop", "link-bridge", profile=profile)
        time.sleep(3)  # Let the last messages cross the link.
        logs = {service: log_of(service) for service in ("relay", "viewer")}
        bridge = [json.loads(line) for line in log_of("link-bridge").splitlines()]
    finally:
        compose("rm", "--stop", "--force", *SERVICES, profile=profile)

    # Kept for a closer look. Not committed.
    raw = RESULTS / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for service, log in logs.items():
        (raw / f"{profile}-{service}.jsonl").write_text(log)
    sent = [Message.parse(line) for line in logs["relay"].splitlines()]
    received = [Message.parse(line) for line in logs["viewer"].splitlines()]

    # The relay stands for "sent", so make sure that nothing was lost on the way to it.
    claimed = sum(next(r["sent"] for r in bridge if r["message"] == "stopped").values())
    if claimed != len(sent):
        raise RuntimeError(f"the bridge sent {claimed} messages, but the relay got {len(sent)}")
    return {"drive": os.environ.get("DRIVE") or "sf_drive", **asdict(analyse(sent, received))}


def render(results: dict[str, dict[str, Any]]) -> str:
    rows = [
        "| Profile | Drive | Link | Sent | Delivered | Marker lag p50 / p95 "
        "| Position age p50 / p95 | Time to clear p50 / p95 / max | Cleared only by expiry |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in results.items():
        link = load_profile(name)
        sent, delivered = r["sent"], r["delivered"]
        total = sum(sent[kind] for kind in KINDS)
        rows.append(
            f"| {name} | {r['drive']} "
            f"| {link.loss_percent:g}% loss, {link.delay_ms:g} ± {link.jitter_ms:g} ms "
            f"| {total} in {r['duration_s']:.0f} s "
            f"| {sum(delivered[kind] for kind in KINDS) / total:.1%} "
            f"| {r['lag_ms'][0]:.0f} / {r['lag_ms'][1]:.0f} ms "
            f"| {r['age_ms'][0]:.0f} / {r['age_ms'][1]:.0f} ms "
            f"| {r['clear_s'][0]:.2f} / {r['clear_s'][1]:.2f} / {r['clear_s'][2]:.2f} s "
            f"| {r['expired']} of {r['cleared']} |"
        )
    return f"""# Link test

Written by `make linktest PROFILE=good|degraded|bad`. Do not edit.

{chr(10).join(rows)}

- **Link**: one-way loss and delay, emulated with `tc netem`. This is not a real radio.
- **Marker lag**: from the GPS fix or video frame until the position reaches the viewer. Lost
  messages do not count.
- **Position age**: how old the viewer's newest position of the bridge is, at any moment. This does
  include the effect of lost messages.
- **Time to clear**: from the bridge deleting a marker until the viewer stops showing it. If every
  copy of the delete is lost, the marker stays until it goes stale. This is calculated for a simple
  viewer, in which a position that arrives late brings a deleted marker back. TAK clients may
  differ.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure CoT delivery on an emulated link")
    parser.add_argument("--profile", default="good")
    parser.add_argument("--seconds", type=float, default=300)
    args = parser.parse_args()
    try:
        load_profile(args.profile)
        summary = measure(args.profile, args.seconds)
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"link test failed: {error}", file=sys.stderr)
        return 1
    RESULTS.mkdir(exist_ok=True)
    stored = RESULTS / "linktest.json"
    results = json.loads(stored.read_text()) if stored.exists() else {}
    results[args.profile] = summary
    results = {name: results[name] for name in profile_names() if name in results}
    stored.write_text(json.dumps(results, indent=2) + "\n")
    report = render(results)
    (RESULTS / "linktest.md").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
