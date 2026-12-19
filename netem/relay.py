"""Runs in the link test containers: relays CoT over an emulated radio link, or receives it.

Both commands print each datagram with its arrival time, so that the two ends can be compared.
"""

import argparse
import json
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import NamedTuple

import yaml

PROFILES = Path(__file__).with_name("profiles.yaml")
PORT = 4242


class Profile(NamedTuple):
    loss_percent: float
    delay_ms: float
    jitter_ms: float


def profile_names() -> list[str]:
    return list(yaml.safe_load(PROFILES.read_text(encoding="utf-8")))


def load_profile(name: str) -> Profile:
    profiles = yaml.safe_load(PROFILES.read_text(encoding="utf-8"))
    if name not in profiles:
        raise ValueError(f"unknown profile {name!r}, choose from {', '.join(profiles)}")
    profile = Profile(**{key: float(value) for key, value in profiles[name].items()})
    if not 0 <= profile.loss_percent <= 100 or not 0 <= profile.jitter_ms <= profile.delay_ms:
        raise ValueError(f"profile {name!r} is out of range: {profile}")
    return profile


def netem_commands(profile: Profile, device: str) -> list[str]:
    """Return the ``tc`` commands that shape the CoT sent through ``device``.

    Everything else passes untouched. In particular, losing the ARP requests that look up the
    viewer's address would hold messages back for seconds, which has nothing to do with the link.
    """
    netem = f"delay {profile.delay_ms:g}ms"
    if profile.jitter_ms:
        netem += f" {profile.jitter_ms:g}ms"
    if profile.loss_percent:
        netem += f" loss {profile.loss_percent:g}%"
    everything_to_first_band = "priomap" + " 0" * 16
    return [
        f"tc qdisc replace dev {device} root handle 1: prio {everything_to_first_band}",
        f"tc qdisc replace dev {device} parent 1:3 handle 30: netem {netem}",
        f"tc filter replace dev {device} parent 1: protocol ip prio 1 "
        f"u32 match ip protocol 17 0xff match ip dport {PORT} 0xffff flowid 1:3",
    ]


def receive(sock: socket.socket, forward: Callable[[bytes], object] | None = None) -> None:
    """Print every datagram, after passing it on."""
    while True:
        datagram = sock.recv(65_535)
        at = time.time()
        if forward is not None:
            forward(datagram)
        print(json.dumps({"at": at, "event": datagram.decode()}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    relay = commands.add_parser("relay", help="forward to a viewer over an emulated link")
    relay.add_argument("--to", required=True, help="host to forward to")
    relay.add_argument("--profile", required=True)
    relay.add_argument("--device", default="eth0", help="network interface to shape")
    commands.add_parser("view", help="receive only")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _exit)  # Otherwise ignored, because this is process 1.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("0.0.0.0", PORT))
        if args.command == "view":
            receive(sock)
            return
        # Only what leaves the interface is shaped, so messages from the bridge arrive unharmed.
        for command in netem_commands(load_profile(args.profile), args.device):
            subprocess.run(command.split(), check=True)
        viewer = (socket.gethostbyname(args.to), PORT)
        receive(sock, lambda datagram: sock.sendto(datagram, viewer))


def _exit(_signum: int, _frame: FrameType | None) -> None:
    sys.exit(0)


if __name__ == "__main__":
    main()
