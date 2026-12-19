"""End to end over real sockets on the loopback interface."""

import asyncio
import socket
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from cotbridge.app import run
from cotbridge.config import Config
from cotbridge.transport import UdpSender

GPX = Path(__file__).parent.parent / "data" / "sf_drive.gpx"
LOOPBACK = "127.0.0.1"


def _receiver(group: str | None = None) -> socket.socket:
    """Open a socket on a free port, joined to ``group`` on loopback if given."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((group or LOOPBACK, 0))
    if group:
        member = struct.pack("4s4s", socket.inet_aton(group), socket.inet_aton(LOOPBACK))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, member)
    sock.settimeout(2)
    return sock


@pytest.mark.parametrize("group", [None, "239.2.3.1"], ids=["unicast", "multicast"])
def test_datagrams_arrive(group: str | None) -> None:
    async def send(port: int) -> bool:
        with await UdpSender.open(group or LOOPBACK, port, ttl=1, interface=LOOPBACK) as sender:
            return sender.send(b"hello")

    with _receiver(group) as receiver:
        assert asyncio.run(send(receiver.getsockname()[1]))
        assert receiver.recv(2048) == b"hello"


def test_send_failure_is_reported_not_raised() -> None:
    async def send() -> bool:
        with await UdpSender.open(LOOPBACK, 9, ttl=1, interface=LOOPBACK) as sender:
            return sender.send(b"x" * 70_000)  # Larger than any UDP datagram.

    assert asyncio.run(send()) is False


@pytest.mark.realtime
def test_bridge_streams_a_moving_position_at_the_configured_rate() -> None:
    with _receiver("239.2.3.1") as receiver:
        config = Config.model_validate(
            {
                "gps": {"gpx_path": GPX, "rate_hz": 10},
                "transport": {"port": receiver.getsockname()[1]},
                "web": {"enabled": False},
                "detection": {"enabled": False},
            }
        )

        async def main() -> None:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(run(config), 1.05)

        asyncio.run(main())
        receiver.setblocking(False)
        events = []
        while True:
            try:
                events.append(ET.fromstring(receiver.recv(2048)))
            except BlockingIOError:
                break

    assert 10 <= len(events) <= 11
    assert {(e.get("uid"), e.get("type"), e.get("how")) for e in events} == {
        ("cotbridge-01", "a-f-G-U-C", "m-g")
    }
    times = [e.attrib["time"] for e in events]
    assert times == sorted(set(times))
    latitudes = [point.get("lat") for e in events for point in e.iter("point")]
    assert len(set(latitudes)) > 5
