"""UDP multicast radio: a real datalink for Sentinel units on one LAN.

Carries the exact same wire frames as mesh.py, but over an IPv4 multicast group
instead of the mock in-process bus -- so two real instances (on one host via
loopback, or across a subnet) exchange ghosts. Selected with `--radio udp`;
works with either HAL backend.

A broadcast medium echoes a sender's own datagrams back to it, so each instance
prefixes every datagram with a random 4-byte nonce and drops any datagram
carrying its own nonce. The multicast group is admin-scoped (239.x) and TTL 1,
so traffic stays on the local subnet.
"""
from __future__ import annotations

import logging
import os
import socket
import struct
import zlib
from typing import List

from .base import Radio

log = logging.getLogger("sentinel.hal.udp")

GROUP = "239.255.13.7"        # local admin-scoped multicast group
PORT_BASE = 45000
MAX_DGRAM = 2048


def port_for(channel: str) -> int:
    """Deterministic port per logical channel (stable across instances)."""
    return PORT_BASE + zlib.crc32(channel.encode()) % 1000


class UdpRadio(Radio):
    def __init__(self, channel: str = "sentinel", group: str = GROUP) -> None:
        self.channel = channel
        self.group = group
        self.port = port_for(channel)
        self.nonce = os.urandom(4)            # per-instance -> ignore our own echoes
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", self.port))               # '' + REUSEADDR: co-hosted units share it
        mreq = struct.pack("=4sl", socket.inet_aton(group), socket.INADDR_ANY)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        s.setblocking(False)
        self._sock = s
        log.info("UdpRadio[%s] group %s port %d", channel, group, self.port)

    def send(self, payload: bytes) -> None:
        try:
            self._sock.sendto(self.nonce + bytes(payload), (self.group, self.port))
        except OSError as e:                   # link down etc. -- never crash the loop
            log.debug("UdpRadio send failed: %s", e)

    def recv(self) -> List[bytes]:
        out: List[bytes] = []
        while True:
            try:
                data, _addr = self._sock.recvfrom(MAX_DGRAM)
            except (BlockingIOError, OSError):
                break                          # nothing more queued
            if len(data) >= 4 and data[:4] != self.nonce:
                out.append(data[4:])           # strip nonce; drop our own echoes
        return out

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
