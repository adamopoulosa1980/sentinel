"""Ghost-target mesh: a compact wire codec over a Radio datalink.

A ghost (see geo.py) is a target geolocated once by whoever can see it and then
shared so every unit can draw it in its own first-person view -- even with no
line of sight. This module is the transport: it packs a GhostTarget into a tiny,
LoRa-friendly frame, ships it over the HAL Radio, and keeps a freshness-expiring
roster of what every peer has reported.

Wire frame -- 27 bytes, big-endian, one ghost per frame:

    off  size  field         encoding
    0    1     version       protocol version (=1)
    1    4     id            u32 global track id: (station << 16) | seq (see fusion.py)
    5    2     bearing       u16 centi-degrees from bullseye [0, 36000)
    7    2     range         u16 metres from bullseye (saturating)
    9    2     alt           i16 metres (saturating)
    11   1     cls           u8 class code (see CLS_CODES)
    12   1     source        u8 source code (see SRC_CODES)
    13   4     t             u32 epoch seconds the ghost was generated
    17   2     sigma_cross   u16 cross-track (perpendicular to LOS) sigma, metres
    19   2     ve            i16 velocity east, 0.1 m/s
    21   2     vn            i16 velocity north, 0.1 m/s
    23   2     los           u16 centi-degrees, observer->target bearing (range axis)
    25   2     range_sigma   u16 along-LOS (range) sigma, metres

The id is a *global* id so two units can converge on a common id for one target
(fusion.py); the LOS bearing + both sigma axes let receivers triangulate. It is
still tiny for a LoRa payload.

Everything is bullseye-relative, so a frame never reveals an absolute position;
an interceptor without the shared bullseye learns only "something, this bearing
and range off an unknown point".
"""
from __future__ import annotations

import logging
import struct
from typing import TYPE_CHECKING, Dict, List, Optional

from geo import GhostTarget

if TYPE_CHECKING:
    from hal.base import Radio

log = logging.getLogger("sentinel.mesh")

VERSION = 1
_FMT = ">BIHHhBBIHhhHH"      # 27 bytes; see module docstring
FRAME_LEN = struct.calcsize(_FMT)

# Class / source <-> compact codes. Unknown values round-trip to the fallbacks.
CLS_CODES = {"person": 0, "vehicle": 1, "drone": 2, "aircraft": 3, "unknown": 4}
SRC_CODES = {"peer": 0, "drone": 1, "manual": 2}
_CLS_NAMES = {v: k for k, v in CLS_CODES.items()}
_SRC_NAMES = {v: k for k, v in SRC_CODES.items()}


def _sat(value, lo, hi) -> int:
    return int(max(lo, min(hi, round(value))))


def encode(g: GhostTarget) -> bytes:
    """Pack a GhostTarget into a fixed 27-byte frame."""
    return struct.pack(
        _FMT,
        VERSION,
        _sat(g.id, 0, 0xFFFFFFFF),
        _sat((g.be_bearing % 360.0) * 100.0, 0, 35999),
        _sat(g.be_range, 0, 0xFFFF),
        _sat(g.alt, -32768, 32767),
        CLS_CODES.get(g.cls, CLS_CODES["unknown"]),
        SRC_CODES.get(g.source, SRC_CODES["peer"]),
        _sat(g.t, 0, 0xFFFFFFFF),
        _sat(g.sigma_m, 0, 0xFFFF),
        _sat(g.ve * 10.0, -32768, 32767),
        _sat(g.vn * 10.0, -32768, 32767),
        _sat((g.los_bearing % 360.0) * 100.0, 0, 35999),
        _sat(g.range_sigma, 0, 0xFFFF),
    )


def decode(frame: bytes) -> Optional[GhostTarget]:
    """Parse a frame back into a GhostTarget, or None if it is malformed."""
    if len(frame) != FRAME_LEN:
        return None
    try:
        (ver, gid, brng_c, rng, alt, cls_c, src_c, t,
         sigma, ve_i, vn_i, los_c, rsig) = struct.unpack(_FMT, frame)
    except struct.error:
        return None
    if ver != VERSION:
        log.debug("dropping frame with unknown version %d", ver)
        return None
    return GhostTarget(
        id=gid,
        be_bearing=brng_c / 100.0,
        be_range=float(rng),
        alt=float(alt),
        cls=_CLS_NAMES.get(cls_c, "unknown"),
        source=_SRC_NAMES.get(src_c, "peer"),
        t=float(t),
        sigma_m=float(sigma),
        los_bearing=los_c / 100.0,
        range_sigma=float(rsig),
        ve=ve_i / 10.0,
        vn=vn_i / 10.0,
    )


class Mesh:
    """Broadcasts local ghosts and maintains a freshness-expiring peer roster.

    The roster is keyed by ghost id; a newer report for the same id supersedes an
    older one, and entries older than `ttl_s` are dropped on poll() so a target
    nobody has refreshed fades out rather than lingering forever.
    """

    def __init__(self, radio: "Radio", self_id: int = 0) -> None:
        self.radio = radio
        self.self_id = self_id
        self.roster: Dict[int, GhostTarget] = {}

    def broadcast(self, ghost: GhostTarget, local: bool = True) -> None:
        """Transmit a ghost. With local=True also seed it into our own roster
        (a radio never hears its own send, but the originator should still see
        what it just marked)."""
        if local:
            self.roster[ghost.id] = ghost
        self.radio.send(encode(ghost))

    def poll(self, now: float, ttl_s: float) -> List[GhostTarget]:
        """Ingest received frames, expire stale ghosts, return the live roster."""
        for frame in self.radio.recv():
            g = decode(frame)
            if g is None:
                continue
            prev = self.roster.get(g.id)
            if prev is not None and prev.t > g.t:
                continue  # keep the fresher report if frames arrive out of order
            self.roster[g.id] = g
        stale = [gid for gid, g in self.roster.items() if now - g.t > ttl_s]
        for gid in stale:
            del self.roster[gid]
        return list(self.roster.values())
