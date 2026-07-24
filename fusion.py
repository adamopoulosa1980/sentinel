"""Cross-unit track fusion: give the same physical target one common global id,
and a triangulated position from several observers' bearings.

Local tracker ids (BoT-SORT) are per-camera and meaningless across units. So
identity is rebuilt one level up:

  * Each published track carries a globally-unique **composite gid** =
    (station_id << 16) | seq -- unique with no coordination.
  * Observations are associated by a **Mahalanobis gate** in the bullseye ENU
    frame under each report's *anisotropic* covariance (wide along the observer's
    line of sight, where monocular range is poor; narrow across it) plus class
    and velocity. So two units that disagree mostly on range still associate.
  * The **canonical** id of a merged cluster is the *minimum* gid in it -- every
    unit computes the same minimum independently, so the common id converges over
    a lossy mesh with no leader or handshake (a CRDT-style merge), and stays
    stable as the target moves.
  * `triangulate()` fuses a cluster's oriented error ellipses by information
    (inverse-covariance) weighting -- intersecting the observers' bearings for a
    far tighter fix than any single monocular estimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List

GID_STATION_SHIFT = 16
GID_SEQ_MASK = 0xFFFF


def make_gid(station: int, seq: int) -> int:
    """Compose a globally-unique id from a station id and a per-station sequence."""
    return ((station & 0xFFFF) << GID_STATION_SHIFT) | (seq & GID_SEQ_MASK)


def gid_station(gid: int) -> int:
    return (gid >> GID_STATION_SHIFT) & 0xFFFF


def gid_seq(gid: int) -> int:
    return gid & GID_SEQ_MASK


def gid_label(gid: int) -> str:
    """Short human form, e.g. 'G1.3' for station 1, sequence 3."""
    return f"G{gid_station(gid)}.{gid_seq(gid)}"


@dataclass
class Obs:
    """One observation of a target in the bullseye ENU frame, tagged with the gid
    of the track that produced it, plus its oriented uncertainty and velocity."""
    gid: int
    e: float                 # east metres from bullseye
    n: float                 # north metres from bullseye
    sc: float = 10.0         # cross-track (perpendicular to LOS) 1-sigma, metres
    cls: str = "person"
    los: float = 0.0         # observer->target bearing (deg): range-uncertainty axis
    sr: float = 50.0         # along-LOS (range) 1-sigma, metres
    ve: float = 0.0          # velocity east, m/s
    vn: float = 0.0          # velocity north, m/s


@dataclass
class FusedTarget:
    """A cluster's fused estimate: canonical id, triangulated position + spread,
    mean velocity, and how many distinct stations contributed."""
    gid: int
    e: float
    n: float
    sigma: float
    ve: float
    vn: float
    reporters: int


# ----------------------- 2x2 symmetric-matrix helpers -----------------------
# A symmetric 2x2 is stored as (m00, m01, m11).

def obs_cov(los_deg, sr, sc):
    """Covariance of one observation: sr^2 along the LOS bearing, sc^2 across it.
    The oriented error ellipse shared by the fuser, triangulation and the tracker."""
    t = math.radians(los_deg)
    ux, uy = math.sin(t), math.cos(t)        # LOS unit vector (east, north)
    vx, vy = math.cos(t), -math.sin(t)       # perpendicular
    sr2, sc2 = sr * sr, sc * sc
    return (sr2 * ux * ux + sc2 * vx * vx,
            sr2 * ux * uy + sc2 * vx * vy,
            sr2 * uy * uy + sc2 * vy * vy)


def course(ve, vn):
    """Compass bearing (deg, 0=N clockwise) of a velocity vector, or None if the
    track is essentially stationary (direction is undefined at rest)."""
    if math.hypot(ve, vn) < 1e-6:
        return None
    return (math.degrees(math.atan2(ve, vn)) + 360.0) % 360.0


def _inv(m):
    m00, m01, m11 = m
    det = m00 * m11 - m01 * m01
    if abs(det) < 1e-9:
        det = 1e-9 if det >= 0 else -1e-9
    inv = 1.0 / det
    return (m11 * inv, -m01 * inv, m00 * inv)


def _maha2(dx, dy, info):
    s00, s01, s11 = info
    return dx * (s00 * dx + s01 * dy) + dy * (s01 * dx + s11 * dy)


class TrackFuser:
    """Union-find over gids. Associates observations by a Mahalanobis gate under
    anisotropic covariance + class + velocity, and keeps the canonical (minimum)
    gid of each merged cluster. Merges persist across frames (stable identity)."""

    def __init__(self, gate_k: float = 3.0, vel_gate: float = 8.0) -> None:
        self.gate_k2 = gate_k * gate_k           # chi-square gate on 2 dof
        self.vel_gate = vel_gate                 # max |dv| (m/s) to still associate
        self._parent: Dict[int, int] = {}

    def _find(self, gid: int) -> int:
        parent = self._parent
        parent.setdefault(gid, gid)
        root = gid
        while parent[root] != root:
            parent[root] = parent[parent[root]]  # path compression
            root = parent[root]
        return root

    def _union(self, a: int, b: int) -> None:
        ra, rb = self._find(a), self._find(b)
        if ra != rb:
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            self._parent[hi] = lo                # the minimum gid becomes canonical

    def canonical(self, gid: int) -> int:
        """The common id of the cluster `gid` belongs to (itself if unmerged)."""
        return self._find(gid)

    def _associates(self, a: "Obs", b: "Obs") -> bool:
        if a.cls != b.cls:
            return False
        ca, cb = obs_cov(a.los, a.sr, a.sc), obs_cov(b.los, b.sr, b.sc)
        info = _inv((ca[0] + cb[0], ca[1] + cb[1], ca[2] + cb[2]))   # combined covariance
        if _maha2(a.e - b.e, a.n - b.n, info) > self.gate_k2:
            return False
        sa = math.hypot(a.ve, a.vn)
        sb = math.hypot(b.ve, b.vn)
        if sa > 1.0 and sb > 1.0 and math.hypot(a.ve - b.ve, a.vn - b.vn) > self.vel_gate:
            return False                         # moving clearly differently -> not one target
        return True

    def fuse(self, observations: Iterable["Obs"]) -> Dict[int, int]:
        """Associate this frame's observations and return {observed gid -> canonical}."""
        obs: List[Obs] = list(observations)
        for o in obs:
            self._find(o.gid)                    # register every gid seen
        for i in range(len(obs)):
            for j in range(i + 1, len(obs)):
                if self._associates(obs[i], obs[j]):
                    self._union(obs[i].gid, obs[j].gid)
        return {o.gid: self._find(o.gid) for o in obs}


def triangulate(gid: int, members: List["Obs"]) -> FusedTarget:
    """Information-weighted fusion of a cluster's oriented estimates -- the ML
    intersection of the observers' bearings. One member returns itself."""
    I00 = I01 = I11 = 0.0
    b0 = b1 = 0.0
    ve = vn = 0.0
    stations = set()
    for o in members:
        w = _inv(obs_cov(o.los, o.sr, o.sc))     # information = inverse covariance
        I00 += w[0]; I01 += w[1]; I11 += w[2]
        b0 += w[0] * o.e + w[1] * o.n
        b1 += w[1] * o.e + w[2] * o.n
        ve += o.ve
        vn += o.vn
        stations.add(gid_station(o.gid))
    cov = _inv((I00, I01, I11))
    e = cov[0] * b0 + cov[1] * b1
    n = cov[1] * b0 + cov[2] * b1
    sigma = math.sqrt(max(0.0, (cov[0] + cov[2]) / 2.0))
    k = len(members)
    return FusedTarget(gid, e, n, sigma, ve / k, vn / k, len(stations))


def predict(obs: "Obs", dt: float, drift_mps: float = 3.0) -> "Obs":
    """Advance an observation to a later time along its velocity, inflating the
    uncertainty for how far the target could have deviated in the meantime
    (process noise). Referencing every report to a common 'now' before gating and
    triangulation aligns reports taken at slightly different times and follows a
    moving target through mesh latency; the growing sigma keeps stale reports from
    dominating. dt <= 0 is a no-op."""
    if dt <= 0:
        return obs
    grow = drift_mps * dt
    return Obs(obs.gid, obs.e + obs.ve * dt, obs.n + obs.vn * dt,
               math.hypot(obs.sc, grow), obs.cls, los=obs.los,
               sr=math.hypot(obs.sr, grow), ve=obs.ve, vn=obs.vn)


def cluster_and_fuse(observations: Iterable["Obs"], canon: Dict[int, int]) -> List[FusedTarget]:
    """Group observations by canonical id and triangulate each cluster."""
    groups: Dict[int, List[Obs]] = {}
    for o in observations:
        groups.setdefault(canon[o.gid], []).append(o)
    return [triangulate(cgid, members) for cgid, members in groups.items()]
