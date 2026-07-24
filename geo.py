"""Geospatial helpers for shared ("ghost") targets, referenced to a **bullseye**.

A ghost target is geolocated once by whoever can see it (a teammate, a drone, or
a manual mark) and shared over the mesh so every receiver can project it into its
own first-person view regardless of viewpoint — even with no line of sight
(e.g. behind cover).

All position information is exchanged **relative to a common bullseye point** as
`(bearing, range)` — compact for LoRa, a shared frame everyone understands, and
it never reveals absolute coordinates to an interceptor. Internally we work in a
local ENU tangent plane (east/north metres) centred on the bullseye; only the
bullseye itself is an absolute lat/lon, agreed by all units.

Conventions:
  * lat/lon in degrees (WGS84); east/north/range/altitude in metres;
  * bearings are degrees clockwise from true North (0=N, 90=E, 180=S, 270=W).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

EARTH_R = 6_371_000.0  # mean Earth radius, metres


# --------------------------- lat/lon primitives -------------------------

def haversine(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance between two lat/lon points, metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(a)))


def bearing(lat1, lon1, lat2, lon2) -> float:
    """Initial true bearing from point 1 to point 2, degrees [0, 360)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def destination(lat, lon, brng, dist) -> tuple:
    """Point reached from (lat, lon) going `dist` m along true bearing `brng`."""
    p1, l1 = math.radians(lat), math.radians(lon)
    t, d = math.radians(brng), dist / EARTH_R
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(t))
    l2 = l1 + math.atan2(math.sin(t) * math.sin(d) * math.cos(p1),
                         math.cos(d) - math.sin(p1) * math.sin(p2))
    return (math.degrees(p2), (math.degrees(l2) + 540.0) % 360.0 - 180.0)


def relative_bearing(heading, brng) -> float:
    """Bearing of `brng` relative to `heading`, signed (-180, 180]; + = right."""
    return (brng - heading + 540.0) % 360.0 - 180.0


def pixel_to_bearing_offset(px_x, frame_w, hfov_deg) -> float:
    """Horizontal angular offset (deg) of a pixel column from the frame centre."""
    return (px_x - frame_w / 2.0) / frame_w * hfov_deg


def vfov_from_hfov(hfov_deg, frame_w, frame_h) -> float:
    """Vertical FOV (deg) implied by the horizontal FOV and the frame aspect."""
    hf = math.radians(hfov_deg)
    vf = 2.0 * math.atan(math.tan(hf / 2.0) * (frame_h / frame_w))
    return math.degrees(vf)


def sigma_for(range_m, heading_sigma_deg=3.0, base_m=5.0) -> float:
    """Cross-track 1-sigma (m): perpendicular to the line of sight.

    The base GPS error is grown by the lateral smear a heading (compass) error
    causes at range -- a few degrees of magnetometer error is metres of sideways
    spread far downrange. This is the *narrow* axis of the error ellipse; the
    range axis (`range_uncertainty`) is much wider.
    """
    cross = math.radians(heading_sigma_deg) * range_m
    return math.hypot(base_m, cross)


def range_uncertainty(range_m, frac=0.3, base_m=5.0) -> float:
    """Along-LOS (range) 1-sigma (m) for a monocular range estimate.

    Large and growing with range: one camera judges depth poorly, so this is the
    *wide* axis of the error ellipse. Intersecting two observers' narrow
    cross-track axes (triangulation) is what tightens it.
    """
    return max(base_m, frac * range_m)


def range_from_height(px_height, frame_h, vfov_deg, real_height_m) -> float:
    """Estimate range (m) to an object of known real height from its pixel height.

    Pinhole model: focal length in pixels f = frame_h / (2 tan(vfov/2)), then
    range = real_height * f / px_height. This is only a rough monocular estimate
    (it assumes the object's full height is in view and upright), good enough to
    seed a shared ghost that receivers then refine with their own geometry.
    """
    if px_height <= 0:
        return 0.0
    f_px = frame_h / (2.0 * math.tan(math.radians(vfov_deg) / 2.0))
    return real_height_m * f_px / px_height


# ------------------------------ data types ------------------------------

@dataclass
class Bullseye:
    """The shared reference point. Absolute lat/lon, agreed by all units."""
    lat: float
    lon: float
    name: str = "BULLSEYE"


@dataclass
class Fix:
    """A local GPS fix (absolute), converted to bullseye-relative before sharing."""
    lat: float
    lon: float
    alt: float = 0.0
    ok: bool = True


@dataclass
class GhostTarget:
    """A shared target, expressed relative to the bullseye (the wire format).

    Uncertainty is anisotropic: `sigma_m` is the cross-track spread (perpendicular
    to the observer's line of sight, from heading + GPS error) and `range_sigma`
    the along-LOS spread (large -- a single camera judges range poorly). Sharing
    the `los_bearing` lets receivers reconstruct each report's oriented error
    ellipse and *triangulate* -- intersect several observers' bearings for a far
    tighter fix than any one monocular estimate.
    """
    id: int
    be_bearing: float        # deg from bullseye
    be_range: float          # metres from bullseye
    alt: float = 0.0
    cls: str = "person"
    source: str = "peer"     # 'peer' | 'drone' | 'manual'
    t: float = 0.0           # epoch seconds when generated (freshness)
    sigma_m: float = 10.0    # cross-track (perpendicular to LOS) 1-sigma, metres
    los_bearing: float = 0.0  # absolute observer->target bearing (range-uncertainty axis)
    range_sigma: float = 50.0  # along-LOS (range) 1-sigma, metres
    ve: float = 0.0          # velocity east, m/s
    vn: float = 0.0          # velocity north, m/s

    def call(self) -> str:
        """The spoken/tactical form, e.g. 'BULLSEYE 045/300'."""
        return f"BULLSEYE {round(self.be_bearing):03d}/{round(self.be_range)}"


@dataclass
class GhostView:
    """A ghost projected into a receiver's first-person view."""
    rng: float               # metres from the receiver
    abs_bearing: float       # deg true
    rel_bearing: float       # deg, signed vs receiver heading (+ = right)
    in_fov: bool
    screen_x: float          # normalized [-0.5, 0.5] across the FOV (clamped)


# --------------------------- bullseye <-> ENU ---------------------------

def to_local(be: Bullseye, lat, lon) -> tuple:
    """Absolute lat/lon -> local (east, north) metres from the bullseye."""
    e = math.radians(lon - be.lon) * math.cos(math.radians(be.lat)) * EARTH_R
    n = math.radians(lat - be.lat) * EARTH_R
    return e, n


def to_world(be: Bullseye, e, n) -> tuple:
    """Local (east, north) metres from the bullseye -> absolute lat/lon."""
    lat = be.lat + math.degrees(n / EARTH_R)
    lon = be.lon + math.degrees(e / (EARTH_R * math.cos(math.radians(be.lat))))
    return lat, lon


def to_bullseye(e, n) -> tuple:
    """Local (east, north) -> bullseye polar (bearing deg, range m). Wire format."""
    return (math.degrees(math.atan2(e, n)) + 360.0) % 360.0, math.hypot(e, n)


def from_bullseye(brng, rng) -> tuple:
    """Bullseye polar (bearing, range) -> local (east, north) metres."""
    t = math.radians(brng)
    return rng * math.sin(t), rng * math.cos(t)


# ------------------------------- pipeline -------------------------------

def make_ghost(be: Bullseye, seer: Fix, heading, cam_offset, rng_to_target,
               target_id=0, cls="person", source="peer", t=0.0, sigma_m=None,
               range_sigma=None, ve=0.0, vn=0.0) -> GhostTarget:
    """Seer/originator side: geolocate a thing seen `cam_offset` deg off the
    seer's boresight at `rng_to_target` m, and express it relative to the bullseye.
    Records the LOS bearing and both uncertainty axes so receivers can triangulate.
    """
    los = (heading + cam_offset) % 360.0
    tlat, tlon = destination(seer.lat, seer.lon, los, rng_to_target)
    e, n = to_local(be, tlat, tlon)
    brng, rng = to_bullseye(e, n)
    if sigma_m is None:
        sigma_m = sigma_for(rng_to_target)
    if range_sigma is None:
        range_sigma = range_uncertainty(rng_to_target)
    return GhostTarget(target_id, brng, rng, cls=cls, source=source, t=t,
                       sigma_m=sigma_m, los_bearing=los, range_sigma=range_sigma,
                       ve=ve, vn=vn)


def project_point(be: Bullseye, receiver: Fix, heading, hfov_deg, e, n) -> GhostView:
    """Project a bullseye-ENU point (e, n) into the receiver's first-person view.
    Pure geometry from GPS + heading -- works with no line of sight."""
    re, rn = to_local(be, receiver.lat, receiver.lon)          # receiver ENU
    de, dn = e - re, n - rn
    rng = math.hypot(de, dn)
    ab = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
    rb = relative_bearing(heading, ab)
    in_fov = abs(rb) <= hfov_deg / 2.0
    sx = max(-0.5, min(0.5, rb / hfov_deg))
    return GhostView(rng, ab, rb, in_fov, sx)


def project_ghost(be: Bullseye, receiver: Fix, heading, hfov_deg,
                  ghost: GhostTarget) -> GhostView:
    """Receiver side: project a bullseye-relative ghost into the receiver's view."""
    ge, gn = from_bullseye(ghost.be_bearing, ghost.be_range)
    return project_point(be, receiver, heading, hfov_deg, ge, gn)
