"""Geometry tests for geo.py -- runnable with plain python or pytest.

    python tests/test_geo.py        # standalone (no pytest needed)
    python -m pytest tests/         # if pytest is available
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geo  # noqa: E402


def test_local_world_roundtrip():
    be = geo.Bullseye(37.9838, 23.7275)      # arbitrary reference
    for e, n in [(0.0, 0.0), (120.0, -80.0), (-500.0, 640.0)]:
        lat, lon = geo.to_world(be, e, n)
        e2, n2 = geo.to_local(be, lat, lon)
        assert abs(e - e2) < 1e-3 and abs(n - n2) < 1e-3, (e, n, e2, n2)


def test_bullseye_polar_roundtrip():
    for e, n in [(100.0, 0.0), (0.0, 100.0), (-70.0, 70.0), (30.0, -40.0)]:
        brng, rng = geo.to_bullseye(e, n)
        e2, n2 = geo.from_bullseye(brng, rng)
        assert abs(e - e2) < 1e-6 and abs(n - n2) < 1e-6, (e, n, e2, n2)


def test_make_project_consistency():
    """A seer's own view of the ghost it just created must recover the geometry
    it put in: range ~= range-to-target, rel bearing ~= camera offset."""
    be = geo.Bullseye(0.0, 0.0)
    seer = geo.Fix(0.001, 0.002)
    heading, cam_off, rng = 30.0, 5.0, 250.0
    g = geo.make_ghost(be, seer, heading, cam_off, rng, target_id=7, t=100.0)
    gv = geo.project_ghost(be, seer, heading, 66.0, g)
    assert abs(gv.rng - rng) < 1.0, gv.rng
    assert abs(gv.rel_bearing - cam_off) < 0.5, gv.rel_bearing
    assert gv.in_fov  # 5 deg is well inside a 66 deg FOV


def test_ghost_world_position_is_viewpoint_independent():
    """The ghost encodes an absolute world point; reconstructing it from the
    bullseye-relative wire values must match the seer's intended target."""
    be = geo.Bullseye(10.0, -20.0)
    seer = geo.Fix(10.01, -20.02)
    heading, cam_off, rng = 200.0, -8.0, 400.0
    g = geo.make_ghost(be, seer, heading, cam_off, rng, t=0.0)
    ge, gn = geo.from_bullseye(g.be_bearing, g.be_range)
    glat, glon = geo.to_world(be, ge, gn)
    tlat, tlon = geo.destination(seer.lat, seer.lon, (heading + cam_off) % 360.0, rng)
    assert geo.haversine(glat, glon, tlat, tlon) < 1.0


def test_out_of_fov_flags_side():
    """A ghost far to the right of boresight is out of FOV with positive bearing."""
    be = geo.Bullseye(0.0, 0.0)
    rx = geo.Fix(0.0, 0.0)
    g = geo.make_ghost(be, rx, heading=0.0, cam_offset=80.0, rng_to_target=300.0, t=0.0)
    gv = geo.project_ghost(be, rx, 0.0, 66.0, g)
    assert not gv.in_fov
    assert gv.rel_bearing > 0            # to the right
    assert gv.screen_x == 0.5           # clamped to the edge


def test_range_from_height_roundtrip():
    vfov = geo.vfov_from_hfov(66.0, 640, 480)
    real_h, frame_h, true_rng = 1.7, 480.0, 42.0
    f_px = frame_h / (2.0 * math.tan(math.radians(vfov) / 2.0))
    px_h = real_h * f_px / true_rng       # synthesise the pixel height at true_rng
    est = geo.range_from_height(px_h, frame_h, vfov, real_h)
    assert abs(est - true_rng) < 0.1, est


def test_range_from_height_degenerate():
    assert geo.range_from_height(0, 480, 50.0, 1.7) == 0.0


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"geo: {len(fns)} tests passed")


if __name__ == "__main__":
    _run()
