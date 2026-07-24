"""Mesh codec + transport tests -- runnable with plain python or pytest.

    python tests/test_mesh.py
    python -m pytest tests/
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geo  # noqa: E402
import mesh  # noqa: E402
from fusion import Obs, TrackFuser, cluster_and_fuse, make_gid  # noqa: E402
from geo import GhostTarget  # noqa: E402
from hal.mock import MockRadio, _MeshBus  # noqa: E402


def _obs(g):
    """A received/own ghost -> a bullseye-ENU observation (with its oriented axes)."""
    e, n = geo.from_bullseye(g.be_bearing, g.be_range)
    return Obs(g.id, e, n, g.sigma_m, g.cls, los=g.los_bearing, sr=g.range_sigma,
               ve=g.ve, vn=g.vn)


def test_frame_len_is_27():
    assert mesh.FRAME_LEN == 27


def test_codec_roundtrip():
    g = GhostTarget(id=513, be_bearing=123.45, be_range=1500.0, alt=-12.0,
                    cls="vehicle", source="manual", t=1_700_000_000.0, sigma_m=17.0,
                    los_bearing=88.75, range_sigma=240.0, ve=-3.4, vn=6.1)
    d = mesh.decode(mesh.encode(g))
    assert d is not None
    assert d.id == g.id
    assert abs(d.be_bearing - g.be_bearing) < 0.01       # centi-degree quantisation
    assert abs(d.be_range - g.be_range) < 1.0            # 1 m quantisation
    assert abs(d.alt - g.alt) < 1.0
    assert d.cls == "vehicle" and d.source == "manual"
    assert d.t == g.t and abs(d.sigma_m - g.sigma_m) < 1.0
    assert abs(d.los_bearing - g.los_bearing) < 0.01
    assert abs(d.range_sigma - g.range_sigma) < 1.0
    assert abs(d.ve - g.ve) < 0.1 and abs(d.vn - g.vn) < 0.1   # 0.1 m/s quantisation


def test_codec_carries_wide_composite_id():
    gid = (7 << 16) | 3                                   # 0x00070003 = 458755 > u16
    g = GhostTarget(id=gid, be_bearing=0.0, be_range=0.0, t=0.0)
    assert mesh.decode(mesh.encode(g)).id == gid


def test_codec_bearing_wraps_and_saturates():
    g = GhostTarget(id=1, be_bearing=-10.0, be_range=999999.0, alt=0.0, t=0.0)
    d = mesh.decode(mesh.encode(g))
    assert abs(d.be_bearing - 350.0) < 0.01              # -10 deg wrapped to 350
    assert d.be_range == 65535.0                          # saturated at u16 max


def test_decode_rejects_bad_frames():
    assert mesh.decode(b"") is None
    assert mesh.decode(b"\x00" * (mesh.FRAME_LEN - 1)) is None   # wrong length
    assert mesh.decode(b"\x00" * mesh.FRAME_LEN) is None         # right length, version 0
    good = mesh.encode(GhostTarget(1, 0.0, 0.0, t=0.0))
    assert mesh.decode(good) is not None


def test_unknown_class_falls_back():
    g = GhostTarget(id=1, be_bearing=0.0, be_range=0.0, cls="banana", t=0.0)
    assert mesh.decode(mesh.encode(g)).cls == "unknown"


def test_mock_radio_broadcast_not_self_heard():
    bus = _MeshBus()
    a = MockRadio("ch", bus)
    b = MockRadio("ch", bus)
    a.send(b"hello")
    assert b.recv() == [b"hello"]
    assert a.recv() == []                                 # sender never hears itself
    assert b.recv() == []                                 # recv drains the inbox


def test_mock_radio_channel_isolation():
    bus = _MeshBus()
    a = MockRadio("red", bus)
    b = MockRadio("blue", bus)
    a.send(b"x")
    assert b.recv() == []                                 # different channel


def test_mesh_broadcast_and_poll():
    bus = _MeshBus()
    peer = mesh.Mesh(MockRadio("ch", bus), self_id=2)
    unit = mesh.Mesh(MockRadio("ch", bus), self_id=1)
    peer.broadcast(GhostTarget(42, 90.0, 300.0, cls="person", t=10.0), local=False)
    live = unit.poll(now=11.0, ttl_s=30.0)
    assert len(live) == 1 and live[0].id == 42
    assert 42 in unit.roster


def test_mesh_local_broadcast_seeds_own_roster():
    bus = _MeshBus()
    unit = mesh.Mesh(MockRadio("ch", bus), self_id=1)
    unit.broadcast(GhostTarget(1001, 10.0, 50.0, source="manual", t=5.0), local=True)
    assert 1001 in unit.roster                            # visible despite no echo


def test_mesh_expires_stale_ghosts():
    bus = _MeshBus()
    unit = mesh.Mesh(MockRadio("ch", bus), self_id=1)
    unit.broadcast(GhostTarget(7, 0.0, 100.0, t=100.0), local=True)
    assert unit.poll(now=120.0, ttl_s=30.0)               # 20 s old -> alive
    assert unit.poll(now=140.0, ttl_s=30.0) == []         # 40 s old -> expired
    assert 7 not in unit.roster


def test_mesh_keeps_fresher_report():
    bus = _MeshBus()
    peer = mesh.Mesh(MockRadio("ch", bus), self_id=2)
    unit = mesh.Mesh(MockRadio("ch", bus), self_id=1)
    peer.broadcast(GhostTarget(9, 0.0, 500.0, t=50.0), local=False)   # newer first
    peer.broadcast(GhostTarget(9, 0.0, 100.0, t=20.0), local=False)   # older second
    unit.poll(now=55.0, ttl_s=100.0)
    assert unit.roster[9].be_range == 500.0              # kept the t=50 report


def test_two_units_converge_on_common_id_over_mesh():
    """Full path: two units geolocate the SAME physical target from different
    viewpoints, exchange ghosts over the mock radio, and independently fuse to
    one common canonical id -- no coordination, minimum gid wins."""
    be = geo.Bullseye(0.0, 0.0)
    tgt = geo.to_world(be, 0.0, 300.0)                       # target 300 m N of BE
    a_fix = geo.Fix(*geo.to_world(be, 0.0, -200.0), ok=True)   # unit A: S of BE
    b_fix = geo.Fix(*geo.to_world(be, -150.0, 100.0), ok=True)  # unit B: NW of BE
    gid_a, gid_b = make_gid(1, 5), make_gid(2, 3)            # A's gid < B's gid

    def ghost_from(fix, heading, gid):
        brg = geo.bearing(fix.lat, fix.lon, tgt[0], tgt[1])
        rng = geo.haversine(fix.lat, fix.lon, tgt[0], tgt[1])
        return geo.make_ghost(be, fix, heading, (brg - heading) % 360.0, rng,
                              target_id=gid, t=100.0, sigma_m=20.0)

    ga, gb = ghost_from(a_fix, 0.0, gid_a), ghost_from(b_fix, 300.0, gid_b)

    bus = _MeshBus()
    mesh_a = mesh.Mesh(MockRadio("ch", bus), self_id=1)
    mesh_b = mesh.Mesh(MockRadio("ch", bus), self_id=2)
    mesh_a.broadcast(ga, local=False)
    mesh_b.broadcast(gb, local=False)

    def canon_for(m, own):
        obs = [_obs(own)] + [_obs(g) for g in m.poll(now=101.0, ttl_s=60.0)]
        return TrackFuser().fuse(obs)

    ca, cb = canon_for(mesh_a, ga), canon_for(mesh_b, gb)
    assert ca[gid_a] == cb[gid_b] == min(gid_a, gid_b) == gid_a


def test_two_units_triangulate_to_tighter_fix_over_mesh():
    """Two units see the same target from ~90 deg apart, each with poor monocular
    range; over the mesh their crossed bearings fuse to a much tighter fix."""
    be = geo.Bullseye(0.0, 0.0)
    tgt = geo.to_world(be, 0.0, 300.0)                        # target 300 m N of BE
    a_fix = geo.Fix(*geo.to_world(be, 0.0, -200.0), ok=True)    # S -> looks N
    b_fix = geo.Fix(*geo.to_world(be, -300.0, 300.0), ok=True)  # W -> looks E
    gid_a, gid_b = make_gid(1, 5), make_gid(2, 3)

    def ghost_from(fix, gid):
        brg = geo.bearing(fix.lat, fix.lon, tgt[0], tgt[1])
        rng = geo.haversine(fix.lat, fix.lon, tgt[0], tgt[1])
        return geo.make_ghost(be, fix, brg, 0.0, rng, target_id=gid, t=100.0,
                              sigma_m=8.0, range_sigma=120.0)   # narrow cross, wide range

    ga, gb = ghost_from(a_fix, gid_a), ghost_from(b_fix, gid_b)
    bus = _MeshBus()
    ma = mesh.Mesh(MockRadio("t", bus), self_id=1)
    mb = mesh.Mesh(MockRadio("t", bus), self_id=2)
    ma.broadcast(ga, local=False)
    mb.broadcast(gb, local=False)

    obs = [_obs(ga)] + [_obs(g) for g in ma.poll(now=101.0, ttl_s=60.0)]   # unit A view
    fu = TrackFuser()
    fused = cluster_and_fuse(obs, fu.fuse(obs))
    assert len(fused) == 1
    ft = fused[0]
    assert ft.reporters == 2                                  # both units corroborate
    assert ft.sigma < 60.0                                    # << the 120 m per-report range
    assert math.hypot(ft.e - 0.0, ft.n - 300.0) < 15.0        # near the true target ENU


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"mesh: {len(fns)} tests passed")


if __name__ == "__main__":
    _run()
