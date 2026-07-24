"""Track-fusion tests -- runnable with plain python or pytest.

    python tests/test_fusion.py
    python -m pytest tests/

Proves the "common global id" mechanism: two units that see the same target
converge on one canonical id (the minimum gid of the merged cluster), with no
coordination, and the identity stays merged as the target moves.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math  # noqa: E402

from fusion import (Obs, TrackFuser, gid_label, gid_seq, gid_station,  # noqa: E402
                    make_gid, predict, triangulate)


def test_gid_compose_decompose():
    gid = make_gid(station=2, seq=7)
    assert gid_station(gid) == 2 and gid_seq(gid) == 7
    assert gid_label(gid) == "G2.7"
    assert gid > 0xFFFF                                   # needs the u32 wire field


def test_same_point_merges_to_min_gid():
    f = TrackFuser(gate_k=3.0)
    a = make_gid(1, 5)                                    # station 1
    b = make_gid(2, 3)                                    # station 2 -> larger gid
    canon = f.fuse([Obs(a, 0.0, 0.0, 15.0, "person"),
                    Obs(b, 3.0, -4.0, 15.0, "person")])   # 5 m apart, well within gate
    assert canon[a] == canon[b] == min(a, b) == a         # canonical is the minimum


def test_two_units_converge_independently():
    """Unit A and unit B each run their own fuser over both observations; they
    must arrive at the same canonical id with no communication between fusers."""
    a = make_gid(1, 5)
    b = make_gid(2, 3)
    obs = [Obs(a, 100.0, 200.0, 12.0, "person"),
           Obs(b, 101.0, 199.0, 12.0, "person")]
    fa, fb = TrackFuser(), TrackFuser()
    ca = fa.fuse(obs)
    cb = fb.fuse(list(reversed(obs)))                     # order must not matter
    assert ca[a] == cb[a] == ca[b] == cb[b] == a


def test_far_apart_stay_distinct():
    f = TrackFuser(gate_k=3.0)
    a, b = make_gid(1, 1), make_gid(2, 1)
    canon = f.fuse([Obs(a, 0.0, 0.0, 15.0, "person"),
                    Obs(b, 200.0, 0.0, 15.0, "person")])  # 200 m >> ~64 m gate
    assert canon[a] == a and canon[b] == b                # not merged


def test_class_mismatch_blocks_merge():
    f = TrackFuser(gate_k=3.0)
    a, b = make_gid(1, 1), make_gid(2, 1)
    canon = f.fuse([Obs(a, 0.0, 0.0, 15.0, "person"),
                    Obs(b, 0.0, 0.0, 15.0, "vehicle")])   # same spot, different class
    assert canon[a] == a and canon[b] == b


def test_transitive_single_linkage():
    """A~B and B~C (chained within gate) collapse the whole chain to one id."""
    f = TrackFuser(gate_k=3.0)
    a, b, c = make_gid(3, 1), make_gid(1, 9), make_gid(2, 4)
    canon = f.fuse([Obs(a, 0.0, 0.0, 10.0, "person"),
                    Obs(b, 40.0, 0.0, 10.0, "person"),    # ~within gate of a and c
                    Obs(c, 80.0, 0.0, 10.0, "person")])
    assert canon[a] == canon[b] == canon[c] == min(a, b, c) == b


def test_merge_persists_across_frames():
    """Once merged, the common id survives a later frame where only one of the
    tracks is present (stable identity as the target moves / is briefly unseen)."""
    f = TrackFuser(gate_k=3.0)
    a, b = make_gid(1, 2), make_gid(2, 2)
    f.fuse([Obs(a, 0.0, 0.0, 12.0, "person"), Obs(b, 5.0, 0.0, 12.0, "person")])
    later = f.fuse([Obs(a, 300.0, 300.0, 12.0, "person")])  # b absent this frame
    assert later[a] == min(a, b) == a
    assert f.canonical(b) == a                             # alias still holds


def test_anisotropy_associates_range_disagreement():
    """Two units viewing along the same LOS but disagreeing on RANGE still merge:
    the wide along-LOS sigma covers the gap that an isotropic gate would reject."""
    f = TrackFuser(gate_k=3.0)
    a, b = make_gid(1, 1), make_gid(2, 1)
    # both look north (los=0); points differ 40 m along the range axis, sr=100
    canon = f.fuse([Obs(a, 0.0, 280.0, 10.0, "person", los=0.0, sr=100.0),
                    Obs(b, 0.0, 320.0, 10.0, "person", los=0.0, sr=100.0)])
    assert canon[a] == canon[b] == a          # merged despite 40 m range disagreement


def test_velocity_gate_blocks_and_allows():
    same_pt = dict(sc=10.0, cls="person", los=0.0, sr=60.0)
    a, b = make_gid(1, 1), make_gid(2, 1)
    # same spot, opposite motion -> not one target
    blocked = TrackFuser().fuse([Obs(a, 0.0, 0.0, ve=10.0, **same_pt),
                                 Obs(b, 0.0, 0.0, ve=-10.0, **same_pt)])
    assert blocked[a] == a and blocked[b] == b
    # same spot, same motion -> merge
    merged = TrackFuser().fuse([Obs(a, 0.0, 0.0, ve=10.0, **same_pt),
                                Obs(b, 0.0, 0.0, ve=10.0, **same_pt)])
    assert merged[a] == merged[b] == a


def test_triangulation_tightens_estimate():
    """Two crossed bearings (90 deg apart), each with poor range (sr=100) but good
    cross-track (sc=8), fuse to a far tighter estimate than either alone."""
    tgt = (0.0, 300.0)
    a = Obs(make_gid(1, 1), tgt[0], tgt[1], 8.0, "person", los=0.0, sr=100.0)   # from S
    b = Obs(make_gid(2, 1), tgt[0], tgt[1], 8.0, "person", los=90.0, sr=100.0)  # from W
    fused = triangulate(a.gid, [a, b])
    assert fused.reporters == 2
    assert math.hypot(fused.e - tgt[0], fused.n - tgt[1]) < 1.0    # recovers the point
    assert fused.sigma < 20.0                                      # << the 100 m range sigma


def test_triangulation_single_reporter_is_identity():
    a = Obs(make_gid(1, 1), 10.0, 20.0, 8.0, "person", los=30.0, sr=100.0)
    fused = triangulate(a.gid, [a])
    assert fused.reporters == 1
    assert abs(fused.e - 10.0) < 1e-6 and abs(fused.n - 20.0) < 1e-6


def test_canonical_rebroadcast_relay_convergence():
    """A and B see one target; B adopts the canonical (min) id and re-broadcasts
    under it. Unit C, hearing only B's re-broadcast plus its own view, converges to
    A's id without ever hearing A directly."""
    gid_a, gid_b, gid_c = make_gid(1, 1), make_gid(2, 1), make_gid(3, 1)

    def obs(gid, los):
        return Obs(gid, 0.0, 300.0, 10.0, "person", los=los, sr=80.0)

    fb = TrackFuser()
    fb.fuse([obs(gid_a, 0.0), obs(gid_b, 90.0)])
    publish_id = fb.canonical(gid_b)              # B publishes under this
    assert publish_id == gid_a

    fc = TrackFuser()
    cc = fc.fuse([obs(gid_c, 180.0), obs(publish_id, 90.0)])
    assert cc[gid_c] == gid_a                      # relayed convergence, never heard A


def test_predict_advances_position_and_grows_sigma():
    o = Obs(make_gid(1, 1), 0.0, 0.0, 8.0, "person", los=0.0, sr=40.0, ve=10.0, vn=-2.0)
    p = predict(o, dt=3.0, drift_mps=3.0)
    assert abs(p.e - 30.0) < 1e-6 and abs(p.n - (-6.0)) < 1e-6   # advanced by v*dt
    assert p.sc > o.sc and p.sr > o.sr                          # uncertainty inflated
    assert p.gid == o.gid and p.ve == o.ve                      # identity/velocity kept


def test_predict_zero_dt_is_noop():
    o = Obs(make_gid(1, 1), 5.0, 7.0, 8.0, "person", ve=10.0)
    assert predict(o, 0.0) is o and predict(o, -1.0) is o


def test_prediction_aligns_a_moving_target():
    """Two reports of one eastbound target taken 4 s apart are 60 m apart in raw
    position (would not associate); predicting both to 'now' aligns them -> merge."""
    a = Obs(make_gid(1, 1), 0.0, 300.0, 8.0, "person", los=0.0, sr=100.0, ve=15.0, vn=0.0)
    b = Obs(make_gid(2, 1), 60.0, 300.0, 8.0, "person", los=0.0, sr=100.0, ve=15.0, vn=0.0)
    raw = TrackFuser().fuse([a, b])                             # 60 m apart across LOS
    assert raw[a.gid] != raw[b.gid]                            # not associated raw
    pa = predict(a, dt=4.0)                                    # a is 4 s older
    merged = TrackFuser().fuse([pa, b])                        # both now at ~(60, 300)
    assert merged[pa.gid] == merged[b.gid]


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"fusion: {len(fns)} tests passed")


if __name__ == "__main__":
    _run()
