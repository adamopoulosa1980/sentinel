"""Constant-velocity Kalman tracker tests -- runnable with plain python or pytest.

    python tests/test_tracker.py
    python -m pytest tests/
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fusion import course  # noqa: E402
from tracker import TargetTracker  # noqa: E402


def test_converges_to_true_velocity():
    """Feed exact constant-velocity motion (5 m/s east); the filter's velocity
    estimate converges to it, and the course reads ~East (090)."""
    dt = 0.1
    tr = TargetTracker(0.0, 300.0, t0=0.0)
    t = 0.0
    for k in range(1, 40):
        t = k * dt
        tr.update(5.0 * t, 300.0, t, los_deg=0.0, sr=100.0, sc=8.0)
    ve, vn = tr.velocity
    assert abs(ve - 5.0) < 0.7 and abs(vn) < 0.7          # ~ (5, 0) m/s
    assert abs(course(ve, vn) - 90.0) < 5.0               # heading East


def test_starts_at_rest():
    tr = TargetTracker(10.0, 20.0, t0=0.0)
    assert tr.velocity == (0.0, 0.0)
    assert tr.position == (10.0, 20.0)


def test_trusts_bearing_over_range():
    """A pure range-axis jump (along LOS, huge sr) barely moves the estimate,
    while the same-size cross-track jump (small sc) is followed closely."""
    los = 0.0                                             # LOS north -> range axis = north
    tr_r = TargetTracker(0.0, 0.0, t0=0.0)
    tr_r.update(0.0, 50.0, 0.1, los_deg=los, sr=200.0, sc=5.0)   # 50 m along range
    tr_c = TargetTracker(0.0, 0.0, t0=0.0)
    tr_c.update(50.0, 0.0, 0.1, los_deg=los, sr=200.0, sc=5.0)   # 50 m across range
    assert abs(tr_r.position[1]) < abs(tr_c.position[0])          # range jump trusted less


def test_course_is_none_at_rest():
    assert course(0.0, 0.0) is None
    assert abs(course(0.0, 3.0) - 0.0) < 1e-6             # due North
    assert abs(course(3.0, 0.0) - 90.0) < 1e-6           # due East


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"tracker: {len(fns)} tests passed")


if __name__ == "__main__":
    _run()
