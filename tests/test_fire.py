"""Fire-control safety tests -- runnable with plain python or pytest.

    python tests/test_fire.py
    python -m pytest tests/

Guards the doctrine: the trigger engages ONLY on a locally seen, locked, aligned
target. Mesh ghosts are situational awareness only and can never cause a shot --
there is no blind-engagement path. FireControl takes no ghost input at all, so
this pins the invariant structurally.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hal.mock import MockBackend  # noqa: E402
from main import Config, FireControl  # noqa: E402


def _rig(armed=True, pressing=True):
    hw = MockBackend()
    trigger = hw.trigger(0)
    actuator = hw.actuator(0)
    actuator.set_interlock(trigger)
    if armed:
        actuator.arm()
    if pressing:
        hw.feed_key(ord(" "))                 # operator trigger down
    return FireControl(Config(), actuator, trigger)


def _box_on(aim):
    ax, ay = aim
    return (ax - 20, ay - 40, ax + 20, ay + 40, 0.9, 0, 1)   # target straddling aim


def test_ghost_only_never_fires():
    """Armed + operator pressing, but NO local target (only ghost SA) -> no shot."""
    fc = _rig(armed=True, pressing=True)
    st = fc.update(target=None, aim=(320, 240))
    assert st["aligned"] is False and st["engaged"] is False


def test_misaligned_local_target_never_fires():
    fc = _rig(armed=True, pressing=True)
    far = (10, 10, 30, 90, 0.9, 0, 1)          # target nowhere near the aim point
    st = fc.update(target=far, aim=(320, 240))
    assert st["engaged"] is False


def test_safe_blocks_fire_even_when_aligned():
    fc = _rig(armed=False, pressing=True)       # SAFE
    st = fc.update(target=_box_on((320, 240)), aim=(320, 240))
    assert st["armed"] is False and st["engaged"] is False


def test_no_operator_never_fires():
    fc = _rig(armed=True, pressing=False)        # not pressing
    st = fc.update(target=_box_on((320, 240)), aim=(320, 240))
    assert st["operator"] is False and st["engaged"] is False


def test_fires_only_when_all_gates_true():
    """Positive control: armed AND operator AND aligned local target -> engaged."""
    fc = _rig(armed=True, pressing=True)
    st = fc.update(target=_box_on((320, 240)), aim=(320, 240))
    assert st["armed"] and st["operator"] and st["aligned"] and st["engaged"]


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"fire: {len(fns)} tests passed")


if __name__ == "__main__":
    _run()
