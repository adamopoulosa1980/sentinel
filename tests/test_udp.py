"""UDP multicast radio smoke -- runnable with plain python or pytest.

    python tests/test_udp.py
    python -m pytest tests/

Best-effort: if the environment blocks multicast bind/join (locked-down CI), the
test SKIPs rather than failing. The wire codec itself is covered in test_mesh.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hal.udp import UdpRadio, port_for  # noqa: E402


def _drain(radio, want, tries=40, gap=0.02):
    for _ in range(tries):
        got = radio.recv()
        if want in got:
            return True
        time.sleep(gap)
    return False


def test_port_is_deterministic_per_channel():
    assert port_for("sentinel") == port_for("sentinel")
    assert port_for("red") != port_for("blue")            # (overwhelmingly likely)


def test_udp_multicast_delivery_and_self_exclusion():
    try:
        a = UdpRadio("test-chan-udp")
        b = UdpRadio("test-chan-udp")
    except OSError as e:
        print(f"  SKIP  multicast unavailable here ({e})")
        return
    try:
        a.send(b"ghost-frame-xyz")
        assert _drain(b, b"ghost-frame-xyz"), "peer never received the datagram"
        assert a.recv() == []                             # sender drops its own echo
    finally:
        a.close()
        b.close()


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"udp: {len(fns)} tests passed")


if __name__ == "__main__":
    _run()
