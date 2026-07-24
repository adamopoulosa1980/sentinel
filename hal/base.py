"""Hardware abstraction layer for Sentinel.

Two concrete backends implement these interfaces:
  - MockBackend (mock.py): desktop / Windows dev -- webcam + keyboard, no GPIO.
  - PiBackend   (pi.py):    Raspberry Pi -- gpiozero + CSI/USB camera.

Application code depends only on these interfaces, so the same main loop runs
unchanged on a laptop and on the Pi.

Safety note: the airsoft trigger is modelled as a TriggerActuator with an
explicit SAFE / ARMED state. The servo may only move toward the 'fire'
position while ARMED; in SAFE it is held at rest. This mirrors a physical
safety on the replica and keeps a human in the loop.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:  # pure-math module, imported only for type hints
    from geo import Fix


class Camera(ABC):
    """Video source. Frames are BGR numpy arrays, as returned by OpenCV."""

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[object]]:
        """Grab a frame. Returns (ok, frame_bgr) -- frame is None when ok is False."""

    @abstractmethod
    def release(self) -> None:
        ...


class Trigger(ABC):
    """Operator fire input -- a physical button on the Pi, a key on desktop."""

    @property
    @abstractmethod
    def is_pressed(self) -> bool:
        ...


class TriggerActuator(ABC):
    """Drives the airsoft rifle's trigger via a servo.

    Safety is structural: fire(True) only moves the servo while ARMED. In SAFE
    state fire() is a no-op and the servo is held at the rest (released)
    position. stop() forces SAFE and is the fail-safe used on shutdown, frame
    loss, or target loss.
    """

    @abstractmethod
    def arm(self) -> None:
        ...

    @abstractmethod
    def safe(self) -> None:
        ...

    @property
    @abstractmethod
    def is_armed(self) -> bool:
        ...

    @abstractmethod
    def fire(self, engage: bool) -> None:
        """Pull the trigger when engage is True (only if ARMED); release otherwise."""

    @property
    @abstractmethod
    def engaged(self) -> bool:
        """True while the trigger is currently being pulled."""

    @abstractmethod
    def set_interlock(self, trigger: "Trigger") -> None:
        """Wire the operator trigger as a structural interlock.

        Once set, fire(True) engages only while ARMED *and* the interlock
        (the operator's physical trigger) is pressed -- so a bug in higher
        level logic can never move the servo without the human in the loop.
        """

    @abstractmethod
    def stop(self) -> None:
        """Force SAFE + release. Fail-safe / shutdown."""


class Dial(ABC):
    """Rotary-encoder menu input (knob rotation + push button)."""

    @property
    @abstractmethod
    def delta(self) -> int:
        """Net rotation steps since last read (positive = CW). Reading resets it."""

    @property
    @abstractmethod
    def pressed(self) -> bool:
        """True once per button click (edge). Reading resets it."""


class Display(ABC):
    """Presentation surface -- a window on desktop, fullscreen on the Pi."""

    @abstractmethod
    def show(self, frame) -> int:
        """Present a frame. Returns a key code (& 0xFF), or 255 if none."""

    @abstractmethod
    def close(self) -> None:
        ...


class GPS(ABC):
    """Own-position source -- a GNSS receiver on the Pi, a simulated fix on desktop.

    Positions are shared only as bullseye-relative bearing/range (see geo.py), so
    the absolute fix never leaves the unit; it is used locally to project shared
    ghosts into this unit's own first-person view.
    """

    @abstractmethod
    def read(self) -> "Fix":
        """Latest fix. `Fix.ok` is False until the receiver has a position lock."""


class IMU(ABC):
    """Heading source -- a magnetometer/AHRS on the Pi, a key-driven value on desktop.

    Heading is the direction the rifle boresight points, degrees clockwise from
    true North (0=N, 90=E). Needed to place ghosts left/right in the scope.
    """

    @abstractmethod
    def read(self) -> float:
        """Current heading, degrees true [0, 360)."""


class Radio(ABC):
    """Mesh datalink -- LoRa on the Pi, an in-process bus on desktop.

    A broadcast medium: send() transmits one framed payload to every other unit
    on the same channel; recv() drains payloads received since the last call. The
    radio moves opaque bytes only -- ghost (de)serialisation lives in mesh.py.
    """

    @abstractmethod
    def send(self, payload: bytes) -> None:
        ...

    @abstractmethod
    def recv(self) -> List[bytes]:
        """Return (and consume) payloads received since the last call. Never blocks."""

    def close(self) -> None:
        """Release the datalink. Default no-op."""
        return None


class Backend(ABC):
    """Factory for platform-specific hardware objects."""

    name: str = "base"

    @abstractmethod
    def camera(self, index: int, width: int, height: int) -> Camera:
        ...

    @abstractmethod
    def trigger(self, pin: int) -> Trigger:
        ...

    @abstractmethod
    def actuator(self, pin: int) -> TriggerActuator:
        ...

    @abstractmethod
    def dial(self, clk: int, dt: int, sw: int) -> Dial:
        ...

    @abstractmethod
    def display(self, title: str = "Sentinel", fullscreen: bool = False) -> Display:
        ...

    @abstractmethod
    def gps(self, lat: float = 0.0, lon: float = 0.0, alt: float = 0.0) -> GPS:
        """GNSS source. Mock uses (lat, lon, alt) as its simulated fix; Pi ignores them."""

    @abstractmethod
    def imu(self, heading: float = 0.0) -> IMU:
        """Heading source. Mock seeds the initial heading; Pi reads real hardware."""

    @abstractmethod
    def radio(self, channel: str = "sentinel") -> Radio:
        """Mesh datalink on the given logical channel."""

    def feed_key(self, key: int) -> None:
        """Desktop backends consume keyboard events (from cv2.waitKey) here.

        No-op on the Pi, where inputs come from real GPIO.
        """
        return None

    def drain_commands(self) -> List[str]:
        """Return (and clear) discrete operator commands since the last call.

        A backend-agnostic channel for momentary actions (e.g. 'mark_ghost',
        'toggle_ghosts'). Desktop maps them from keys; the Pi would map them from
        buttons. Default: none.
        """
        return []
