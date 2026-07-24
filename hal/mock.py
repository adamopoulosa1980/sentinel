"""Desktop / Windows backend: webcam + keyboard, no GPIO.

Keyboard mapping (keys are fed from the main loop via Backend.feed_key, since
only the loop owns cv2.waitKey):

    a       toggle ARM / SAFE
    space   toggle hold-to-fire (cv2 has no key-up event, so this is a toggle)
    [ / ]   rotate the menu dial CCW / CW
    m       press the dial (open menu / select)
    , / .   swing heading left / right (simulated IMU)
    g       mark the locked target as a ghost and broadcast it over the mesh
    h       toggle the ghost HUD overlay

The mock actuator never touches hardware -- it logs state transitions and
exposes `engaged` so the UI can draw a "FIRING" indicator. GPS/IMU are
simulated; the radio is an in-process broadcast bus (see _MeshBus) so a
simulated peer in the same process can exchange ghosts with the main unit.
"""
from __future__ import annotations

import itertools
import logging
from typing import Dict, List, Set

import cv2

from geo import Fix

from .base import GPS, IMU, Backend, Camera, Dial, Display, Radio, Trigger, TriggerActuator

log = logging.getLogger("sentinel.hal.mock")

HEADING_STEP = 3.0  # degrees per ',' / '.' keypress


class MockCamera(Camera):
    def __init__(self, index: int, width: int, height: int) -> None:
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        return self.cap.read()

    def release(self) -> None:
        self.cap.release()


class _State:
    """Keyboard-driven state shared by the mock input devices."""

    def __init__(self) -> None:
        self.armed = False
        self.firing = False
        self.dial_delta = 0
        self.dial_click = False
        self.heading = 0.0            # deg true; swung by ',' / '.'
        self.commands: List[str] = []  # queued momentary operator commands


class MockTrigger(Trigger):
    def __init__(self, state: _State) -> None:
        self._s = state

    @property
    def is_pressed(self) -> bool:
        return self._s.firing


class MockActuator(TriggerActuator):
    def __init__(self, state: _State) -> None:
        self._s = state
        self._engaged = False
        self._interlock = None

    def arm(self) -> None:
        self._s.armed = True
        log.info("ACTUATOR ARMED")

    def safe(self) -> None:
        self._s.armed = False
        self._engaged = False
        log.info("ACTUATOR SAFE")

    @property
    def is_armed(self) -> bool:
        return self._s.armed

    def set_interlock(self, trigger: Trigger) -> None:
        self._interlock = trigger

    def fire(self, engage: bool) -> None:
        gate = self._interlock.is_pressed if self._interlock is not None else True
        engage = bool(engage) and self._s.armed and gate
        if engage != self._engaged:
            log.info("TRIGGER %s", "PULL" if engage else "release")
        self._engaged = engage

    @property
    def engaged(self) -> bool:
        return self._engaged

    def stop(self) -> None:
        self.safe()
        log.info("ACTUATOR STOP")


class MockDial(Dial):
    def __init__(self, state: _State) -> None:
        self._s = state

    @property
    def delta(self) -> int:
        d = self._s.dial_delta
        self._s.dial_delta = 0
        return d

    @property
    def pressed(self) -> bool:
        p = self._s.dial_click
        self._s.dial_click = False
        return p


class MockGPS(GPS):
    """A static simulated fix. Position is fixed at construction (from config)."""

    def __init__(self, lat: float, lon: float, alt: float = 0.0) -> None:
        self._fix = Fix(lat=lat, lon=lon, alt=alt, ok=True)

    def read(self) -> Fix:
        return self._fix


class MockIMU(IMU):
    """Heading read from the shared keyboard state (swung with ',' / '.')."""

    def __init__(self, state: _State, heading: float = 0.0) -> None:
        self._s = state
        self._s.heading = heading % 360.0

    def read(self) -> float:
        return self._s.heading


class _MeshBus:
    """A process-local broadcast medium shared by every MockRadio on a channel.

    send() fans a payload out to the inbox of every *other* radio on the same
    channel (a unit does not hear its own transmission), modelling a shared RF
    broadcast. This lets a simulated peer and the main unit -- both in one
    process -- exchange ghosts without any real networking.
    """

    def __init__(self) -> None:
        self._channels: Dict[str, Set["MockRadio"]] = {}

    def join(self, channel: str, radio: "MockRadio") -> None:
        self._channels.setdefault(channel, set()).add(radio)

    def leave(self, channel: str, radio: "MockRadio") -> None:
        peers = self._channels.get(channel)
        if peers:
            peers.discard(radio)

    def send(self, channel: str, sender: "MockRadio", payload: bytes) -> None:
        for radio in self._channels.get(channel, ()):  # everyone but the sender
            if radio is not sender:
                radio._inbox.append(payload)


_BUS = _MeshBus()  # module-level: all mock radios in this process share it
_STATION_IDS = itertools.count(1)


class MockRadio(Radio):
    def __init__(self, channel: str, bus: _MeshBus = _BUS) -> None:
        self.channel = channel
        self.station = next(_STATION_IDS)
        self._bus = bus
        self._inbox: List[bytes] = []
        self._bus.join(channel, self)

    def send(self, payload: bytes) -> None:
        self._bus.send(self.channel, self, bytes(payload))

    def recv(self) -> List[bytes]:
        msgs, self._inbox = self._inbox, []
        return msgs

    def close(self) -> None:
        self._bus.leave(self.channel, self)


class MockDisplay(Display):
    def __init__(self, title: str, fullscreen: bool = False) -> None:
        self.title = title
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(self, frame) -> int:
        cv2.imshow(self.title, frame)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        cv2.destroyWindow(self.title)


class MockBackend(Backend):
    name = "mock"

    def __init__(self) -> None:
        self._state = _State()

    def camera(self, index: int, width: int, height: int) -> Camera:
        return MockCamera(index, width, height)

    def trigger(self, pin: int) -> Trigger:
        return MockTrigger(self._state)

    def actuator(self, pin: int) -> TriggerActuator:
        return MockActuator(self._state)

    def dial(self, clk: int, dt: int, sw: int) -> Dial:
        return MockDial(self._state)

    def display(self, title: str = "Sentinel", fullscreen: bool = False) -> Display:
        return MockDisplay(title, fullscreen)

    def gps(self, lat: float = 0.0, lon: float = 0.0, alt: float = 0.0) -> GPS:
        return MockGPS(lat, lon, alt)

    def imu(self, heading: float = 0.0) -> IMU:
        return MockIMU(self._state, heading)

    def radio(self, channel: str = "sentinel") -> Radio:
        return MockRadio(channel)

    def feed_key(self, key: int) -> None:
        if key is None or key in (-1, 255):
            return
        k = key & 0xFF
        if k in (ord("a"), ord("A")):
            self._state.armed = not self._state.armed
            log.info("ARM toggled -> %s", "ARMED" if self._state.armed else "SAFE")
        elif k == 32:  # space
            self._state.firing = not self._state.firing
        elif k == ord("["):
            self._state.dial_delta -= 1
        elif k == ord("]"):
            self._state.dial_delta += 1
        elif k in (ord("m"), ord("M")):
            self._state.dial_click = True
        elif k == ord(","):
            self._state.heading = (self._state.heading - HEADING_STEP) % 360.0
        elif k == ord("."):
            self._state.heading = (self._state.heading + HEADING_STEP) % 360.0
        elif k in (ord("g"), ord("G")):
            self._state.commands.append("mark_ghost")
        elif k in (ord("h"), ord("H")):
            self._state.commands.append("toggle_ghosts")

    def drain_commands(self) -> List[str]:
        cmds, self._state.commands = self._state.commands, []
        return cmds
