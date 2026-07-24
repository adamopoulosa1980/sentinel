"""Raspberry Pi backend: gpiozero for I/O, OpenCV for the camera.

gpiozero is imported lazily inside each device so this module imports cleanly
on a desktop that has no gpiozero installed (the mock backend is used there).

Servo geometry is expressed as gpiozero Servo.value in [-1, 1]; tune
SERVO_REST / SERVO_FIRE to the physical trigger linkage of your replica.
"""
from __future__ import annotations

import logging
from typing import List

from geo import Fix

from .base import GPS, IMU, Backend, Camera, Dial, Display, Radio, Trigger, TriggerActuator

log = logging.getLogger("sentinel.hal.pi")

SERVO_REST = -1.0  # trigger released
SERVO_FIRE = 0.4   # trigger pulled -- calibrate per mechanism


class PiCamera(Camera):
    def __init__(self, index: int, width: int, height: int) -> None:
        import cv2

        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        return self.cap.read()

    def release(self) -> None:
        self.cap.release()


class PiTrigger(Trigger):
    def __init__(self, pin: int) -> None:
        from gpiozero import Button

        self._btn = Button(pin)

    @property
    def is_pressed(self) -> bool:
        return self._btn.is_pressed


class PiActuator(TriggerActuator):
    def __init__(self, pin: int) -> None:
        from gpiozero import Servo

        self._servo = Servo(pin)
        self._armed = False
        self._engaged = False
        self._interlock = None
        self._servo.value = SERVO_REST

    def arm(self) -> None:
        self._armed = True
        log.info("ACTUATOR ARMED")

    def safe(self) -> None:
        self._armed = False
        self._engaged = False
        self._servo.value = SERVO_REST
        log.info("ACTUATOR SAFE")

    @property
    def is_armed(self) -> bool:
        return self._armed

    def set_interlock(self, trigger: Trigger) -> None:
        self._interlock = trigger

    def fire(self, engage: bool) -> None:
        gate = self._interlock.is_pressed if self._interlock is not None else True
        engage = bool(engage) and self._armed and gate
        self._servo.value = SERVO_FIRE if engage else SERVO_REST
        self._engaged = engage

    @property
    def engaged(self) -> bool:
        return self._engaged

    def stop(self) -> None:
        self.safe()
        try:
            self._servo.detach()
        except Exception:  # noqa: BLE001 - best-effort on shutdown
            pass


class PiDial(Dial):
    def __init__(self, clk: int, dt: int, sw: int) -> None:
        from gpiozero import Button, RotaryEncoder

        self._enc = RotaryEncoder(clk, dt, max_steps=0)
        self._btn = Button(sw)
        self._last = 0
        self._click = False
        self._btn.when_pressed = self._on_press

    def _on_press(self) -> None:
        self._click = True

    @property
    def delta(self) -> int:
        steps = self._enc.steps
        d = steps - self._last
        self._last = steps
        return d

    @property
    def pressed(self) -> bool:
        p = self._click
        self._click = False
        return p


class PiGPS(GPS):
    """GNSS receiver. Stub until the sensor is wired.

    TODO: read NMEA from the u-blox/serial GPS (pyserial + pynmea2) or query
    gpsd, and return a locked Fix. Until then this reports "no fix", which the
    app treats as "ghost projection unavailable" -- it never fires; it just can't
    place shared ghosts without own position.
    """

    def __init__(self, lat: float = 0.0, lon: float = 0.0, alt: float = 0.0) -> None:
        log.warning("PiGPS: no GNSS backend wired yet -- reporting NO FIX")

    def read(self) -> Fix:
        return Fix(lat=0.0, lon=0.0, alt=0.0, ok=False)


class PiIMU(IMU):
    """Magnetometer / AHRS heading. Stub until the sensor is wired.

    TODO: read a tilt-compensated heading from an I2C magnetometer (e.g. QMC5883L
    / BNO085 over smbus2 or Adafruit CircuitPython). Returns the seed heading for
    now so the app runs; ghost left/right placement will be wrong until wired.
    """

    def __init__(self, heading: float = 0.0) -> None:
        self._heading = heading % 360.0
        log.warning("PiIMU: no magnetometer wired yet -- heading fixed at %.0f", self._heading)

    def read(self) -> float:
        return self._heading


class PiRadio(Radio):
    """LoRa mesh datalink. Stub until the transceiver is wired.

    TODO: drive an SX127x/SX126x LoRa module over SPI (spidev), framing payloads
    exactly as mesh.py encodes them. For now it carries no traffic, so the mesh
    roster stays empty and the ghost HUD simply shows nothing from peers.
    """

    def __init__(self, channel: str = "sentinel") -> None:
        self.channel = channel
        log.warning("PiRadio[%s]: no LoRa backend wired yet -- mesh inactive", channel)

    def send(self, payload: bytes) -> None:
        return None

    def recv(self) -> List[bytes]:
        return []


class PiDisplay(Display):
    def __init__(self, title: str, fullscreen: bool = True) -> None:
        import cv2

        self._cv2 = cv2
        self.title = title
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(self, frame) -> int:
        self._cv2.imshow(self.title, frame)
        return self._cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        self._cv2.destroyWindow(self.title)


class PiBackend(Backend):
    name = "pi"

    def camera(self, index: int, width: int, height: int) -> Camera:
        return PiCamera(index, width, height)

    def trigger(self, pin: int) -> Trigger:
        return PiTrigger(pin)

    def actuator(self, pin: int) -> TriggerActuator:
        return PiActuator(pin)

    def dial(self, clk: int, dt: int, sw: int) -> Dial:
        return PiDial(clk, dt, sw)

    def display(self, title: str = "Sentinel", fullscreen: bool = True) -> Display:
        return PiDisplay(title, fullscreen)

    def gps(self, lat: float = 0.0, lon: float = 0.0, alt: float = 0.0) -> GPS:
        return PiGPS(lat, lon, alt)

    def imu(self, heading: float = 0.0) -> IMU:
        return PiIMU(heading)

    def radio(self, channel: str = "sentinel") -> Radio:
        return PiRadio(channel)
