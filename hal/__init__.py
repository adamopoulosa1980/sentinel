"""Hardware abstraction layer -- backend selection.

Auto-detects the platform (ARM -> Pi, otherwise -> mock). Override explicitly
with the SENTINEL_BACKEND environment variable ('mock' or 'pi'), which is handy
for forcing the mock backend on a Pi during bring-up.

    from hal import get_backend
    hw = get_backend()                 # auto
    hw = get_backend("mock")           # forced
"""
from __future__ import annotations

import logging
import os
import platform
from typing import Optional

from .base import GPS, IMU, Backend, Camera, Dial, Display, Radio, Trigger, TriggerActuator

log = logging.getLogger("sentinel.hal")


def _autodetect() -> str:
    machine = platform.machine().lower()
    if machine.startswith(("arm", "aarch64")):
        return "pi"
    return "mock"


def get_backend(name: Optional[str] = None) -> Backend:
    name = (name or os.environ.get("SENTINEL_BACKEND") or _autodetect()).lower()
    if name == "pi":
        from .pi import PiBackend

        log.info("HAL backend: pi")
        return PiBackend()
    from .mock import MockBackend

    log.info("HAL backend: mock")
    return MockBackend()


__all__ = [
    "get_backend",
    "Backend",
    "Camera",
    "Trigger",
    "TriggerActuator",
    "Dial",
    "Display",
    "GPS",
    "IMU",
    "Radio",
]
