"""Pause long runs while a Windows laptop is on battery: the dGPU is power-capped
there (measured ~2.5x slower matmul, ~20x slower llama.cpp decoding) and the run
would mostly drain the battery."""
from __future__ import annotations

import ctypes
import sys
import time


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def on_battery() -> bool:
    if sys.platform != "win32":
        return False
    st = _SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        return False
    return st.ACLineStatus == 0


def keep_awake(on: bool = True) -> None:
    """Ask Windows not to idle-sleep while this process runs (like a video player
    does). Scoped to the calling thread and released on exit or keep_awake(False);
    it does not change any power setting. Closing the lid can still sleep."""
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def wait_for_ac(poll: float = 60.0) -> float:
    """Block while on battery. Returns seconds waited."""
    if not on_battery():
        return 0.0
    t = time.time()
    print(f"   [paused] on battery since {time.strftime('%H:%M:%S')}; waiting for AC power", flush=True)
    while on_battery():
        time.sleep(poll)
    waited = time.time() - t
    print(f"   [resumed] AC power back after {waited / 60:.1f} min", flush=True)
    return waited
