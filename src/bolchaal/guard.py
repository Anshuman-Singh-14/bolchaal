"""Looks after the PC during long work: sleep, heat, disk space, and one trainer at a time."""

import ctypes
import os
import shutil
import subprocess
import time
from pathlib import Path

from training_tracker import Gpu


class Trouble(Exception):
    """Something the person has to fix. The message is simple and safe to show."""


def keep_awake(on: bool) -> None:
    """Stops Windows from going to sleep by itself. It can't stop a closed lid."""
    if os.name == "nt":
        continuous, system_needed = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | (system_needed if on else 0))


class _PowerThrottling(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulong) for name in ("version", "control", "state")]


def full_speed() -> bool:
    """Tells Windows not to slow this program down when its window is in the background.

    Measured on an i5-12450H with an RTX 3050: 1.2 seconds an update instead of up to 1.8.
    """
    if os.name != "nt":
        return False
    windows = ctypes.windll.kernel32
    windows.GetCurrentProcess.restype = ctypes.c_void_p
    this = ctypes.c_void_p(windows.GetCurrentProcess())
    wish = _PowerThrottling(1, 1, 0)  # control the CPU speed: no slowing down
    return bool(windows.SetProcessInformation(this, 4, ctypes.byref(wish), ctypes.sizeof(wish)))


def limit_cpu(percent: int) -> int | None:
    """Keeps this program, and what it starts, on some of the CPU threads. None = no limit."""
    total = os.cpu_count() or 1
    count = max(1, round(total * percent / 100))
    if count >= total or os.name != "nt":
        return None
    windows = ctypes.windll.kernel32
    windows.GetCurrentProcess.restype = ctypes.c_void_p
    windows.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not windows.SetProcessAffinityMask(windows.GetCurrentProcess(), (1 << count) - 1):
        raise Trouble("Windows didn't accept the cpu limit in config.toml.")
    return count


def gpu(field: str) -> str | None:
    command = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=10, creationflags=hidden
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip().splitlines()[0] if done.returncode == 0 and done.stdout else None


_card: Gpu | None = None


def temperature() -> int | None:
    """Asks the driver directly. Starting nvidia-smi would hold up training for 0.1 seconds."""
    global _card
    _card = _card or Gpu()
    direct = _card.temperature()
    if direct is not None:
        return round(direct)
    try:
        return round(float(gpu("temperature.gpu") or ""))  # some drivers say 41, some 41.19
    except ValueError:
        return None


class Heat:
    """Call check() often. It waits while the GPU is too hot."""

    def __init__(self, pause_at: int, resume_at: int, progress, read=temperature, sleep=time.sleep):
        self.pause_at, self.resume_at = pause_at, resume_at
        self.progress, self.read, self.sleep = progress, read, sleep
        self._next = 0.0

    def check(self) -> None:
        if time.monotonic() < self._next:
            return
        self._next = time.monotonic() + 10
        now = self.read()
        if now is None or now < self.pause_at:
            return
        self.progress.pause(f"The GPU is {now} C. Waiting for it to cool down.")
        while now is not None and now > self.resume_at:
            self.sleep(5)
            now = self.read()
        self.progress.unpause()


def free_gb(folder: Path) -> float:
    return shutil.disk_usage(folder).free / 1e9


class OnlyOne:
    """Holds a lock file, so two trainers can't run at once. Windows frees it after a crash."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a+")

    def __enter__(self) -> "OnlyOne":
        if os.name == "nt":
            import msvcrt

            self.file.seek(0)
            try:
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise Trouble("bolchaal is already working in another window.") from None
        return self

    def __exit__(self, *_) -> None:
        self.file.close()
