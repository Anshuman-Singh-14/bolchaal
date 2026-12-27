"""Publishes progress for the separate window. The format is described in docs/STATUS.md.

Nothing in here may ever stop the training: a failed write is logged and forgotten.
"""

import json
import logging
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from bolchaal import logs

log = logging.getLogger("bolchaal")

STATES = ("running", "paused", "finished", "failed", "stopped")
STAGES = ("check", "generate", "baseline", "train", "validate", "compress", "exam")
EVENT_TYPES = ("metric", "stage", "round", "warning", "error")
EVERY_SECONDS = 2


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def replace_file(path: Path, text: str) -> None:
    """Readers see either the old file or the new one, never half of one."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # Windows: someone is reading the old one right now
            if attempt == 9:
                raise
            time.sleep(0.05)


class Progress:
    def __init__(self, folder: Path, run_id: str, practice: bool, started_at: str, **known):
        self.folder = folder
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._last_print = 0.0
        self._stage_began: tuple[float, int] | None = None
        self._paused_message: str | None = None
        self._data = {
            "schema_version": 1,
            "run_id": run_id,
            "practice": practice,
            "pid": os.getpid(),
            "state": "running",
            "stage": "check",
            "message": "Getting ready.",
            "round": None,
            "max_rounds": None,
            "step": None,
            "total_steps": None,
            "started_at": started_at,
            "updated_at": now(),
            "eta_seconds": None,
            "best_score": None,
            "target_score": None,
            "last_error": None,
        } | known
        self._thread = threading.Thread(target=self._keep_writing, daemon=True)

    def __enter__(self) -> "Progress":
        self._write()
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._write()

    def update(self, **fields) -> None:
        with self._lock:
            unknown = set(fields) - set(self._data)
            assert not unknown, unknown
            self._data.update(fields)

    def stage(self, stage: str, message: str, total: int | None = None) -> None:
        assert stage in STAGES
        self.update(stage=stage, message=message, step=None, total_steps=total, eta_seconds=None)
        self._stage_began = None
        self.event("stage", name=stage, message=message)
        print(f"\n[{stage}] {message}", flush=True)

    def step(self, step: int, note: str = "") -> None:
        """Say how far this stage is. The time left is worked out from the speed so far."""
        clock = time.monotonic()
        total = self._data["total_steps"]
        if self._stage_began is None:
            self._stage_began = (clock, step)
        began, first = self._stage_began
        eta = None
        if total and step > first and clock - began > 3:
            eta = round((clock - began) / (step - first) * (total - step))
        self.update(step=step, eta_seconds=eta)
        if clock - self._last_print > 15 or step == total:
            self._last_print = clock
            left = f", about {_simple_time(eta)} left" if eta else ""
            print(f"  {step}/{total or '?'}{left}  {note}", flush=True)

    def pause(self, message: str) -> None:
        self._paused_message = self._data["message"]
        self.update(state="paused", message=message, eta_seconds=None)
        self.event("warning", name="paused", message=message)
        print(f"  Paused: {message}", flush=True)

    def unpause(self) -> None:
        self.update(state="running", message=self._paused_message or "Training goes on.")
        self._stage_began = None

    def event(self, type: str, name=None, value=None, message=None) -> None:
        assert type in EVENT_TYPES
        if name != "train_loss":  # every step is in the training log already
            level = type if type in ("warning", "error") else "info"
            now_at = {"round": self._data["round"], "step": self._data["step"]}
            logs.channel("run").log(level, f"{type}.{name}", message, value=value, **now_at)
        line = {
            "time": now(),
            "type": type,
            "round": self._data["round"],
            "step": self._data["step"],
            "name": name,
            "value": value,
            "message": message,
        }
        try:
            path = self.folder / "events.jsonl"
            self.folder.mkdir(parents=True, exist_ok=True)
            with self._lock, path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(line) + "\n")
        except OSError as error:
            log.warning("Couldn't write events.jsonl: %s", error)

    def _write(self) -> None:
        try:
            with self._lock:
                self._data["updated_at"] = now()
                text = json.dumps(self._data, indent=2)
                self.folder.mkdir(parents=True, exist_ok=True)
                replace_file(self.folder / "status.json", text)
        except OSError as error:
            log.warning("Couldn't write status.json: %s", error)

    def _keep_writing(self) -> None:
        while not self._stop.wait(EVERY_SECONDS):
            self._write()


def _simple_time(seconds: int) -> str:
    if seconds < 90:
        return f"{seconds} sec"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} hours"


def make_current(runs: Path, run_id: str) -> Path:
    """Give runs/current to this run. Another run's files move to runs/archive/<its id>."""
    current = runs / "current"
    try:
        old = json.loads((current / "status.json").read_text(encoding="utf-8")).get("run_id")
    except (OSError, ValueError):
        old = None
    try:
        archive = runs / "archive"
        if current.exists() and old != run_id:
            archive.mkdir(parents=True, exist_ok=True)
            current.rename(archive / (old or f"unknown-{int(time.time())}"))
        if not current.exists() and (archive / run_id).exists():
            (archive / run_id).rename(current)
        current.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        log.warning("Couldn't prepare runs/current: %s", error)
    return current
