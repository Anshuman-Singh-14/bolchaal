"""Detailed logs in runs/logs/, one file for each purpose. Written with logloom.

They stay on this PC. What you type in "try" is not here but in personal/logs, see diary.py,
and sentences from the exam are never written. A failed write never stops the training.
"""

import logging
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from logloom import FileSink, Loom, StdlibHandler, VitalsSampler
from logloom.sinks import DirectorySink
from training_tracker import Gpu

from bolchaal.config import RUNS

FOLDER = RUNS / "logs"
FILES = {
    "run": "what happened when: stages, rounds, pauses, the end",
    "training": "every training step: loss, speed, GPU memory",
    "scores": "every test of a model",
    "data": "every rewrite that was kept or dropped",
    "ollama": "every question to a model in Ollama: speed, not the text",
    "compress": "making the small model file",
    "vitals": "CPU, RAM, disk and GPU, twice a minute",
    "commands": "which bolchaal commands you started",
    "messages": "messages from Python and the libraries",
}
PROBLEMS = "problems.log"  # all warnings and errors once more, easy to read
EVERY_SECONDS = 30

# Without a recording it has nowhere to write, so tests and other programs leave no files.
_loom = Loom("bolchaal")


def channel(name: str):
    assert name in FILES
    return _loom.channel(name)


class Vitals(VitalsSampler):
    """logloom's samples, plus the graphics card."""

    def __init__(self):
        super().__init__(_loom, EVERY_SECONDS)
        self._gpu = Gpu()

    def sample(self) -> dict:
        used = self._gpu.memory()
        return super().sample() | {
            "gpu_load_percent": self._gpu.load(),
            "gpu_c": self._gpu.temperature(),
            "gpu_watts": self._gpu.power(),
            "gpu_memory_mb": used and round(used[0] * 1024),
        }

    def finish(self) -> None:
        self.stop()
        self._thread.join(timeout=5)


@contextmanager
def recording(folder: Path, run_id: str) -> Iterator[None]:
    """Writes the logs during this block. Only the program that holds the lock may do this."""
    _loom.sinks = [
        DirectorySink(folder, backups=10),
        FileSink(folder / PROBLEMS, format="text", levels="warning"),
    ]
    messages = StdlibHandler(_loom, "messages")
    logging.getLogger().addHandler(messages)
    vitals = Vitals().start()
    try:
        with _loom.context(trace=run_id):
            yield
    finally:
        vitals.finish()
        logging.getLogger().removeHandler(messages)
        _loom.close()
        _loom.sinks = []


@contextmanager
def command(name: str) -> Iterator[None]:
    """Notes a command. The file is closed in between, so two windows can both write to it."""
    loom = Loom("bolchaal", sinks=[FileSink(FOLDER / "commands.jsonl")])
    log = loom.channel("commands")
    log.info("started", command=name)
    loom.close()
    began, ended = time.perf_counter(), "stopped"
    try:
        yield
        ended = "done"
    except Exception as error:
        ended = type(error).__name__
        raise
    finally:
        log.info("ended", command=name, how=ended, seconds=round(time.perf_counter() - began, 1))
        loom.close()


def show(name: str | None, last: int) -> None:
    if not name:
        print(f"The logs are in {FOLDER}\n")
        for each, purpose in FILES.items():
            size = sum(path.stat().st_size for path in FOLDER.glob(f"{each}*.jsonl"))
            print(f"  {each:9} {size / 1000:8.0f} KB  {purpose}")
        print("\nTo read one, for example: .\\bolchaal logs run")
        return
    options = ["--channel", name, "--last", str(last)]
    subprocess.run([sys.executable, "-X", "utf8", "-m", "logloom", str(FOLDER), *options])
