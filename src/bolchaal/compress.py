"""Turns the best version into one small file and gives it to Ollama.

Uses llama.cpp's own tools, kept inside this project in tools/.
"""

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

from bolchaal import logs, ollama
from bolchaal.config import TOOLS, Kind
from bolchaal.guard import Trouble
from bolchaal.prompt import modelfile

VERSION = "b13718"
COMMIT = "5595b906da7fe0e9b60bdfa70ad657db6ca9e230"
ZIP = f"llama-{VERSION}-bin-win-cpu-x64.zip"
ZIP_SHA256 = "ca89c205048e38ec40f2408b8b9d1b5092db20c12e1ad4c71596c2c6f96a5c78"
SITE = "https://github.com/ggml-org/llama.cpp"

QUANTIZE = TOOLS / "llama-bin" / "llama-quantize.exe"
CONVERT = TOOLS / "llama.cpp" / "convert_hf_to_gguf.py"

# Tried in order. The second is a little bigger, for when the first loses too much.
SIZES = ("Q4_K_M", "Q5_K_M")


def get_tools() -> None:
    TOOLS.mkdir(exist_ok=True)
    if not QUANTIZE.exists():
        with urlopen(f"{SITE}/releases/download/{VERSION}/{ZIP}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != ZIP_SHA256:
            raise Trouble("The llama.cpp download was damaged. Try again.")
        path = TOOLS / ZIP
        path.write_bytes(data)
        with zipfile.ZipFile(path) as archive:
            archive.extractall(TOOLS / "llama-bin")
        path.unlink()
    if not CONVERT.exists():
        folder = TOOLS / "llama.cpp"
        shutil.rmtree(folder, ignore_errors=True)
        _run("git", "clone", "--quiet", "--depth", "1", "--branch", VERSION, SITE, folder)
        found = subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if found != COMMIT:
            shutil.rmtree(folder, ignore_errors=True)
            raise Trouble("llama.cpp isn't the version we expect. Nothing was run.")


def compress(kind: Kind, adapter: Path, size: str, on_step) -> Path:
    """Makes models/<kind>/final/<name>.gguf and loads it in Ollama."""
    from bolchaal import model  # needs torch, so only when really used

    work = kind.models / "merged"
    full = kind.models / "full.gguf"
    final = kind.models / "final"
    final.mkdir(parents=True, exist_ok=True)
    small = final / f"{kind.model_name}.gguf"
    if not full.exists():
        shutil.rmtree(work, ignore_errors=True)
        with logs.channel("compress").span("merge", level="info"):
            model.merge(adapter, work)
        on_step(1)
        half = kind.models / "full.part.gguf"
        _run(sys.executable, CONVERT, work, "--outfile", half, "--outtype", "bf16")
        half.replace(full)
        shutil.rmtree(work, ignore_errors=True)
    on_step(2)
    half = final / "part.gguf"
    _run(QUANTIZE, full, half, size)
    half.replace(small)
    logs.channel("compress").info("made", size=size, mb=round(small.stat().st_size / 1e6))
    on_step(3)
    (final / "Modelfile").write_text(modelfile(small.name), encoding="utf-8", newline="\n")
    ollama.run("create", kind.model_name, "-f", "Modelfile", folder=final)
    on_step(4)
    return small


def _run(*command) -> None:
    with logs.channel("compress").span("tool", level="info", name=Path(str(command[0])).name):
        done = subprocess.run([str(part) for part in command], capture_output=True, text=True,
                              encoding="utf-8", errors="replace")  # fmt: skip
    if done.returncode:
        raise RuntimeError(f"{Path(str(command[0])).name} failed:\n{done.stderr[-2000:]}")
