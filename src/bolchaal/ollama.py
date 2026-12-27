"""Talks to Ollama, which runs on this PC."""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bolchaal import logs

ADDRESS = "http://127.0.0.1:11434"
threads: int | None = None  # CPU threads a model may use. None = Ollama chooses


class OllamaProblem(Exception):
    pass


def program() -> str | None:
    usual = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Ollama/ollama.exe"
    return shutil.which("ollama") or (str(usual) if usual.exists() else None)


def call(path: str, body: dict | None = None, timeout: float = 300) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = Request(ADDRESS + path, data, {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise OllamaProblem(f"Ollama answered with error {error.code}.") from error
    except (URLError, TimeoutError, ConnectionError) as error:
        raise OllamaProblem("Ollama isn't answering.") from error


def is_running() -> bool:
    try:
        call("/api/version", timeout=3)
        return True
    except OllamaProblem:
        return False


def start() -> None:
    if is_running():
        return
    if not program():
        raise OllamaProblem("Ollama isn't installed. Get it from https://ollama.com/download")
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    quiet = subprocess.DEVNULL
    subprocess.Popen([program(), "serve"], stdout=quiet, stderr=quiet, creationflags=hidden)
    for _ in range(60):
        if is_running():
            return
        time.sleep(0.5)
    raise OllamaProblem("Ollama didn't start.")


def models() -> list[str]:
    return [model["name"] for model in call("/api/tags")["models"]]


def has(model: str) -> bool:
    return (model if ":" in model else f"{model}:latest") in models()


def ask(model: str, prompt: str, system: str | None = None, format=None, **options) -> str:
    if threads:
        options["num_thread"] = threads
    body = {"model": model, "prompt": prompt, "stream": False, "options": options}
    body["keep_alive"] = "5m"
    if system:
        body["system"] = system
    if format:
        body["format"] = format
    reply = call("/api/generate", body)
    times = {
        name.replace("duration", "ms"): round(reply.get(name, 0) / 1e6)
        for name in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")
    }
    tokens = {"tokens_in": reply.get("prompt_eval_count"), "tokens_out": reply.get("eval_count")}
    logs.channel("ollama").info("asked", model=model, **times, **tokens)
    return reply["response"]


def unload() -> None:
    """Give the GPU memory back, so training can use it."""
    if not is_running():
        return
    for _ in range(40):
        loaded = call("/api/ps").get("models", [])
        if not loaded:
            return
        for model in loaded:
            call("/api/generate", {"model": model["name"], "keep_alive": 0})
        time.sleep(0.5)


def run(*arguments: str, folder: Path | None = None, show: bool = False) -> None:
    start()
    done = subprocess.run([program(), *arguments], cwd=folder, capture_output=not show)
    if done.returncode:
        raise OllamaProblem(f"'ollama {arguments[0]}' failed.")
