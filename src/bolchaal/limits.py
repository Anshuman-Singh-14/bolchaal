"""The menu for how much of the PC the training may use. It changes config.toml for you."""

import re
import tomllib
from pathlib import Path

from bolchaal.config import ROOT, check
from bolchaal.guard import Trouble

CONFIG = ROOT / "config.toml"
READY = {
    "study": {"gpu_memory": 75, "cpu": 50},  # leaves room for a browser
    "full": {"gpu_memory": 100, "cpu": 100},
}
COOLER = 10  # after a pause it goes on when the GPU is this many degrees cooler


def now(path: Path = CONFIG) -> dict[str, int]:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    return config["limits"] | config["heat"]


def change(new: dict[str, int], path: Path = CONFIG) -> None:
    """Changes only these numbers. The rest of the file, also the notes, stays as it is."""
    text = path.read_text(encoding="utf-8")
    for name, value in new.items():
        text, found = re.subn(rf"(?m)^({name} = )\d+", rf"\g<1>{value}", text, count=1)
        if not found:
            raise Trouble(f"config.toml has no line for {name}.")
    check(tomllib.loads(text))  # refuses unsafe numbers before anything is written
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def show(path: Path = CONFIG) -> None:
    found = now(path)
    print(f"  GPU memory:       {found['gpu_memory']}%")
    print(f"  CPU:              {found['cpu']}%")
    print(f"  Pauses when the GPU reaches {found['pause_at']} C, goes on at {found['resume_at']} C")


def ask(question: str, low: int, high: int, old: int) -> int:
    while True:
        reply = input(f"{question}, {low} to {high} (Enter = keep {old}): ").strip(" %")
        if not reply:
            return old
        if reply.isdecimal() and low <= int(reply) <= high:
            return int(reply)
        print(f"  Please type a number from {low} to {high}.")


def own(path: Path = CONFIG) -> dict[str, int]:
    old = now(path)
    new = {
        "gpu_memory": ask("GPU memory %", 50, 100, old["gpu_memory"]),
        "cpu": ask("CPU %", 10, 100, old["cpu"]),
    }
    hot = ask("Pause when the GPU reaches, in C", 70, 95, old["pause_at"])
    if hot != old["pause_at"]:
        new |= {"pause_at": hot, "resume_at": hot - COOLER}
    return new


def menu(choice: str | None = None, path: Path = CONFIG) -> None:
    print("Limits now:")
    show(path)
    if not choice:
        print("\n  1 = study: leaves room for Chrome (GPU memory 75%, CPU 50%)")
        print("  2 = full speed, for when you don't use the PC")
        print("  3 = choose my own numbers")
        reply = input("Type 1, 2 or 3 (Enter = change nothing): ").strip()
        choice = {"1": "study", "2": "full", "3": "own"}.get(reply)
    if not choice:
        print("Nothing changed.")
        return
    change(own(path) if choice == "own" else READY[choice], path)
    print("\nSaved. Limits now:")
    show(path)
    print("\nIf generate or train is running, it still has the old limits. To switch, press Ctrl+C")
    print("there and run it again (without --again or --new). It goes on where it stopped.")
