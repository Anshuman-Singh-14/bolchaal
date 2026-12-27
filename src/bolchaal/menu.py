"""The menu you see when you type  .\\bolchaal  or double-click bolchaal.cmd.

It only starts the normal commands, each as its own program, so Ctrl+C stops the command
and not the menu.
"""

import json
import subprocess
import sys

from bolchaal.config import REAL, RUNS
from bolchaal.guard import OnlyOne, Trouble

MAIN = {
    "1": ("Train, or go on training (Ctrl+C pauses it)", ["train"]),
    "2": ("Try the model (x marks a wrong answer)", ["try"]),
    "3": ("Show the report", ["report"]),
    "4": ("Limits: study, full speed or my own", ["limits"]),
    "5": ("Open the Training Tracker graphs", ["window"]),
    "6": ("Make the training data", ["generate"]),
    "7": ("Review the exam and the data", ["review"]),
    "8": ("Start over with new data (asks first)", ["generate", "--again"]),
    "9": ("More...", []),
}
MORE = {
    "1": ("Check this PC", ["check"]),
    "2": ("Download the base model and tools", ["setup"]),
    "3": ("Delete temporary files (asks first)", ["clean"]),
    "4": ("Quick test of every stage", ["train", "--practice"]),
    "5": ("Publish the model on Hugging Face (asks first)", ["upload"]),
    "6": ("Download the published model", ["download"]),
    "7": ("Show the answers I marked as wrong", ["mistakes"]),
    "8": ("Show the detailed logs", ["logs"]),
    "9": ("Learn how I type from my WhatsApp chats", ["style"]),
}
AGAIN = """This puts the current data and training run aside and makes new data.
That takes about an hour, and then the training starts from zero."""
BUSY = """Training is using the graphics card now. Trying the model can slow it down or stop it."""


def busy() -> bool:
    """Is a generate or train running in another window?"""
    try:
        with OnlyOne(RUNS / "lock"):
            return False
    except Trouble:
        return True


def where_am_i() -> tuple[str, str | None]:
    """What is going on, and the number of the best next step."""
    from bolchaal import loop

    if busy():
        return f"Working in another window: {_progress()}", None
    if not (REAL.data / "train.jsonl").exists():
        return "The training data isn't finished yet.", "6"
    state = REAL.run / "state.json"
    run = loop.State(state) if state.exists() else None
    if run and run["finished"]:
        return "Training is finished. The model is ready.", "2"
    if not loop.reviewed(REAL):
        return "The data is ready, but not reviewed yet.", "7"
    if run and run["rounds"]:
        return f"Training is paused in round {len(run['rounds'])}.", "1"
    return "The data is ready. No training round has started yet.", "1"


def _progress() -> str:
    try:
        status = json.loads((RUNS / "current" / "status.json").read_text(encoding="utf-8"))
        return f"{status['message']} Step {status['step']} of {status['total_steps']}."
    except (OSError, ValueError, KeyError):
        return "no details yet."


def run(command: list[str]) -> None:
    child = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "bolchaal.cli", *command])
    while True:
        try:
            child.wait()
            return
        except KeyboardInterrupt:  # the command got it too, and is saving its work
            continue


def sure(command: list[str]) -> bool:
    if "--again" in command:
        print(AGAIN)
    elif command == ["try"] and busy():
        print(BUSY)
    else:
        return True
    return input("Go on? (yes/no) ").strip().lower() in ("yes", "y")


def pick(items: dict, next_step: str | None, leave: str) -> list[str] | None:
    """The chosen command. None = leave, and an empty list = nothing to run."""
    for number, (text, _) in items.items():
        print(f"  {number}  {text}{'   <- next step' if number == next_step else ''}")
    print(f"  0  {leave}")
    reply = input("\nType a number: ").strip()
    if reply == "0":
        return None
    if reply not in items:
        print("Please type one of the numbers.")
        return []
    if items is MAIN and reply == "9":
        print()
        return pick(MORE, None, "Back") or []
    return items[reply][1]


def menu() -> None:
    try:
        while True:
            now, next_step = where_am_i()
            print(f"\n=== bolchaal ===\n{now}\n")
            command = pick(MAIN, next_step, "Close")
            if command is None:
                return
            print()
            if command and sure(command):
                run(command)
                input("\nPress Enter for the menu. ")
    except (KeyboardInterrupt, EOFError):
        print()
