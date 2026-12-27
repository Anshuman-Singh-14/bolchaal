"""The commands. Run  .\\bolchaal  for the menu, or  .\\bolchaal --help  for the list."""

import argparse
import shutil
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from bolchaal import logs, ollama
from bolchaal.actions import from_json, to_short
from bolchaal.config import (
    BASE,
    BASE_REPO,
    BASE_REVISION,
    HELPER,
    PRACTICE,
    REAL,
    ROOT,
    RUNS,
    Kind,
    load,
)
from bolchaal.guard import Trouble, free_gb, gpu


def check(_) -> bool:
    config = load(REAL)
    results = []

    def say(good: bool, name: str, found: object) -> None:
        results.append(good)
        print(f"  {'ok     ' if good else 'PROBLEM'} {name}: {found}")

    card = gpu("name")
    say(card is not None, "Graphics card", card or "no NVIDIA card found")
    if card:
        free = int(gpu("memory.free") or 0)
        say(free > 3000, "Free GPU memory", f"{free} MB (3000 needed, close games and browsers)")
        print(f"          GPU temperature: {gpu('temperature.gpu')} C")
    disk = free_gb(ROOT)
    say(disk > config["min_free_gb"], "Free disk space", f"{disk:.0f} GB")
    say(sys.version_info[:2] == (3, 12), "Python", sys.version.split()[0])
    try:
        import torch

        works = torch.cuda.is_available()
        say(works, "PyTorch", f"{version('torch')}, {'sees' if works else 'does NOT see'} the GPU")
    except (ImportError, PackageNotFoundError):
        say(False, "PyTorch", 'missing, run: uv pip install -e ".[train,dev]"')
    say(ollama.program() is not None, "Ollama", ollama.program() or "not installed")
    if ollama.program():
        ollama.start()
        say(ollama.has(HELPER), "Helper model", HELPER)
    say((BASE / "config.json").exists(), "Base model", BASE_REPO)
    from bolchaal.compress import CONVERT, QUANTIZE

    say(QUANTIZE.exists() and CONVERT.exists(), "Compression tools", "llama.cpp")
    print("\nAll good." if all(results) else "\nMissing downloads are fixed by: .\\bolchaal setup")
    return all(results)


def setup(_) -> None:
    from huggingface_hub import snapshot_download

    from bolchaal.compress import get_tools

    print("Getting the compression tools...")
    get_tools()
    print("Getting the base model (3 GB)...")
    wanted = ["*.json", "*.txt", "*.safetensors", "LICENSE"]
    snapshot_download(BASE_REPO, revision=BASE_REVISION, local_dir=BASE, allow_patterns=wanted)
    print("Getting the helper model (2.5 GB)...")
    ollama.run("pull", HELPER, show=True)


def generate(options) -> bool:
    from bolchaal import loop
    from bolchaal.guard import OnlyOne

    if options.again:
        state = REAL.run / "state.json"
        if state.exists() and loop.State(state)["rounds"]:
            print("This ends the current training run. Its best version is kept in models/saved.")
            if input("Start again with new data? (yes/no) ").strip().lower() not in ("yes", "y"):
                return True
        with OnlyOne(RUNS / "lock"):
            loop.start_new(REAL)
            if REAL.data.exists():
                old = RUNS / "archive" / f"data-{int(time.time())}"
                old.parent.mkdir(parents=True, exist_ok=True)
                REAL.data.rename(old)
    good = loop.work(REAL, loop.Loop.generate)
    if good:
        print("Next: .\\bolchaal review")
    return good


def review(_) -> None:
    from bolchaal import review as reviewing

    reviewing.run()


def train(options) -> bool:
    from bolchaal import loop

    kind = PRACTICE if options.practice else REAL
    if options.new:
        loop.start_new(kind)
    state = kind.run / "state.json"
    if state.exists() and loop.State(state)["finished"]:
        print("This run is finished. See: .\\bolchaal report   Start another: train --new")
        return True
    if not kind.practice and not loop.reviewed(kind):
        raise Trouble("Review the exam and the sample first. Run: .\\bolchaal review")
    return loop.work(kind, loop.Loop.train)


def report(options) -> None:
    kind = PRACTICE if options.practice else REAL
    if not kind.report.exists():
        raise Trouble("There is no report yet.")
    print(kind.report.read_text(encoding="utf-8"))


def try_it(options) -> None:
    kind = PRACTICE if options.practice else REAL
    ollama.start()
    if not ollama.has(kind.model_name):
        raise Trouble("There is no finished model yet. Train one, or run: .\\bolchaal download")
    from bolchaal.diary import Diary

    diary = None if kind.practice else Diary()
    if options.file:
        lines = Path(options.file).read_text(encoding="utf-8").splitlines()
    else:
        print("Type a command. Nothing is carried out. Type x if the last answer was wrong.")
        print("Empty line = stop. What you type is saved only on this PC, in personal\\logs.")
        lines = iter(lambda: input("\n> ").strip(), "")
    last = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.lower() == "x" and not options.file:
            if not last:
                print("  There is no answer to mark yet.")
            elif diary:
                diary.wrong(
                    *last, input("  What should it do? (Enter = skip) ").strip(), kind.model_name
                )
                print("  Noted.")
            last = None
            continue
        began = time.perf_counter()
        steps = from_json(ollama.ask(kind.model_name, line))
        took = round((time.perf_counter() - began) * 1000)
        shown = to_short(steps) if steps else "(broken answer)"
        print(f"{line}\n    = {shown}" if options.file else f"  = {shown}")
        last = (line, shown)
        if diary:
            diary.answer(*last, kind.model_name, took)
    if diary:
        diary.close()


def show_logs(options) -> None:
    logs.show(options.name, options.last)


def show_mistakes(_) -> None:
    from bolchaal import diary

    diary.show()


def learn_style(_) -> None:
    from bolchaal import style

    style.run()


APP_PAGE = "https://github.com/Anshuman-Singh-14/training-tracker/releases/latest"


def find_app() -> str | None:
    """The installed Training Tracker. Its installer tells Windows where it is."""
    if sys.platform != "win32":
        return None
    import winreg

    key = r"Software\Microsoft\Windows\CurrentVersion\App Paths\training-tracker.exe"
    try:
        path = winreg.QueryValue(winreg.HKEY_CURRENT_USER, key)
    except OSError:
        return None
    return path if Path(path).is_file() else None


def show_window(_) -> None:
    """Opens the Training Tracker app with bolchaal's graphs. Your changes stay in personal/."""
    app = find_app()
    if app is None:
        raise Trouble(f"The Training Tracker app isn't installed. Get it here:\n{APP_PAGE}")
    mine = ROOT / "personal" / "tracker.json"
    if not mine.exists():
        mine.parent.mkdir(exist_ok=True)
        shutil.copyfile(Path(__file__).with_name("tracker.json"), mine)
    subprocess.Popen([app, str(mine)])  # goes on by itself, also when this terminal is closed
    print("Training Tracker is open. Next time you can also open it from the Start menu.")


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def temporary_files() -> list[Path]:
    """Things that can be deleted without losing a finished round, the best version or data."""
    found: list[Path] = []
    for kind in (REAL, PRACTICE):
        found += [kind.models / name for name in ("merged", "full.gguf", "full.part.gguf")]
        found += [kind.models / "final" / "part.gguf"]
        found += kind.models.glob("round-*/checkpoint-*")
        found += kind.models.glob("round-*/adapter-new")
    found += [PRACTICE.models, PRACTICE.data]
    return [path for path in found if path.exists()]


def clean(_) -> None:
    from bolchaal.guard import OnlyOne

    with OnlyOne(RUNS / "lock"):
        found = temporary_files()
        if not found:
            print("Nothing to clean up.")
            return
        for path in found:
            print(f"  {_size(path) / 1e6:9.1f} MB  {path.relative_to(ROOT)}")
        if input("Delete these? (yes/no) ").strip().lower() not in ("yes", "y"):
            return
        for path in found:
            shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
        if PRACTICE.run.exists():  # its model is gone, so it can't be continued
            shutil.rmtree(PRACTICE.run)
        print("Done.")


def set_limits(options) -> None:
    from bolchaal import limits

    limits.menu(options.choice)


def upload(_) -> None:
    from bolchaal import upload as uploading

    uploading.run()


def download(_) -> None:
    from bolchaal import download as downloading

    found = downloading.release()
    if found is None:
        raise Trouble("The model isn't published yet.")
    folder = ROOT / "models" / "downloaded"
    try:
        downloading.download(
            folder, *found, lambda part: print(f"\r  {part:.0%}", end="", flush=True)
        )
    except downloading.DownloadDamaged:
        raise Trouble("The download was cut off or damaged. Run it again.") from None
    except OSError:
        raise Trouble("No connection. Run it again later, it continues where it was.") from None
    print("\nLoading it in Ollama...")
    ollama.run("create", Kind("real").model_name, "-f", "Modelfile", folder=folder)
    print("Ready. Try it: .\\bolchaal try")


def commands() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bolchaal", description="Hinglish commands to actions.")
    every = parser.add_subparsers(required=True, metavar="command")

    def add(name: str, job, help: str):
        command = every.add_parser(name, help=help)
        command.set_defaults(job=job)
        return command

    add("check", check, "check this PC")
    add("setup", setup, "download the base model, helper model and tools")
    add("generate", generate, "make the training data").add_argument(
        "--again", action="store_true", help="put the old data and run aside first"
    )
    add("review", review, "correct the exam and look at a sample of the data")
    command = add("train", train, "train, or go on where it stopped")
    command.add_argument("--new", action="store_true", help="put the old run aside, start again")
    command.add_argument("--practice", action="store_true", help="a tiny test of every stage")
    add("report", report, "show the report").add_argument("--practice", action="store_true")
    command = add("try", try_it, "type sentences and see the actions")
    command.add_argument("file", nargs="?", help="or read them from a text file")
    command.add_argument("--practice", action="store_true")
    add("mistakes", show_mistakes, "show the answers you marked as wrong in try")
    add("style", learn_style, "learn how you type from exported WhatsApp chats in personal")
    command = add("logs", show_logs, "list the detailed logs, or read one")
    command.add_argument("name", nargs="?", choices=list(logs.FILES))
    command.add_argument("--last", type=int, default=30, help="how many lines")
    command = add("limits", set_limits, "choose how much of the PC training may use")
    command.add_argument("choice", nargs="?", choices=["study", "full", "own"])
    add("window", show_window, "open the Training Tracker app with bolchaal's graphs")
    add("clean", clean, "delete temporary and practice files")
    add("upload", upload, "publish the finished model on Hugging Face (asks first)")
    add("download", download, "download the published model")
    return parser


def main() -> int:
    if len(sys.argv) == 1:
        from bolchaal import menu

        menu.menu()
        return 0
    options = commands().parse_args()
    try:
        with logs.command(sys.argv[1]):
            return 1 if options.job(options) is False else 0
    except (Trouble, ollama.OllamaProblem) as problem:
        print(f"\n{problem}")
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
