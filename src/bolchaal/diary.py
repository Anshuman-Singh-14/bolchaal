"""Remembers what you typed in "try", what the model answered, and what you marked as wrong.

Written with logloom. It stays in personal/, which git ignores, and is never sent anywhere.
"""

import json

from logloom import setup

from bolchaal.config import ROOT

FOLDER = ROOT / "personal" / "logs"


class Diary:
    def __init__(self):
        loom = setup("bolchaal", directory=FOLDER, console=None, backups=20)
        self.answers, self.mistakes = loom.channel("answers"), loom.channel("mistakes")
        self.close = loom.close

    def answer(self, text: str, got: str, model: str, ms: int) -> None:
        self.answers.info("answer", text=text, got=got, model=model, ms=ms)

    def wrong(self, text: str, got: str, should_be: str, model: str) -> None:
        self.mistakes.info("wrong", text=text, got=got, should_be=should_be, model=model)


def mistakes() -> list[dict]:
    """Everything marked as wrong, oldest first."""
    records = []
    for path in FOLDER.glob("mistakes*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                continue  # a line cut off by a crash
    return [record["data"] for record in sorted(records, key=lambda r: r["ts"])]


def show() -> None:
    found = mistakes()
    if not found:
        print("Nothing is marked as wrong yet. In try, type x after a wrong answer.")
        return
    print(f"{len(found)} marked as wrong. Check for private details before you share this.\n")
    for item in found:
        print(f"{item['text']}\n    got:       {item['got']}")
        print(f"    should be: {item['should_be'] or '?'}")
