"""Lets you correct the exam and look at a random sample of the data, in the terminal."""

import json
import random

from bolchaal import data
from bolchaal.actions import parse_short, to_short
from bolchaal.config import REAL, SEEDS
from bolchaal.seeds import NearCopies, Seed, read, write

EXAM = SEEDS / "exam.txt"
TITLE = """The locked exam. Used only for the starting score and the final score.
This file is public: no real names or private details."""
PAGE = 10
SAMPLE = 40


class Quit(Exception):
    pass


def ask(question: str) -> str:
    reply = input(question).strip()
    if reply.lower() == "q":
        raise Quit
    return reply


def run() -> None:
    train = REAL.data / "train.jsonl"
    if not train.exists():
        print("There is no data yet. Run: .\\bolchaal generate")
        return
    try:
        exam()
        sample()
    except (Quit, EOFError, KeyboardInterrupt):
        print("\nStopped. Your corrections are saved, but the review isn't finished yet.")
        return
    review = {"exam": data.fingerprint([EXAM]), "sample": data.fingerprint([train])}
    (REAL.data / "reviewed.json").write_text(json.dumps(review), encoding="utf-8")
    print("\nThank you. Real training may start now: .\\bolchaal train")


def exam() -> None:
    seeds: list[Seed | None] = list(read(EXAM))
    print(f"\nPART 1: the exam, {len(seeds)} commands. This file is public: no private details.")
    print("Enter = this page is right, a number = correct that one, a = add one, q = quit")
    page = 0
    while page * PAGE < len(seeds):
        print(f"\n--- page {page + 1} of {-(-len(seeds) // PAGE)} ---")
        for number in range(page * PAGE, min((page + 1) * PAGE, len(seeds))):
            seed = seeds[number]
            print(f"{number + 1:4}. " + (f"{seed.text}\n      = {seed.answer}" if seed else "(x)"))
        reply = ask("> ")
        if not reply:
            page += 1
        elif reply.lower() == "a":
            if new := edit(None):
                seeds.append(new)
        elif reply.isdigit() and 1 <= int(reply) <= len(seeds):
            number = int(reply) - 1
            seeds[number] = edit(seeds[number])
        write(EXAM, [seed for seed in seeds if seed], TITLE)


def edit(old: Seed | None) -> Seed | None:
    if old:
        print("Enter = keep as it is, - = delete this command")
    else:
        print("Write answers like the ones above, for example: open_app app=chrome ; volume_mute")
    text = ask("  Sentence: ") or (old.text if old else "")
    if text == "-" or not text:
        return None
    if old is None and NearCopies([s.text for s in read(SEEDS / "validation.txt")]).has(text):
        print("  Almost the same sentence is in the validation set, so it can't be in the exam.")
        return None
    while True:
        answer = ask("  Answer:   ") or (old.answer if old else "")
        try:
            return Seed(text, to_short(parse_short(answer)))
        except ValueError as error:
            print(f"  That answer doesn't work: {error}")


def sample() -> None:
    path = REAL.data / "train.jsonl"
    examples = data.load(path)
    chosen = random.sample(range(len(examples)), min(SAMPLE, len(examples)))
    bad: set[int] = set()
    print(f"\nPART 2: {len(chosen)} random training examples out of {len(examples)}.")
    print("Enter = this page is fine, numbers like 3 7 = those are wrong, q = quit")
    for start in range(0, len(chosen), PAGE):
        print()
        for place in range(start, min(start + PAGE, len(chosen))):
            example = examples[chosen[place]]
            print(f"{place + 1:4}. {example.text}\n      = {to_short(example.steps)}")
        for word in ask("> ").split():
            if word.isdigit() and 1 <= int(word) <= len(chosen):
                bad.add(chosen[int(word) - 1])
    if bad:
        data.save(path, [e for number, e in enumerate(examples) if number not in bad])
        print(f"\n{len(bad)} of {len(chosen)} were wrong. They are removed.")
        if len(bad) > len(chosen) // 10:
            print("That is a lot. Better ask for a fix of the seeds before training.")
    if ask("Is the data good enough to train on? (yes/no) ").lower() not in ("yes", "y"):
        raise Quit
