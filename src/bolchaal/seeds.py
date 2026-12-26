"""Reads and writes the seed files, and spots near-copies.

A seed file is plain text. An answer in [brackets], then the sentences that mean it:

    [shutdown when={when}]
    {when} pc band kar dena

{when} is a slot, filled from seeds/slots.txt. {app1} and {app2} are two different apps.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from bolchaal.actions import Step, parse_short, to_short


@dataclass(frozen=True)
class Seed:
    text: str
    answer: str  # the short form, possibly with slots

    @property
    def steps(self) -> list[Step]:
        return parse_short(self.answer)


def read(path: Path) -> list[Seed]:
    seeds, answer = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            answer = to_short(parse_short(line[1:-1]))
        elif answer is None:
            raise ValueError(f"{path.name}: a sentence comes before any [answer]")
        else:
            seeds.append(Seed(line, answer))
    return seeds


def write(path: Path, seeds: list[Seed], title: str) -> None:
    groups: dict[str, list[str]] = {}
    for seed in seeds:
        groups.setdefault(seed.answer, []).append(seed.text)
    lines = [f"# {line}" for line in title.splitlines()]
    for answer, texts in groups.items():
        lines += ["", f"[{answer}]", *texts]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_slots(path: Path) -> dict[str, list[str]]:
    slots: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("["):
            values = slots.setdefault(line[1:-1], [])
        elif line and not line.startswith("#"):
            values += [value.strip() for value in line.split(",")]
    return slots


def sound(text: str) -> str:
    """A rough 'how it sounds' form, so chhoti, choti and chotti look the same."""
    text = re.sub(r"[^\w\s%]", " ", text.lower())
    for old, new in (("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v"), ("ph", "f"), ("z", "j")):
        text = text.replace(old, new)
    text = re.sub(r"(?<=[bcdgjkpt])h+", "", text)  # chh, kh, dh... lose the h
    text = re.sub(r"([a-z])\1+", r"\1", text)
    text = re.sub(r"\bk(a)?r\s?d(o|e|i)\b", "karo", text)  # kar do, krdo, kar de: same request
    text = re.sub(r"\bk(a)?r(o|e|na|dena)?\b", "karo", text)
    return " ".join(text.split())


def _pieces(text: str) -> frozenset[str]:
    padded = f"  {sound(text)} "
    return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


class NearCopies:
    """Remembers sentences and says whether a new one is almost the same as any of them."""

    def __init__(self, texts: list[str], limit: float = 0.7):
        self.limit = limit
        self.known = [_pieces(text) for text in texts]

    def has(self, text: str) -> bool:
        new = _pieces(text)
        for old in self.known:
            small, big = sorted((len(new), len(old)))
            if small >= self.limit * big:  # otherwise they can't overlap enough
                same = len(new & old)
                if same >= self.limit * (len(new) + len(old) - same):
                    return True
        return False
