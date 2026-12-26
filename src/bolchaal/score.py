"""Marks the model's answers.

An answer is right only if every action and every detail is right. A normal mistake costs 1.
A risky mistake (a power, close or clean-up step that wasn't asked for, or with wrong
details) costs RISKY_COST. The score is 100 minus the average cost in percent, at least 0.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

from bolchaal.actions import BY_NAME, Step, to_short

RISKY_COST = 5


@dataclass
class Mistake:
    text: str
    expected: str
    got: str
    risky: bool
    kind: str  # like "close_app -> shutdown", or "shutdown: details"


@dataclass
class Result:
    total: int
    right: int
    right_actions: int
    mistakes: list[Mistake] = field(default_factory=list)

    @property
    def risky(self) -> int:
        return sum(mistake.risky for mistake in self.mistakes)

    @property
    def accuracy(self) -> float:
        return round(100 * self.right / self.total, 1)

    @property
    def score(self) -> float:
        cost = sum(RISKY_COST if mistake.risky else 1 for mistake in self.mistakes)
        return round(max(0.0, 100 - 100 * cost / self.total), 1)

    def kinds(self) -> list[tuple[str, int]]:
        return Counter(mistake.kind for mistake in self.mistakes).most_common()

    def summary(self) -> dict:
        return {
            "score": self.score,
            "accuracy": self.accuracy,
            "actions_right": round(100 * self.right_actions / self.total, 1),
            "risky": self.risky,
            "total": self.total,
            "kinds": self.kinds(),
        }


def _tidy(value: object) -> object:
    if isinstance(value, list):
        return sorted(_tidy(v) for v in value)  # the order of apps to keep doesn't matter
    text = " ".join(re.sub(r"[^\w\s%:.]", " ", str(value).lower()).split()).strip(".")
    return re.sub(r"^(ye|yeh|wo|woh|vo|mera|meri|mere|my|the|these|that)\s+(?=\S)", "", text)


def _tidy_step(step: Step) -> dict:
    return {key: _tidy(value) for key, value in step.items()}


def mark(texts: list[str], expected: list[list[Step]], got: list[list[Step] | None]) -> Result:
    result = Result(total=len(texts), right=0, right_actions=0)
    for text, want, have in zip(texts, expected, got, strict=True):
        want_tidy = [_tidy_step(step) for step in want]
        have_tidy = [_tidy_step(step) for step in have or []]
        want_names = [step["action"] for step in want]
        have_names = [step["action"] for step in have or []]
        result.right_actions += want_names == have_names
        if want_tidy == have_tidy:
            result.right += 1
            continue
        risky = any(BY_NAME[s["action"]].risky and s not in want_tidy for s in have_tidy)
        if want_names == have_names:
            kind = f"{'+'.join(want_names)}: details"
        else:
            kind = f"{'+'.join(want_names)} -> {'+'.join(have_names) or 'broken answer'}"
        shown = to_short(have) if have else "(broken answer)"
        result.mistakes.append(Mistake(text, to_short(want), shown, risky, kind))
    return result
