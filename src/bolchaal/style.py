"""Learns how you type from exported WhatsApp chats in personal/. Everything stays on this PC.

It only counts words from the fixed lists here and in data.py, so no message, name or number can
end up in the result. Only your own messages are counted.
"""

import re
import tomllib
import zipfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from bolchaal.config import ROOT
from bolchaal.data import VARIANTS
from bolchaal.guard import Trouble

FOLDER = ROOT / "personal"
FILE = FOLDER / "style.toml"
LEAST = 3  # something you wrote less often is not a habit

# "27/12/26, 1:16 pm - Name: text" on Android and "[27/12/26, 1:16:05 PM] Name: text" on iPhone.
LINE = re.compile(
    r"[\u200e\u200f\ufeff]*\[?\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4},?\s"
    r"\d{1,2}[:.]\d{2}(?:[:.]\d{2})?(?:\s?[ap]\.?\s?m\.?)?(?:\]|\s-)\s(.*)",
    re.I,
)
EDITED = re.compile(r"\s*<[^<>]*>\s*$")  # "<This message was edited>" and "<Media omitted>"

BEFORE = set(
    "yaar yar yr yrr bhai bhaii bhay bro broo bruh dude abe abey oye oy oi arre arey are "
    "sun suno sunn chal chalo acha accha achha ok okay please plz pls plss zara".split()
)
AFTER = (BEFORE | {"na", "naa", "jaldi"}) - {"sun", "suno", "sunn", "chal", "chalo", "are"}
ENDING = re.compile(
    r"\b(?:kar|kr|laga|chala|khol|bana|badha|hata|daal|rakh|rok|baja|bata)"
    r"(?:( ?(?:do|de|dena|diyo|dio|dijiye))\b|$)"
)
# These are English words too, so they only count in a message that has a Hindi word.
ENGLISH = {"me", "he", "main", "or", "h", "are", "laptop", "computer", "shutdown", "shut down"}
ENGLISH |= {"restart", "volume", "brightness", "wifi", "wi-fi", "bluetooth", "hotspot"}
ENGLISH |= {"please", "plz", "pls", "plss", "re-start", "hot spot"}
SPELLINGS = {head: [head, *forms] for head, forms in VARIANTS.items() if "_" not in head}
HINDI = {form for forms in SPELLINGS.values() for form in forms} - ENGLISH


def parse(text: str) -> list[tuple[str, str]]:
    """Every message as (who, what). Notes from WhatsApp itself have no name and are skipped."""
    messages, open_message = [], False
    for line in text.splitlines():
        if match := LINE.match(line):
            who, colon, what = match[1].partition(": ")
            open_message = bool(colon)
            if colon:
                messages.append((who.strip("\u200e\u200f~\u202f "), what))
        elif open_message:  # the next line of a long message
            who, what = messages[-1]
            messages[-1] = (who, f"{what}\n{line}")
    return messages


def chats(folder: Path) -> list[list[tuple[str, str]]]:
    """All exported chats in the folder. Other text files have no such lines and are skipped."""
    texts = [path.read_bytes() for path in sorted(folder.glob("*.txt"))]
    for path in sorted(folder.glob("*.zip")):
        try:
            with zipfile.ZipFile(path) as file:
                texts += [file.read(name) for name in file.namelist() if name.endswith(".txt")]
        except zipfile.BadZipFile:
            print("Skipped a damaged .zip file.")
    found = [parse(text.decode("utf-8", errors="replace")) for text in texts]
    return [chat for chat in found if chat]


def people(found: list[list[tuple[str, str]]]) -> list[tuple[str, int]]:
    """Names and message counts. You are in every chat, so your name is near the top."""
    in_chats = Counter(who for chat in found for who in {who for who, _ in chat})
    sent = Counter(who for chat in found for who, _ in chat)
    return sorted(sent.items(), key=lambda pair: (-in_chats[pair[0]], -pair[1]))


def learn(messages: Iterable[str]) -> dict:
    """Counts fillers, ways to end a request, and spellings."""
    before, after, endings, spelled = Counter(), Counter(), Counter(), Counter()
    for message in messages:
        for line in EDITED.sub("", message).lower().splitlines():
            if "http" in line:
                continue
            words = re.findall(r"[a-z-]+", line)
            if not words:
                continue
            forms = words + [" ".join(pair) for pair in zip(words, words[1:], strict=False)]
            hindi = not HINDI.isdisjoint(forms)
            spelled.update(form for form in forms if hindi or form not in ENGLISH)
            if len(words) > 1:
                before.update({words[0]} & BEFORE if hindi or words[0] not in ENGLISH else ())
                after.update({words[-1]} & AFTER)
            endings.update(f"kar{ending or ''}" for ending in ENDING.findall(" ".join(words)))
    habits = {"before": _often(before), "after": _often(after), "endings": _often(endings)}
    spellings = {
        head: _often(Counter({form: spelled[form] for form in forms}))
        for head, forms in SPELLINGS.items()
    }
    return habits | {"spellings": {head: forms for head, forms in spellings.items() if forms}}


def _often(counts: Counter) -> dict[str, int]:
    return {word: count for word, count in counts.most_common() if count >= LEAST}


def save(habits: dict) -> None:
    lines = [
        "# How you type, counted from your chats. The numbers say how often you wrote it.",
        "# Delete any line you don't want, or add your own words. Used by the next generate.",
    ]
    tables = {name: habits[name] for name in ("before", "after", "endings")}
    tables |= {f"spellings.{head}": forms for head, forms in habits["spellings"].items()}
    for name, counts in tables.items():
        lines += ["", f"[{name}]", *(f'"{word}" = {count}' for word, count in counts.items())]
    FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load() -> dict | None:
    """Your habits, or None if you haven't made the list."""
    if not FILE.exists():
        return None
    try:
        habits = tomllib.loads(FILE.read_text(encoding="utf-8-sig"))
        tables = [habits.get(name, {}) for name in ("before", "after", "endings")]
        tables += habits.get("spellings", {}).values()
        good = all(type(n) is int and n > 0 for table in tables for n in table.values())
        good = good and all(ending.startswith("kar") for ending in habits.get("endings", {}))
    except (ValueError, AttributeError):
        good = False
    if not good:
        raise Trouble(r"personal\style.toml has a mistake in it. Fix it, or run: .\bolchaal style")
    return habits


def run() -> None:
    found = chats(FOLDER)
    if not found:
        raise Trouble(
            "No exported chat found. On your phone: open a chat, More, Export chat, Without media."
            "\nThen put the file in the personal folder."
        )
    names = people(found)[:15]
    print(f"Found {len(found)} chats with {sum(map(len, found))} messages. Which name is yours?\n")
    for number, (who, count) in enumerate(names, 1):
        print(f"  {number}  {who}  ({count} messages)")
    reply = input("\nType the number: ").strip()
    if reply not in map(str, range(1, len(names) + 1)):
        raise Trouble("That is not one of the numbers. Nothing was saved.")
    me = names[int(reply) - 1][0]
    if FILE.exists():
        question = r"Replace your old list, personal\style.toml? (yes/no) "
        if input(question).strip().lower() not in ("yes", "y"):
            return
    habits = learn(what for chat in found for who, what in chat if who == me)
    save(habits)
    show(habits)


def show(habits: dict) -> None:
    def top(counts: dict) -> str:
        return ", ".join(f"{word} ({count})" for word, count in list(counts.items())[:8]) or "-"

    print(f"\nYou start with:  {top(habits['before'])}")
    print(f"You end with:    {top(habits['after'])}")
    print(f"You ask like:    {top(habits['endings'])}")
    print(f"Spellings:       {len(habits['spellings'])} words")
    print("\nSaved in personal\\style.toml. Look through it and delete what you don't want.")
    print("It is used the next time you make training data: .\\bolchaal generate --again")
