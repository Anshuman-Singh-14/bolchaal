"""Grows the seeds into thousands of examples.

The answer always comes from the seed. The helper model only rewrites sentences, and a
rewrite is thrown out when a detail is missing or when the helper, asked separately what
the rewrite means, doesn't come back to the seed's own actions.
"""

import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from bolchaal import logs, ollama
from bolchaal.actions import ACTIONS, BY_NAME, Step, parse_short, to_json, to_short
from bolchaal.config import HELPER, ROOT, SEEDS, Kind
from bolchaal.seeds import NearCopies, Seed, read, read_slots

LEARNED = ROOT / "personal" / "learned.txt"  # written by kardo. Git ignores it
SLOT = re.compile(r"\{([a-z_]+?)(\d?)\}")

# Spellings people mix freely. A word can turn into any other word on its line.
SPELLINGS = [
    line.split()
    for line in """
karo kro karoo
kar kr
karna krna
karke krke
kar_do krdo kardo kr_do
kar_de krde karde kr_de
band bnd bandh bund
mein me main mai
hai h hain he
hain hai h
nahi nhi nahin nai
mat mt matt
awaaz awaz aawaz avaaz awaj
badha bada badhaa
badhao badao badhaao
kam kum
chalu chaalu chaloo
chala chalaa chla
chalao chlao chalaao
kholo khol_do kholdo
khol khl
gaana gana ganna
gaane gane
chhoti choti chotti chhotti
chhota chota chotta
saaf saf
dhundo dhoondo dhundho dundo
dhund dhoond dhundh
yaad yad
dilana dilaana
dila dilaa
lagao lgao lagaao
laga lga lagaa
aur or aor
mujhe mujhko muje
alawa alava ilawa
chhod chod chhor
sab sabhi sb
baaki baki
abhi abi
thoda thora toda
thodi thori todi
phir fir
pehle pahle phle
laptop leptop laptap
computer computr kampyutar
shutdown shut_down shutdwn
restart restrt re-start
volume volum valume
brightness britness brightnes
wifi wi-fi wify
bluetooth blutooth bluetuth
hotspot hot_spot hotspt
please plz pls plss
ko ku
theek thik
""".strip().splitlines()
]
VARIANTS: dict[str, list[str]] = {}
for _words in SPELLINGS:
    VARIANTS.setdefault(_words[0], []).extend(w.replace("_", " ") for w in _words[1:])

BEFORE = ["yaar", "bhai", "arre", "suno", "please", "zara", "ok", "acha", "bro", "hey", "sun"]
BEFORE += ["oye", "abe", "are yaar", "sun na", "oye sun", "chal", "abey yaar"]
# Made-up wake words, so that a real one left in the sentence doesn't confuse the model.
BEFORE += ["oye nova", "hey robo", "sun chintu", "oye buddy", "hey nova", "oye computer"]
AFTER = ["yaar", "bhai", "please", "na", "jaldi", "zara", "plz", "ok", "bro"]

# How friends say it: "kar do" -> "kar de", "karde" or "kar", and "kholo" -> "khol".
DO = re.compile(
    r"\b(kar|laga|chala|khol|bana|badha|ghata|hata|daal|dhund|sula|rakh|rok|baja|bata) do\b"
)
SHORT = dict(
    pair.split(":")
    for pair in "karo:kar kholo:khol badhao:badha lagao:laga chalao:chala hatao:hata roko:rok "
    "bajao:baja dhundo:dhund badlo:badal sunao:suna dikhao:dikha banao:bana ghatao:ghata".split()
)
SHORTER = re.compile(rf"\b({'|'.join(SHORT)})\b")

NOT = re.compile(r"\b(mat|mt|matt|don'?t|do not|never)\b", re.I)
VAGUE = re.compile(r"\b(hope|wish|may (you|your|the)|wanna|would love|can your)\b", re.I)
# Without one of these words, a rewrite like "off karo yaar" doesn't say what to turn off.
PC = re.compile(
    r"\b(pc|laptop|computer|system|machine|windows|shut ?down|power|re(start|boot))", re.I
)
NAMED = {"shutdown": PC, "restart": PC, "start_mode": re.compile(r"\bmode\b", re.I)}
NAMED |= {
    name: re.compile(rf"\b({words})", re.I)
    for name, words in {
        "open_mail": "g?mail|e-?mail|inbox",
        "record_start": "record",
        "record_stop": "record",
        "buffer_start": "buffer|replay",
        "buffer_stop": "buffer|replay",
        "clip_save": "clip",
        "screenshot": "screen ?shot|ss\\b",
        "lock_pc": "lock",
        "volume_unmute": "unmute|mute|awaa?[zj]|sound",
    }.items()
}

# The helper sometimes swaps opening and closing, so these words must fit the answer.
CLOSING = re.compile(
    r"\b(band|bandh|bnd|close|hata\w*|off|quit|exit|kill|stop|shut|end|uda\w*|nikal\w*|nikaal"
    r"|bahar|khatam|chhod\w*|rok\w*)\b",
    re.I,
)
NEVER_CLOSING = {"open_app", "start_mode", "music_play", "resize_images", "convert_images"}
NEVER_CLOSING |= {"open_mail", "open_site", "web_search", "record_start", "buffer_start"}
MUST_CLOSE = {"close_app", "record_stop", "buffer_stop"}
NEVER_CLOSING |= {"zip_files", "set_timer", "wifi_on", "bluetooth_on", "hotspot_on"}
ORDER = re.compile(r"\b(khol\w*|chala\w*|laga\w*|band|hata\w*|open|close|start)\b", re.I)

# "Don't" and unclear commands would drown among the many others, so they are drawn more often.
# Playing something has many forms: a song, a video, on YouTube, on Spotify.
MORE = {"none, mat": 3.0, "none": 1.5, "clarify": 2.0, "music_play": 1.7, "clip_save": 1.5}


@dataclass(frozen=True)
class Example:
    text: str
    steps: list[Step]
    source: str  # "seed", "rewrite" or "extra"

    def line(self) -> str:
        return json.dumps(
            {"text": self.text, "steps": self.steps, "source": self.source}, ensure_ascii=False
        )


def values(steps: list[Step]) -> list[str]:
    """Every detail in the answer. These words must stay exactly as they are."""
    found = []
    for step in steps:
        for key, value in step.items():
            if key != "action":
                found += value if isinstance(value, list) else [value]
    return found


def choose(seed: Seed, slots: dict[str, list[str]], rng: random.Random) -> dict[str, str]:
    """Random words for the seed's slots."""
    chosen: dict[str, str] = {}
    for name, number in SLOT.findall(f"{seed.text} {seed.answer}"):
        slot = name + number
        if slot not in chosen:
            chosen[slot] = rng.choice([v for v in slots[name] if v not in chosen.values()])
    return chosen


def fill(seed: Seed, chosen: dict[str, str]) -> tuple[str, list[Step]]:
    """Put the words in the slots, the same ones in the sentence and the answer."""

    def put(text: str) -> str:
        return SLOT.sub(lambda match: chosen[match[1] + match[2]], text)

    steps = []
    for step in seed.steps:
        steps.append({k: [put(x) for x in v] if isinstance(v, list) else put(v)
                      for k, v in step.items()})  # fmt: skip
    return put(seed.text), steps


def unfill(text: str, seed: Seed, chosen: dict[str, str]) -> Seed | None:
    """Turn a rewrite back into a seed, so it can be used with many other names."""
    for slot, value in sorted(chosen.items(), key=lambda pair: -len(pair[1])):
        text = re.sub(rf"(?<![\w{{]){re.escape(value)}(?![\w}}])", f"{{{slot}}}", text, count=1)
        if f"{{{slot}}}" in seed.answer and f"{{{slot}}}" not in text:
            return None
    return Seed(text, seed.answer)


def like_you(counts: dict[str, int] | None, rng: random.Random, chance: float = 0.7) -> str | None:
    """One of your own habits, the frequent ones more often. Sometimes None, to keep variety."""
    if counts and rng.random() < chance:
        return rng.choices(list(counts), list(counts.values()))[0]
    return None


def casual(text: str, rng: random.Random, habits: dict | None = None) -> str:
    if ending := like_you((habits or {}).get("endings"), rng):
        text = DO.sub(lambda m: m[1] + ending.removeprefix("kar"), text)
    text = DO.sub(lambda m: rng.choice([f"{m[1]} de", f"{m[1]}de", m[1]]), text)
    text = re.sub(r"\b(hone|rehne|chalne) do\b", r"\1 de", text)
    return SHORTER.sub(lambda m: SHORT[m[1]], text)


def respell(text: str, steps: list[Step], rng: random.Random, habits: dict | None = None) -> str:
    """Change spellings, add small typos and filler words. Details are never touched.

    habits comes from style.py: how you type yourself.
    """
    habits = habits or {}
    kept = sorted(set(values(steps)), key=len, reverse=True)
    pattern = "|".join(rf"(?<!\w){re.escape(value)}(?!\w)" for value in kept)
    parts = re.split(f"({pattern})", text) if kept else [text]
    if rng.random() < 0.6 and not re.search(r"\baap\b", text):
        parts = [part if part in kept else casual(part, rng, habits) for part in parts]
    mine = habits.get("spellings", {})
    out = [part if part in kept else _respell_words(part, rng, mine) for part in parts]
    text = "".join(out)
    if rng.random() < 0.25:
        text = f"{like_you(habits.get('before'), rng) or rng.choice(BEFORE)} {text}"
    if rng.random() < 0.15:
        word = like_you(habits.get("after"), rng) or rng.choice(AFTER)
        text = f"{text.rstrip('.?!')} {word}"
    if rng.random() < 0.1 and text[0].isalpha() and not text.startswith(tuple(kept) or ("\0",)):
        text = text[0].upper() + text[1:]
    return text


def _respell_words(part: str, rng: random.Random, mine: dict[str, dict[str, int]]) -> str:
    def change(match: re.Match) -> str:
        word = match[0]
        if yours := like_you(mine.get(word), rng, 0.5):
            return yours
        if word in VARIANTS and rng.random() < 0.25:
            return rng.choice(VARIANTS[word])
        if len(word) >= 5 and rng.random() < 0.05:
            at = rng.randrange(1, len(word) - 1)
            return rng.choice(
                [
                    word[:at] + word[at + 1 :],  # a letter missing
                    word[:at] + word[at] + word[at:],  # a letter twice
                    word[:at] + word[at + 1] + word[at] + word[at + 2 :],  # two swapped
                ]
            )
        return word

    return re.sub(r"[a-z-]+", change, part)


# --- rewriting with the helper model ---

REWRITE = """You write how young Indians type to their computer in casual Hinglish (Hindi in \
English letters, mixed with English).
Write {count} different ways to say this command. {style}
Keep exactly the same meaning and add no new request. Don't just move the words around: use \
other verbs and other sentences. Don't start with tu, tum or aap. Give no \
reasons. Use Roman letters only.
{keep}
Command: {text}
It means: {meaning}
Write one per line. No numbers, no quotes, no explanation."""

STYLES = [
    "Talk like to a close friend, with verbs like karde, laga de, khol na.",
    "Be blunt and lazy, like texting a friend: band kar, khol, hata de.",
    "Be very short, two to five words each, with verbs like kar, laga, hata.",
    "Mix in more English words, like students do: open kar, close karde.",
    "Use 'tum' forms like kar do, laga do.",
    "Write plain simple English instead of Hinglish.",
]


CHECK_EXAMPLES = {
    "raat ko 10 baje system off ho jana chahiye": ["shutdown"],
    "word aur excel dono hata do": ["close_app", "close_app"],
    "paint ke alawa sab hatao aur sound band": ["close_all_except", "volume_mute"],
    "photos chhoti karke zip kar do": ["resize_images", "zip_files"],
    "pankha chala do": ["none"],
    "system off mat karna": ["none"],
    "aaj mausam accha hai": ["none"],
    "band karo": ["clarify"],
    "yt pe lofi laga de": ["music_play"],
    "wo kill clip kar le": ["clip_save"],
    "obs khol ke replay buffer laga": ["open_app", "buffer_start"],
    "recording rok de": ["record_stop"],
    "google pe ipl score dekh": ["web_search"],
}
CHECK = "\n".join(
    [
        "Which actions does the user's Hinglish or English command ask for? Reply only with a "
        "JSON list of action names, one for each app or step, in order. A time or delay is not an "
        "extra action. Things that are not on this PC, like a fan or a TV, are none. Actions:",
        *(f"- {action.name}: {action.help}" for action in ACTIONS),
        "Examples:",
        *(f"{text} -> {json.dumps(names)}" for text, names in CHECK_EXAMPLES.items()),
    ]
)


def rewrites(text: str, steps: list[Step], count: int, seed: int) -> list[str]:
    """Ask the helper for new ways to say it, and keep only those that still mean the same."""
    exact = values(steps)
    keep = "Copy these words exactly: " + ", ".join(f'"{v}"' for v in exact) if exact else ""
    style = STYLES[seed % len(STYLES)]
    prompt = REWRITE.format(count=count, style=style, keep=keep, text=text, meaning=to_json(steps))
    reply = ollama.ask(HELPER, prompt, temperature=0.9, seed=seed, num_predict=250, num_ctx=2048)
    texts = [re.sub(r"^\W*(\w[.)]\s+)?", "", line).strip(" \"'") for line in reply.splitlines()]
    texts = list(dict.fromkeys(texts))[:count]
    kept, dropped = [], {}
    for new in texts:
        if not looks_right(new, text, steps):
            dropped[new] = "looks wrong"
        elif not same(new, steps):
            dropped[new] = "other meaning"
        else:
            kept.append(new)
    logs.channel("data").info("rewritten", text=text, steps=steps, kept=kept, dropped=dropped)
    return kept


def looks_right(new: str, old: str, steps: list[Step]) -> bool:
    """Quick checks that need no model."""
    if not 2 <= len(new) <= 150 or not new.isascii() or new.lower() == old.lower():
        return False
    if re.search(r"\b(switch|turn|shut|close|open|start|stop) (it|this|that)\b", new.lower()):
        return False  # without a name it is unclear, and must not teach a clear answer
    if VAGUE.search(new) or re.match(r"(tu|tum|aap)\b", new, re.I):
        return False  # a wish is not a command, and the helper's "tu ..." lines sound wrong
    if NOT.search(new) and steps[0]["action"] not in ("none", "cancel_power", "close_all_except"):
        return False  # "mat" turns the meaning around
    if any(not NAMED[s["action"]].search(new) for s in steps if s["action"] in NAMED):
        return False
    left = new
    for value in values(steps):
        if value not in left:
            return False
        left = left.replace(value, " ", 1)
    names = {step["action"] for step in steps}
    if names & MUST_CLOSE and not CLOSING.search(left):
        return False
    if names <= NEVER_CLOSING and CLOSING.search(left) and not CLOSING.search(old):
        return False
    if names == {"none"} and ORDER.search(left) and not ORDER.search(old):
        return False  # talk that became an order
    old_numbers = re.findall(r"\d+", old)
    return all(number in old_numbers for number in re.findall(r"\d+", left))


def same(text: str, steps: list[Step]) -> bool:
    """Ask the helper, without showing the answer, which actions the rewrite asks for."""
    names = {"type": "array", "items": {"enum": list(BY_NAME)}, "minItems": 1, "maxItems": 4}
    reply = ollama.ask(
        HELPER, text, system=CHECK, format=names, temperature=0, num_predict=60, num_ctx=2048
    )
    try:
        found = json.loads(reply)
    except ValueError:
        return False
    wanted = [step["action"] for step in steps]
    # The helper likes to add a timer for a delay, and to open the apps that should stay open.
    if any("when" in step for step in steps) and "set_timer" not in wanted:
        found = [name for name in found if name != "set_timer"]
    if "close_all_except" in wanted and "open_app" not in wanted:
        found = [name for name in found if name != "open_app"]
    return found == wanted


def batches(lengths: list[int], size: int, seed: str) -> list[list[int]]:
    """Every example once, in random groups of a similar length, so little is wasted on padding.

    The same seed gives the same groups, so a stopped round can go on exactly.
    """
    dice = random.Random(seed)
    order = list(range(len(lengths)))
    dice.shuffle(order)
    groups = []
    for at in range(0, len(order), 16 * size):
        near = sorted(order[at : at + 16 * size], key=lambda i: lengths[i])
        groups += [near[i : i + size] for i in range(0, len(near), size)]
    dice.shuffle(groups)
    return groups


# --- building the sets ---


def exam(kind: Kind, config: dict) -> list[Seed]:
    """Practice never touches the real exam. It borrows lines from validation instead."""
    if not kind.practice:
        return read(SEEDS / "exam.txt")
    return _shuffled_validation()[: config["exam"]]


def validation(kind: Kind, config: dict) -> list[Seed]:
    if not kind.practice:
        return read(SEEDS / "validation.txt")
    return _shuffled_validation()[config["exam"] :][: config["validation"]]


def _shuffled_validation() -> list[Seed]:
    seeds = read(SEEDS / "validation.txt")
    random.Random(1).shuffle(seeds)
    return seeds


def held_out() -> list[str]:
    return [s.text for name in ("exam", "validation") for s in read(SEEDS / f"{name}.txt")]


def load(path: Path) -> list[Example]:
    """Reads examples. A line cut off by a crash is skipped."""
    examples = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                examples.append(Example(**json.loads(line)))
            except (ValueError, TypeError):
                continue
    return examples


def save(path: Path, examples: list[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(e.line() + "\n" for e in examples), encoding="utf-8")
    temporary.replace(path)


class Job(NamedTuple):
    """One sentence for the helper to rewrite."""

    id: str
    text: str
    steps: list[Step]
    seed: Seed | None = None
    chosen: dict[str, str] | None = None


def ask_for_rewrites(
    jobs: list[Job],
    path: Path,
    count: int,
    on_step: Callable[[int], None],
) -> dict[str, list[Example]]:
    """Runs the jobs. Finished ones are in the file and are not redone."""
    done: dict[str, list[Example]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                done[item["id"]] = [Example(t, item["steps"], "rewrite") for t in item["texts"]]
            except (ValueError, KeyError):
                continue
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write("\n")  # so a half-written last line can't spoil the next one
        for number, (id, text, steps, *_) in enumerate(jobs, 1):
            if id not in done:
                texts = rewrites(text, steps, count, seed=int(_hash(id)[:6], 16))
                file.write(json.dumps({"id": id, "steps": steps, "texts": texts}) + "\n")
                file.flush()
                done[id] = [Example(t, steps, "rewrite") for t in texts]
            on_step(number)
    return done


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def rewrite_jobs(seeds: list[Seed], slots: dict, fills: int, tag: str) -> list[Job]:
    jobs = []
    for seed in seeds:
        # Rewriting an unclear request usually makes it clear, so those only get respelled.
        # And a rewritten "mat" easily loses its "mat".
        if seed.answer == "clarify" or (seed.answer == "none" and NOT.search(seed.text)):
            continue
        for number in range(fills if SLOT.search(seed.text) else 1):
            id = _hash(f"{tag}|{number}|{seed.text}|{seed.answer}")[:16]
            chosen = choose(seed, slots, random.Random(id))
            jobs.append(Job(id, *fill(seed, chosen), seed, chosen))
    return jobs


def with_slots(jobs: list[Job], done: dict[str, list[Example]]) -> list[Seed | Example]:
    """The rewrites, with their names taken out again where that works."""
    return [
        unfill(example.text, job.seed, job.chosen) or example
        for job in jobs
        for example in done[job.id]
    ]


def group(item: Seed | Example) -> str:
    name = "+".join(step["action"] for step in item.steps)
    return "none, mat" if name == "none" and NOT.search(item.text) else name


def mix(
    seeds: list[Seed],
    rewritten: list[Seed | Example],
    slots: dict,
    total: int,
    rng: random.Random,
    source: str,
    avoid: set[str] = frozenset(),
    habits: dict | None = None,
) -> list[Example]:
    """Draws examples until there are enough, spread over all kinds of answers."""
    groups: dict[str, list[Seed | Example]] = {}
    for item in [*seeds, *rewritten]:
        groups.setdefault(group(item), []).append(item)
    names = list(groups)
    weights = [math.sqrt(len(groups[name])) * MORE.get(name, 1) for name in names]
    by_hand = set(seeds)
    blocked = NearCopies(held_out())
    seen, found = set(avoid), []
    for _ in range(total * 20):  # small groups run out of new sentences, so don't try forever
        if len(found) == total:
            break
        items = groups[rng.choices(names, weights)[0]]
        # Sentences written by a person sound more natural, so they get most of the places.
        written = [item for item in items if isinstance(item, Seed) and item in by_hand]
        item = rng.choice(written if written and rng.random() < 0.6 else items)
        if isinstance(item, Seed):
            if "why" in slots and "{why}" not in item.text and rng.random() < 0.08:
                item = Seed(f"{{why}}, {item.text}", item.answer)  # people often say why first
            text, steps = fill(item, choose(item, slots, rng))
            where = source
        else:
            text, steps, where = item.text, item.steps, item.source
        text = respell(text, steps, rng, habits)
        if text.lower() not in seen and not blocked.has(text):
            seen.add(text.lower())
            found.append(Example(text, steps, where))
    return found


def learned(kind: Kind) -> list[Seed]:
    """Your corrections and usual commands from kardo. Never anything close to the exam."""
    if kind.practice or not LEARNED.exists():
        return []
    blocked, found, answer = NearCopies(held_out()), [], None
    for line in map(str.strip, LEARNED.read_text(encoding="utf-8").splitlines()):
        if line.startswith("[") and line.endswith("]"):
            try:
                answer = to_short(parse_short(line[1:-1]))
            except ValueError:
                answer = None  # an action that this version doesn't know
        elif line and answer and not line.startswith("#") and "{" not in line:
            seed = Seed(line, answer)
            if all(value in line for value in values(seed.steps)) and not blocked.has(line):
                found.append(seed)
    return list(dict.fromkeys(found))


def with_learned(
    examples: list[Example], mine: list[Seed], total: int, rng: random.Random, habits: dict | None
) -> list[Example]:
    """Each of your own sentences, in a few spellings. At most a tenth of all examples."""
    seen, new = {example.text.lower() for example in examples}, []
    blocked = NearCopies(held_out())
    for copy in range(8):
        for seed in mine:
            text = respell(seed.text, seed.steps, rng, habits) if copy else seed.text
            if text.lower() not in seen and len(new) < total // 10 and not blocked.has(text):
                seen.add(text.lower())
                new.append(Example(text, seed.steps, "yours"))
    return examples + new


def your_habits(kind: Kind) -> dict | None:
    from bolchaal import style  # style.py needs the spellings above

    return None if kind.practice else style.load()


def generate(kind: Kind, config: dict, progress, heat) -> list[Example]:
    """Makes the first training set, or loads it if it is already there."""
    path = kind.data / "train.jsonl"
    if path.exists():
        return load(path)
    sizes = config["data"]
    slots = read_slots(SEEDS / "slots.txt")
    mine = learned(kind)
    seeds = list(dict.fromkeys([*read(SEEDS / "train.txt"), *mine]))
    to_rewrite = seeds
    if "seeds" in sizes:
        to_rewrite = random.Random(2).sample(seeds, sizes["seeds"])
    jobs = rewrite_jobs(to_rewrite, slots, sizes["fills_per_seed"], "first")
    progress.stage("generate", "Writing new ways to say each command.", len(jobs))
    done = ask_for_rewrites(
        jobs, kind.data / "rewrites.jsonl", sizes["rewrites"], _step(progress, heat)
    )
    rewritten = with_slots(jobs, done)
    rng, habits = random.Random(3), your_habits(kind)
    examples = mix(seeds, rewritten, slots, sizes["examples"], rng, "seed", habits=habits)
    examples = with_learned(examples, mine, sizes["examples"], rng, habits)
    save(path, examples)
    progress.event("metric", name="training_examples", value=len(examples))
    ollama.unload()
    return examples


def generate_extra(
    kind: Kind, config: dict, round: int, weak: list[str], old: list[Example], progress, heat
) -> list[Example]:
    """New examples for the weak types. Made from training seeds only, never from validation.

    weak holds action groups like "close_app" or "resize_images+zip_files".
    """
    path = kind.data / f"extra-{round}.jsonl"
    if path.exists():
        return load(path)
    sizes = config["data"]
    slots = read_slots(SEEDS / "slots.txt")
    names = {name for group in weak for name in group.split("+")}
    seeds = [
        seed for seed in read(SEEDS / "train.txt") if names & {s["action"] for s in seed.steps}
    ]
    if not seeds:
        return []
    rng = random.Random(100 + round)
    chosen = rng.sample(seeds, min(len(seeds), sizes["extra_per_round"] // 10))
    jobs = rewrite_jobs(chosen, slots, 1, f"extra-{round}")
    progress.stage("generate", "Writing more examples of what it gets wrong.", len(jobs))
    done = ask_for_rewrites(
        jobs, kind.data / f"extra-{round}-rewrites.jsonl", sizes["rewrites"], _step(progress, heat)
    )
    rewritten = with_slots(jobs, done)
    avoid = {example.text.lower() for example in old}
    found = mix(
        seeds, rewritten, slots, sizes["extra_per_round"], rng, "extra", avoid, your_habits(kind)
    )
    save(path, found)
    ollama.unload()
    return found


def _step(progress, heat) -> Callable[[int], None]:
    def step(number: int) -> None:
        progress.step(number)
        heat.check()

    return step


def without_near_copies(examples: list[Example]) -> list[Example]:
    """Checked again before every training, because the exam may have been edited since."""
    blocked = NearCopies(held_out())
    return [example for example in examples if not blocked.has(example.text)]


def fingerprint(paths: Iterator[Path] | list[Path]) -> str:
    total = hashlib.sha256()
    for path in paths:
        total.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return total.hexdigest()[:16]
