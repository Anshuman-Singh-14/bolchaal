import json
import random

import pytest

from bolchaal import data, ollama
from bolchaal.actions import BY_NAME, parse_short
from bolchaal.config import PRACTICE, REAL, SEEDS, load
from bolchaal.data import (
    NOT,
    SLOT,
    Example,
    Job,
    choose,
    fill,
    held_out,
    looks_right,
    mix,
    respell,
    unfill,
    values,
)
from bolchaal.seeds import NearCopies, Seed, read, read_slots, sound, write

SETS = {name: read(SEEDS / f"{name}.txt") for name in ("train", "validation", "exam")}
SLOTS = read_slots(SEEDS / "slots.txt")


@pytest.mark.parametrize("name", SETS)
def test_seeds_cover_all_actions_without_repeats(name):
    seeds = SETS[name]
    covered = {step["action"] for seed in seeds for step in seed.steps}
    # The published exam can be older than the newest actions. The others can't.
    assert covered == set(BY_NAME) or (name == "exam" and covered < set(BY_NAME))
    assert len({seed.text for seed in seeds}) == len(seeds)


@pytest.mark.parametrize("name", ["validation", "exam"])
def test_details_are_copied_from_the_sentence(name):
    for seed in SETS[name]:
        assert not SLOT.search(seed.text)
        for value in values(seed.steps):
            assert value in seed.text


def test_every_filled_seed_has_its_details():
    rng = random.Random(0)
    for seed in SETS["train"]:
        text, steps = fill(seed, choose(seed, SLOTS, rng))
        assert "{" not in text + str([values(steps)])
        for value in values(respelled := steps):
            assert value in respell(text, respelled, rng)


def test_the_three_sets_share_no_near_copies():
    exam = NearCopies([s.text for s in SETS["exam"]])
    validation = NearCopies([s.text for s in SETS["validation"]])
    assert not [s.text for s in SETS["train"] + SETS["validation"] if exam.has(s.text)]
    assert not [s.text for s in SETS["train"] if validation.has(s.text)]


def test_what_kardo_learned_is_used_but_never_near_the_exam():
    held = SETS["exam"][0]
    lines = ["[clip_save]", "maar de clip bhai jaldi", "[explode]", "boom boom", f"[{held.answer}]"]
    lines += [held.text, "[music_play what=kesariya]", "koi gaana laga"]
    data.LEARNED.write_text("# title\n" + "\n".join(lines), encoding="utf-8")
    mine = data.learned(REAL)
    assert mine == [Seed("maar de clip bhai jaldi", "clip_save")]
    assert data.learned(PRACTICE) == []
    old = [Example("x", [], "seed")]
    found = data.with_learned(old, mine, 1000, random.Random(1), None)
    assert found[1].text == mine[0].text and 1 < len(found) <= 9
    assert len({e.text.lower() for e in found}) == len(found)


def test_spellings_sound_the_same():
    assert sound("chhoti") == sound("choti") == sound("chotti")
    assert NearCopies(["ye photos chhoti kar do"]).has("Ye photos choti krdo!")
    assert not NearCopies(["pc band karo"]).has("chrome band karo")


def test_mixed_data_is_unique_and_not_held_out():
    exam_line = Example(SETS["exam"][0].text, SETS["exam"][0].steps, "rewrite")
    found = mix(SETS["train"], [exam_line] * 50, SLOTS, 500, random.Random(1), "seed")
    texts = [e.text.lower() for e in found]
    assert len(texts) == len(set(texts)) == 500
    blocked = NearCopies(held_out())
    assert not any(blocked.has(text) for text in texts)


def test_practice_never_uses_the_exam_and_its_sets_dont_overlap():
    config = load(PRACTICE)
    exam = {s.text for s in data.exam(PRACTICE, config)}
    validation = {s.text for s in data.validation(PRACTICE, config)}
    assert not exam & {s.text for s in SETS["exam"]}
    assert exam and validation and not exam & validation
    assert PRACTICE.data != REAL.data and PRACTICE.models != REAL.models
    assert PRACTICE.model_name != REAL.model_name


STEPS = parse_short("shutdown when=10 min baad")


@pytest.mark.parametrize(
    "new, good",
    [
        ("laptop 10 min baad off kar dena", True),
        ("laptop off kar dena", False),  # lost the time
        ("10 min baad ya 20 min baad off karo", False),  # a new number
        ("१० 10 min baad बंद करो", False),
        ("switch it off 10 min baad", False),  # which thing?
        ("10 min baad pc band karo", False),  # not a rewrite
        ("laptop 10 min baad off mat karna", False),  # the opposite
        ("10 min baad off karo yaar", False),  # off what?
        ("hope the laptop is off 10 min baad", False),  # not a command
    ],
)
def test_quick_checks_on_rewrites(new, good):
    assert looks_right(new, "10 min baad pc band karo", STEPS) == good


def test_rewrites_that_change_the_meaning_are_thrown_out(monkeypatch):
    def helper(model, prompt, system=None, **_):
        if system is None:
            return "1. 10 min baad so ja pc\n- 10 min baad off ho ja pc"
        action = "sleep" if "so ja" in prompt else "shutdown"
        return json.dumps([action])

    monkeypatch.setattr(ollama, "ask", helper)
    kept = data.rewrites("10 min baad pc band karo", STEPS, 2, seed=1)
    assert kept == ["10 min baad off ho ja pc"]


def test_the_helpers_usual_extras_are_allowed(monkeypatch):
    monkeypatch.setattr(ollama, "ask", lambda *_, **__: '["set_timer", "shutdown"]')
    assert data.same("10 min baad pc band karo", STEPS)
    assert not data.same("pc band karo", parse_short("shutdown"))


def test_rewriting_goes_on_after_a_crash(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(data, "rewrites", lambda text, *_, **__: asked.append(text) or ["new"])
    jobs = [Job("a", "one", STEPS), Job("b", "two", STEPS)]
    path = tmp_path / "rewrites.jsonl"
    data.ask_for_rewrites(jobs[:1], path, 1, lambda _: None)
    with path.open("a") as file:
        file.write('{"id": "b", "ste')  # cut off by the crash
    done = data.ask_for_rewrites(jobs, path, 1, lambda _: None)
    assert asked == ["one", "two"] and set(done) == {"a", "b"}
    data.ask_for_rewrites(jobs, path, 1, lambda _: None)
    assert asked == ["one", "two"]


def test_seed_files_can_be_written_and_read_again(tmp_path):
    seeds = [Seed("chrome kholo", "open_app app=chrome"), Seed("hello", "none")]
    write(tmp_path / "x.txt", seeds, "Title\nMore")
    assert read(tmp_path / "x.txt") == seeds


def test_batches_hold_every_example_once_and_waste_little():
    lengths = [30 + i * 7 % 50 for i in range(1001)]
    groups = data.batches(lengths, 16, "1-0")
    assert sorted(i for group in groups for i in group) == list(range(1001))
    assert len(groups) == 63 and sorted(map(len, groups))[:2] == [9, 16]
    assert groups == data.batches(lengths, 16, "1-0") != data.batches(lengths, 16, "1-1")
    padded = sum(max(lengths[i] for i in group) * len(group) for group in groups)
    assert padded < 1.1 * sum(lengths)


def test_rewrites_can_be_used_with_other_names():
    seed = Seed("{app1} band karke {app2} khol", "close_app app={app1} ; open_app app={app2}")
    chosen = {"app1": "vs code", "app2": "code"}
    new = unfill("vs code hata ke code laga", seed, chosen)
    assert new == Seed("{app1} hata ke {app2} laga", seed.answer)
    assert fill(new, chosen)[0] == "vs code hata ke code laga"
    assert unfill("vs code hata de", seed, chosen) is None


def test_enough_mat_and_unclear_commands_in_a_casual_tone():
    found = mix(SETS["train"], [], SLOTS, 3000, random.Random(1), "seed")
    mat = [e for e in found if NOT.search(e.text) and e.steps == [{"action": "none"}]]
    assert len(mat) > 150
    assert sum(e.steps == [{"action": "clarify"}] for e in found) > 90
    assert sum("oye" in e.text.lower() for e in found) > 50


def test_rewrites_that_swap_opening_and_closing_are_dropped():
    both = parse_short("open_app app=word ; close_app app=paint")
    assert data.looks_right("word khol, paint hata", "word khol do aur paint band karo", both)
    assert not data.looks_right("word laga de paint khol", "word khol do aur paint band karo", both)
    pictures = parse_short("convert_images files=pics format=png")
    assert not data.looks_right("hatao pics png", "pics ki png bana", pictures)
    talk = parse_short("none")
    assert not data.looks_right("garmi hai, khol de", "aaj bahut garmi hai", talk)


def test_a_reason_never_changes_the_answer():
    seeds = [Seed("{app} khol", "open_app app={app}")]
    slots = {"app": [f"app{n}" for n in range(300)], "why": ["der ho rahi hai"]}
    found = data.mix(seeds, [], slots, 200, random.Random(1), "seed")
    with_reason = [e for e in found if "der ho rahi hai" in e.text.lower()]
    assert with_reason
    assert all(e.steps[0]["app"] in e.text for e in with_reason)


@pytest.mark.parametrize(
    "new, old, answer, good",
    [
        ("yaar clip bana le", "clip kar", "clip_save", True),
        ("yaar save kar le", "clip kar", "clip_save", False),  # save what?
        ("recording rok na", "recording band kar", "record_stop", True),
        ("recording laga na", "recording band kar", "record_stop", False),
        ("recording band karde", "record kar", "record_start", False),
        ("gaana laga de ilahi", "yt pe ilahi laga", "music_play what=ilahi where=yt", False),
        ("yt khol ke ilahi baja", "yt pe ilahi laga", "music_play what=ilahi where=yt", True),
    ],
)
def test_rewrites_of_media_and_recording(new, old, answer, good):
    assert looks_right(new, old, parse_short(answer)) == good
