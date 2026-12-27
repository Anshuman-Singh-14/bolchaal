"""All chats here are made up."""

import random
import zipfile

import pytest

from bolchaal import data, style
from bolchaal.actions import parse_short
from bolchaal.config import PRACTICE, REAL
from bolchaal.guard import Trouble

ANDROID = """27/12/26, 1:16\u202fpm - Messages and calls are end-to-end encrypted.
27/12/26, 1:16\u202fpm - Asha: bhai ye krde
27/12/26, 13:17 - Ravi K: yaar tum mat karo: samjhe
aur ye dusri line
27/12/26, 13:18 - Asha: <Media omitted>
"""
IPHONE = """\u200e[27/12/26, 1:16:05\u202fPM] Asha: oye chrome band kr de
[27.12.2026, 13:16:09] ~\u202fMo: \u200eimage omitted
"""


def test_both_phones_formats_are_read():
    assert style.parse(ANDROID) == [
        ("Asha", "bhai ye krde"),
        ("Ravi K", "yaar tum mat karo: samjhe\naur ye dusri line"),
        ("Asha", "<Media omitted>"),
    ]
    assert [who for who, _ in style.parse(IPHONE)] == ["Asha", "Mo"]


def test_habits_are_counted_and_nothing_private_is_kept():
    habits = style.learn(["bhai Suresh ka 9876543210 number save krde yaar"] * 3 + ["oye sun na"])
    assert habits["before"] == {"bhai": 3}
    assert habits["after"] == {"yaar": 3}
    assert habits["endings"] == {"karde": 3}
    style.save(habits)
    saved = style.FILE.read_text(encoding="utf-8").lower()
    assert "suresh" not in saved and "987" not in saved and "save" not in saved
    assert style.load() == {name: habits[name] for name in ("before", "after", "endings")}


def test_english_words_dont_count_as_hindi_spellings():
    assert style.learn(["he told me or you"] * 5)["spellings"] == {}
    assert style.learn(["game me nahi he"] * 5)["spellings"]["mein"] == {"me": 5}


def test_only_your_messages_are_used(monkeypatch, capsys):
    (style.FOLDER / "a.txt").write_text(ANDROID * 4, encoding="utf-8")
    (style.FOLDER / "notes.txt").write_text("not a chat", encoding="utf-8")
    with zipfile.ZipFile(style.FOLDER / "b.zip", "w") as file:
        file.writestr("_chat.txt", IPHONE * 3)
    replies = iter(["1"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    style.run()
    assert "Found 2 chats" in capsys.readouterr().out
    habits = style.load()
    assert habits["before"] == {"bhai": 4, "oye": 3}  # and not Ravi's "yaar"
    assert habits["endings"] == {"karde": 4, "kar de": 3}


def test_wrong_number_or_no_chat_saves_nothing(monkeypatch):
    with pytest.raises(Trouble):
        style.run()
    (style.FOLDER / "a.txt").write_text(ANDROID, encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda _: "0")
    with pytest.raises(Trouble):
        style.run()
    assert not style.FILE.exists()


def test_a_broken_list_gives_a_clear_message():
    for text in ("[before", '[before]\nbhai = "x"', "before = 3", '[endings]\n"de" = 3'):
        style.FILE.write_text(text, encoding="utf-8")
        with pytest.raises(Trouble):
            style.load()


def test_examples_sound_like_you_and_keep_their_details():
    habits = {"before": {"bhaii": 9}, "after": {"yrr": 9}, "endings": {"kardiyo": 9}}
    habits["spellings"] = {"band": {"bnd": 9}}
    steps = parse_short("close_app app=band kar do")  # a detail that looks like a habit
    rng = random.Random(1)
    texts = [data.respell("band kar do band kar do", steps, rng, habits) for _ in range(400)]
    assert all("band kar do" in text for text in texts)
    texts = [
        data.respell("chrome band kar do", parse_short("close_app app=chrome"), rng, habits)
        for _ in range(400)
    ]
    for habit in ("bhaii ", " yrr", "kardiyo", "bnd"):
        assert sum(habit in text for text in texts) > 20
    assert any("kar do" in text for text in texts)  # variety stays


def test_practice_ignores_your_style():
    style.save(style.learn(["bhai krde yaar"] * 3))
    assert data.your_habits(PRACTICE) is None
    assert data.your_habits(REAL)["before"] == {"bhai": 3}
