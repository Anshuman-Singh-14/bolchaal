import shutil

import pytest

from bolchaal import limits
from bolchaal.config import ROOT
from bolchaal.guard import Trouble


@pytest.fixture
def file(tmp_path):
    return shutil.copy(ROOT / "config.toml", tmp_path / "config.toml")


def answers(monkeypatch, *replies):
    waiting = iter(replies)
    monkeypatch.setattr("builtins.input", lambda _: next(waiting))


def test_only_the_chosen_numbers_change(file):
    limits.change({"gpu_memory": 61, "cpu": 37}, file)
    before = (ROOT / "config.toml").read_text(encoding="utf-8").splitlines()
    after = file.read_text(encoding="utf-8").splitlines()
    changed = [new for old, new in zip(before, after, strict=True) if old != new]
    assert [line.split("#")[0].strip() for line in changed] == ["gpu_memory = 61", "cpu = 37"]
    assert all("#" in line for line in changed)


def test_the_menu(file, monkeypatch):
    answers(monkeypatch, "2")
    limits.menu(path=file)
    assert limits.now(file)["gpu_memory"] == limits.now(file)["cpu"] == 100
    limits.menu("study", file)
    assert limits.now(file) | limits.READY["study"] == limits.now(file)
    saved = file.read_bytes()
    answers(monkeypatch, "")
    limits.menu(path=file)
    assert file.read_bytes() == saved


def test_own_numbers_ask_again_when_wrong(file, monkeypatch):
    answers(monkeypatch, "3", "20", "lots", "80%", "", "85")
    cpu = limits.now(file)["cpu"]
    limits.menu(path=file)
    assert limits.now(file) == {"gpu_memory": 80, "cpu": cpu, "pause_at": 85, "resume_at": 75}


def test_unsafe_numbers_change_nothing(file):
    saved = file.read_bytes()
    with pytest.raises(Trouble):
        limits.change({"cpu": 60, "pause_at": 99}, file)
    assert file.read_bytes() == saved
