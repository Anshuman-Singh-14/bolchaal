import json
import subprocess

import pytest

from bolchaal import cli, diary, ollama
from bolchaal.config import ROOT


@pytest.fixture
def say(tmp_path, monkeypatch):
    """Runs try with typed lines and a pretend model, and saves in a temporary folder."""
    monkeypatch.setattr(diary, "FOLDER", tmp_path / "logs")
    monkeypatch.setattr(ollama, "start", lambda: None)
    monkeypatch.setattr(ollama, "has", lambda _: True)
    monkeypatch.setattr(ollama, "ask", lambda *_: '{"steps":[{"action":"undo"}]}')

    def use(*lines, command=("try",)):
        waiting = iter(lines)
        monkeypatch.setattr("builtins.input", lambda _: next(waiting))
        monkeypatch.setattr("sys.argv", ["bolchaal", *command])
        assert cli.main() == 0
        return tmp_path / "logs"

    return use


def test_answers_and_mistakes_are_saved(say, capsys):
    folder = say("x", "gaana laga", "x", "music_play", "wapas kar", "x", "", "")
    lines = (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["data"]["text"] for line in lines] == ["gaana laga", "wapas kar"]
    found = [(m["text"], m["got"], m["should_be"]) for m in diary.mistakes()]
    assert found == [("gaana laga", "undo", "music_play"), ("wapas kar", "undo", "")]
    diary.show()
    assert "should be: music_play" in capsys.readouterr().out


def test_practice_saves_nothing(say):
    assert not say("gaana laga", "x", "", command=("try", "--practice")).exists()


def test_a_broken_line_is_skipped(say):
    folder = say("gaana laga", "x", "", "")
    with (folder / "mistakes.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"ts": "20')
    assert len(diary.mistakes()) == 1


def test_git_ignores_the_diary():
    path = str(diary.FOLDER / "answers.jsonl")
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0
