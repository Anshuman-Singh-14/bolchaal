import json
import logging
import time

import pytest

from bolchaal import data, logs, ollama
from bolchaal.actions import parse_short


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_purpose_has_its_own_file(tmp_path):
    with logs.recording(tmp_path, "run-1"):
        logs.channel("training").info("step", loss=0.5)
        logs.channel("run").warning("warning.paused", "Too hot")
        logging.getLogger("some.library").warning("careful")
    (step,) = read(tmp_path / "training.jsonl")
    assert step["trace"] == "run-1" and step["data"] == {"loss": 0.5}
    assert "gpu_c" in read(tmp_path / "vitals.jsonl")[0]["data"]
    problems = (tmp_path / logs.PROBLEMS).read_text(encoding="utf-8")
    assert "Too hot" in problems and "careful" in problems and "loss" not in problems


def test_nothing_is_written_outside_a_recording(tmp_path):
    with logs.recording(tmp_path, "r"):
        pass
    before = sorted(tmp_path.iterdir())
    logs.channel("training").info("step")
    assert sorted(tmp_path.iterdir()) == before


def test_a_failed_write_never_stops_the_work(tmp_path, capsys):
    blocked = tmp_path / "file"
    blocked.write_text("")
    with logs.recording(blocked, "r"):
        logs.channel("training").info("step")
    assert "failed" in capsys.readouterr().err


def test_commands_are_noted_also_when_they_fail():
    with logs.command("report"):
        pass
    with pytest.raises(ValueError), logs.command("train"):
        raise ValueError
    found = [(r["event"], r["data"].get("how")) for r in read(logs.FOLDER / "commands.jsonl")]
    assert found == [
        ("started", None),
        ("ended", "done"),
        ("started", None),
        ("ended", "ValueError"),
    ]


def test_questions_are_logged_without_their_text(tmp_path, monkeypatch):
    monkeypatch.setattr(ollama, "call", lambda *_: {"response": "secret reply", "eval_count": 3})
    with logs.recording(tmp_path, "r"):
        assert ollama.ask("m", "secret question") == "secret reply"
    text = (tmp_path / "ollama.jsonl").read_text(encoding="utf-8")
    assert "secret" not in text and '"tokens_out":3' in text


def test_dropped_rewrites_say_why(tmp_path, monkeypatch):
    monkeypatch.setattr(ollama, "ask", lambda *_, **__: "volume badha de\nawaaz tez kar\nmat badha")
    monkeypatch.setattr(data, "same", lambda text, _: "tez" not in text)
    with logs.recording(tmp_path, "r"):
        kept = data.rewrites("awaaz badhao", parse_short("volume_up"), 5, 0)
    assert kept == ["volume badha de"]
    (record,) = read(tmp_path / "data.jsonl")
    assert record["data"]["dropped"] == {
        "awaaz tez kar": "other meaning",
        "mat badha": "looks wrong",
    }


def test_a_step_costs_almost_nothing(tmp_path):
    with logs.recording(tmp_path, "r"):
        log = logs.channel("training")
        began = time.perf_counter()
        for step in range(500):
            log.info("step", step=step, loss=0.5, ms=1000, tokens=900, part=16)
        each = (time.perf_counter() - began) / 500
    assert each < 0.005  # a training step takes about 1 second
