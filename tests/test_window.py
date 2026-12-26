"""bolchaal's files must fit training-tracker, which lives in its own repo and has its own tests."""

import json
import time
from pathlib import Path

import pytest
from training_tracker import LogFile, Series, read_status
from training_tracker.app import describe
from training_tracker.settings import START

from bolchaal import cli
from bolchaal.guard import Trouble
from bolchaal.status import Progress, now

SETTINGS = Path(__file__).parents[1] / "src" / "bolchaal" / "tracker.json"


def test_the_window_understands_the_progress_files(tmp_path):
    wanted = json.loads(SETTINGS.read_text(encoding="utf-8"))
    with Progress(tmp_path, "r", False, now(), best_score=61.5) as progress:
        progress.event("metric", name="baseline_validation_score", value=5.0)
        progress.update(round=1)
        progress.stage("train", "Training.", 100)
        progress.step(25)
        progress.event("metric", name="train_loss", value=0.5)
        progress.event("metric", name="risky_mistakes", value=2)
        progress.event("metric", name="validation_score", value=61.5)

    shown = describe(read_status(tmp_path / "status.json"), wanted, time.time())
    assert (shown["state"], shown["message"], shown["done"]) == ("Running", "Training.", 0.25)
    assert "Best score: 61.5" in shown["facts"] and "Stage: train" in shown["facts"]

    records = LogFile(tmp_path / "events.jsonl").news()[1]
    lines = {}
    for graph in wanted["graphs"]:
        series = Series(graph["names"])
        for record in records:
            series.add(record)
        lines[graph["title"].split()[0]] = series.values
    assert lines == {"Validation": [5.0, 61.5], "Training": [0.5], "Risky": [2]}


def test_the_settings_use_known_options():
    wanted = json.loads(SETTINGS.read_text(encoding="utf-8"))
    assert set(wanted) <= set(START) | {"facts", "fields"}
    assert {graph["file"] for graph in wanted["graphs"]} == set(wanted["logs"])


def test_the_installed_app_is_opened_with_your_own_settings(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "find_app", lambda: "app.exe")
    monkeypatch.setattr(cli.subprocess, "Popen", opened.append)
    cli.show_window(None)
    mine = tmp_path / "personal" / "tracker.json"
    assert opened == [["app.exe", str(mine)]] and json.loads(mine.read_text("utf-8"))["graphs"]
    mine.write_text("{}")
    cli.show_window(None)
    assert mine.read_text() == "{}"  # never overwritten


def test_without_the_app_it_says_where_to_get_it(monkeypatch):
    monkeypatch.setattr(cli, "find_app", lambda: None)
    with pytest.raises(Trouble, match="releases/latest"):
        cli.show_window(None)
