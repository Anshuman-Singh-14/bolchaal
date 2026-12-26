import json
import os
import re
import time

import pytest

from bolchaal import status
from bolchaal.status import EVENT_TYPES, STAGES, STATES, Progress, make_current

FIELDS = """schema_version run_id practice pid state stage message round max_rounds step total_steps
started_at updated_at eta_seconds best_score target_score last_error""".split()
EVENT_FIELDS = "time type round step name value message".split()
TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


def progress(folder, run_id="r1"):
    return Progress(folder, run_id, True, status.now(), max_rounds=2, target_score=90)


def read(folder):
    return json.loads((folder / "status.json").read_text(encoding="utf-8"))


def events(folder):
    return [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]


def test_status_has_exactly_the_promised_fields(tmp_path):
    with progress(tmp_path):
        found = read(tmp_path)
    assert list(found) == FIELDS
    assert found["schema_version"] == 1 and found["pid"] == os.getpid()
    assert found["state"] in STATES and found["stage"] in STAGES
    assert TIME.fullmatch(found["started_at"]) and TIME.fullmatch(found["updated_at"])
    assert found["best_score"] is None and found["eta_seconds"] is None  # unknown, not guessed


def test_the_file_stays_fresh_while_a_step_is_slow(tmp_path, monkeypatch):
    monkeypatch.setattr(status, "EVERY_SECONDS", 0.05)
    with progress(tmp_path):
        first = (tmp_path / "status.json").stat().st_mtime_ns
        time.sleep(0.4)  # one long step, nothing is reported
        assert (tmp_path / "status.json").stat().st_mtime_ns > first
    assert status.EVERY_SECONDS <= 5


def test_events(tmp_path):
    with progress(tmp_path) as p:
        p.update(round=1)
        p.stage("train", "Training.", 10)
        p.step(3)
        p.event("metric", name="train_loss", value=0.5)
    stage, metric = events(tmp_path)
    assert list(metric) == EVENT_FIELDS and TIME.fullmatch(metric["time"])
    assert stage["type"] == "stage" and stage["name"] == "train"
    assert metric["round"] == 1 and metric["step"] == 3 and metric["value"] == 0.5
    assert {stage["type"], metric["type"]} <= set(EVENT_TYPES)


def test_a_locked_or_broken_folder_never_stops_the_training(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    with progress(blocked / "inside") as p:
        p.stage("train", "Training.")
        p.event("metric", name="train_loss", value=1.0)


@pytest.mark.skipif(os.name != "nt", reason="only Windows locks files that are being read")
def test_a_reader_that_holds_the_file_open_is_survived(tmp_path):
    with progress(tmp_path) as p:
        with (tmp_path / "status.json").open():
            p._write()
        p.update(message="later")
        p._write()
        assert read(tmp_path)["message"] == "later"


def test_resuming_adds_to_the_same_events_and_another_run_is_put_aside(tmp_path):
    for run_id, message in (("real", "a"), ("practice", "b"), ("real", "c")):
        folder = make_current(tmp_path, run_id)
        with progress(folder, run_id) as p:
            p.event("warning", message=message)
    assert read(tmp_path / "current")["run_id"] == "real"
    assert [e["message"] for e in events(tmp_path / "current")] == ["a", "c"]
    assert [e["message"] for e in events(tmp_path / "archive" / "practice")] == ["b"]


def test_pausing_keeps_the_message(tmp_path):
    with progress(tmp_path) as p:
        p.stage("train", "Training.")
        p.pause("Too hot.")
        p._write()
        assert read(tmp_path)["state"] == "paused"
        p.unpause()
        p._write()
        assert (read(tmp_path)["state"], read(tmp_path)["message"]) == ("running", "Training.")


def test_the_document_names_every_field_and_word():
    text = (status.Path(__file__).parents[1] / "docs" / "STATUS.md").read_text(encoding="utf-8")
    for word in [*FIELDS, *EVENT_FIELDS, *STATES, *STAGES, *EVENT_TYPES]:
        assert f"`{word}`" in text
