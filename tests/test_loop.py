"""The whole loop with a pretend model, so no GPU is needed."""

import json
import os
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest

from bolchaal import cli, config, data, guard, loop, ollama, report
from bolchaal.actions import parse_short
from bolchaal.config import Kind
from bolchaal.data import Example
from bolchaal.guard import Heat, Trouble

SECRET = "chrome band mat karna"


class FakePc:
    """Answers `good` of every 10 questions right. Each trained round has its own number."""

    def __init__(self, goods):
        self.goods, self.trained, self.crash_in = goods, [], None

    def answers(self, texts, seeds, good):
        by_text = {seed.text: seed.steps for seed in seeds}
        undo = parse_short("undo")
        return [by_text[t] if i % 10 < good else undo for i, t in enumerate(texts)]


@pytest.fixture
def pc(tmp_path, monkeypatch):
    pc = FakePc([5, 7, 6, 6, 6, 6])
    kind = Kind("practice")
    monkeypatch.setattr("bolchaal.config.RUNS", tmp_path / "runs")
    monkeypatch.setattr("bolchaal.config.ROOT", tmp_path)
    monkeypatch.setattr(loop, "RUNS", tmp_path / "runs")
    config = {
        "target_score": 90, "max_hours": 1, "patience": 2, "max_rounds": 6, "min_free_gb": 0,
        "limits": {"gpu_memory": 100, "cpu": 100},
        "heat": {"pause_at": 90, "resume_at": 80}, "settings": [{"rank": 1}, {"rank": 2}],
        "save_every": 1, "exam": 10, "validation": 30, "data": {},
    }  # fmt: skip
    monkeypatch.setattr(loop, "load", lambda kind: config)
    monkeypatch.setattr(report, "text", lambda *_: "report")
    monkeypatch.setattr(loop.Loop, "check", lambda self: None)
    monkeypatch.setattr(ollama, "unload", lambda: None)
    monkeypatch.setattr("bolchaal.guard.temperature", lambda: 50)
    examples = [Example(SECRET, parse_short("none"), "seed")]

    def generate(kind, *_):
        data.save(kind.data / "train.jsonl", examples)
        return examples

    monkeypatch.setattr(data, "generate", generate)
    monkeypatch.setattr(data, "generate_extra", lambda *a: [])
    seeds = data.validation(kind, config) + data.exam(kind, config)

    def train(examples, settings, memory, folder, *_, seed, save_every, save_state):
        if pc.crash_in == seed:
            pc.crash_in = None
            raise RuntimeError(f"CUDA broke while reading {SECRET}")
        pc.trained.append((seed, settings["rank"]))
        (folder / "adapter").mkdir()

    def answer_with(adapter, texts, system, on_step):
        good = pc.goods[int(adapter.parent.name.split("-")[1]) - 1] if adapter else 1
        return pc.answers(texts, seeds, good)

    fake = types.ModuleType("bolchaal.model")
    fake.train, fake.answer_with = train, answer_with
    monkeypatch.setitem(sys.modules, "bolchaal.model", fake)
    monkeypatch.setattr("bolchaal.model", fake, raising=False)
    monkeypatch.setattr("bolchaal.compress.compress", lambda *_: None)
    monkeypatch.setattr(loop.Loop, "ask_final", lambda self, texts: pc.answers(texts, seeds, 7))
    pc.kind, pc.config = kind, config
    return pc


def state(pc):
    return json.loads((pc.kind.run / "state.json").read_text(encoding="utf-8"))


def test_keeps_the_best_and_stops_without_improvement(pc):
    assert loop.work(pc.kind, loop.Loop.train)
    found = state(pc)
    assert found["best_round"] == 2 and len(found["rounds"]) == 4
    assert [rank for _, rank in pc.trained] == [1, 2, 1, 2]  # the presets take turns
    assert [p.name for p in pc.kind.models.glob("round-*")] == ["round-2"]
    assert found["finished"] and found["final"]["size"] == "Q4_K_M"
    assert "exam" in found["baseline"] and "exam" in found["final"]
    assert not any("exam" in str(item["result"]) for item in found["rounds"])


def test_stops_at_the_target(pc):
    pc.goods = [10]
    loop.work(pc.kind, loop.Loop.train)
    assert len(state(pc)["rounds"]) == 1 and "target" in state(pc)["stopped_because"]


def test_stops_at_the_time_limit(pc):
    pc.config["max_hours"] = 0
    loop.work(pc.kind, loop.Loop.train)
    assert len(state(pc)["rounds"]) == 1 and "time" in state(pc)["stopped_because"]


def test_goes_on_after_a_crash_and_publishes_no_commands(pc, tmp_path):
    pc.crash_in = 2
    assert not loop.work(pc.kind, loop.Loop.train)
    first = state(pc)
    assert first["rounds"][0]["result"] and first["rounds"][1]["result"] is None
    current = tmp_path / "runs" / "current"
    status = json.loads((current / "status.json").read_text())
    assert status["state"] == "failed" and "RuntimeError" in status["last_error"]

    assert loop.work(pc.kind, loop.Loop.train)
    assert state(pc)["run_id"] == first["run_id"]
    assert [round for round, _ in pc.trained] == [1, 2, 3, 4]  # round 1 wasn't redone
    published = "".join(path.read_text() for path in current.iterdir())
    assert SECRET not in published
    assert json.loads((current / "status.json").read_text())["state"] == "finished"


def test_a_bigger_size_is_tried_when_compressing_hurts(pc, monkeypatch):
    seeds = data.validation(pc.kind, pc.config) + data.exam(pc.kind, pc.config)
    goods = iter([3, 7, 7])
    monkeypatch.setattr(
        loop.Loop, "ask_final", lambda self, texts: pc.answers(texts, seeds, next(goods))
    )
    loop.work(pc.kind, loop.Loop.train)
    assert state(pc)["final"]["size"] == "Q5_K_M"


def test_real_training_needs_a_review(pc, monkeypatch):
    real = Kind("real")
    data.save(real.data / "train.jsonl", [Example("undo", parse_short("undo"), "seed")])
    assert not loop.reviewed(real)
    assert not loop.work(real, loop.Loop.train)
    assert "Review" in state(SimpleNamespace(kind=real))["errors"][0]
    exam = data.fingerprint([loop.SEEDS / "exam.txt"])
    sample = data.fingerprint([real.data / "train.jsonl"])
    (real.data / "reviewed.json").write_text(json.dumps({"exam": exam, "sample": sample}))
    assert loop.reviewed(real)
    data.save(real.data / "train.jsonl", [Example("undo karo", parse_short("undo"), "seed")])
    assert not loop.reviewed(real)  # the data changed, so it needs a new look


def test_low_disk_space_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "free_gb", lambda _: 3)
    monkeypatch.setattr(loop, "RUNS", tmp_path)
    fake = SimpleNamespace(config={"min_free_gb": 15}, progress=SimpleNamespace(
        stage=lambda *_: None))  # fmt: skip
    with pytest.raises(Trouble, match="disk"):
        loop.Loop.check(fake)


def test_waits_while_the_gpu_is_hot():
    said, temperatures = [], iter([90, 85, 70])
    fake = SimpleNamespace(pause=said.append, unpause=lambda: said.append("on"))
    Heat(87, 75, fake, read=lambda: next(temperatures), sleep=lambda _: None).check()
    assert len(said) == 2 and said[1] == "on"


@pytest.mark.parametrize("said, read", [("41", 41), ("41.19", 41), ("[N/A]", None), (None, None)])
def test_reads_every_way_a_driver_writes_the_temperature(monkeypatch, said, read):
    direct = SimpleNamespace(temperature=lambda: None)
    monkeypatch.setattr(guard, "_card", direct)
    monkeypatch.setattr(guard, "gpu", lambda _: said)
    assert guard.temperature() == read
    direct.temperature = lambda: 64.7
    assert guard.temperature() == 65


def test_the_report_fits_on_a_page():
    result = {"score": 50, "accuracy": 60, "actions_right": 70, "risky": 1, "total": 10}
    mistake = {"text": "x " * 20, "expected": "undo", "got": "shutdown", "risky": True}
    round_ = {"settings": {"rank": 1, "learning_rate": 1, "epochs": 1}, "result": result}
    rounds = [round_ | {"round": n, "mistakes": [mistake] * 50} for n in range(1, 21)]
    found = {
        "run_id": "r", "active_seconds": 60, "baseline": {"exam": result}, "rounds": rounds,
        "best_round": 2, "final": {"exam": result, "exam_mistakes": [mistake] * 50},
        "errors": ["e"] * 30,
    }  # fmt: skip
    text = report.text(Kind("real"), found, {"target_score": 90})
    assert len(text.splitlines()) < 55 and "RISKY" in text


def test_the_limits_in_config_are_safe():
    good = config.load(config.REAL)
    config.load(config.PRACTICE)
    for part, name, value in [
        ("limits", "gpu_memory", 40), ("limits", "gpu_memory", 101), ("limits", "cpu", 0),
        ("heat", "pause_at", 96), ("heat", "resume_at", good["heat"]["pause_at"]),
    ]:  # fmt: skip
        with pytest.raises(Trouble, match=name):
            config.check(good | {part: good[part] | {name: value}})


def test_another_memory_limit_starts_again_with_big_parts():
    fake = SimpleNamespace(state={"memory": {"part": 4}})
    for percent, part in [(100, 4), (60, 16), (60, 16), (100, 16)]:
        fake.config = {"limits": {"cpu": 100, "gpu_memory": percent}}
        loop.Loop.limit(fake)
        assert fake.state["memory"]["part"] == part


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_the_cpu_limit_also_holds_for_started_programs():
    code = (
        "import subprocess, sys; from bolchaal.guard import limit_cpu; print(limit_cpu(50));"
        "count = 'import ctypes as c;"
        "a, b = c.c_size_t(), c.c_size_t(); k = c.windll.kernel32;"
        "k.GetCurrentProcess.restype = c.c_void_p;"
        "k.GetProcessAffinityMask(c.c_void_p(k.GetCurrentProcess()), c.byref(a), c.byref(b));"
        "print(a.value.bit_count())';"
        "r = subprocess.run([sys.executable, '-c', count], capture_output=True, text=True);"
        "print(r.stdout)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    half = str(max(1, round(os.cpu_count() / 2)))
    assert done.stdout.split() == [half, half], done.stderr
    assert guard.limit_cpu(100) is None


def test_the_helper_gets_the_cpu_limit(monkeypatch):
    sent = []
    monkeypatch.setattr(ollama, "call", lambda _, body: sent.append(body) or {"response": ""})
    ollama.ask("m", "hello", seed=1)
    monkeypatch.setattr(ollama, "threads", 6)
    ollama.ask("m", "hello", seed=1)
    assert [body["options"] for body in sent] == [{"seed": 1}, {"seed": 1, "num_thread": 6}]


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_windows_accepts_the_full_speed_wish():
    assert guard.full_speed()


def test_starting_again_keeps_the_best_version(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(loop, "RUNS", tmp_path / "runs")
    state = loop.State(config.REAL.run / "state.json")
    state.update(run_id="real-1", best_round=2)
    state.save()
    for number in (2, 3):
        folder = config.REAL.models / f"round-{number}" / "adapter"
        folder.mkdir(parents=True)
        (folder / "x").write_text(str(number))
    config.REAL.data.mkdir(parents=True)
    (config.REAL.data / "train.jsonl").write_text("old")
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(loop, "work", lambda *_: True)
    state["rounds"] = [{"round": 2}]
    state.save()

    monkeypatch.setattr("builtins.input", lambda _: "no")
    cli.generate(SimpleNamespace(again=True))
    assert (config.REAL.data / "train.jsonl").exists()

    monkeypatch.setattr("builtins.input", lambda _: "yes")
    cli.generate(SimpleNamespace(again=True))
    saved = tmp_path / "models" / "saved" / "real-1-round-2" / "adapter" / "x"
    assert saved.read_text() == "2"
    assert not config.REAL.data.exists() and not list(config.REAL.models.glob("round-*"))
    assert len(list((tmp_path / "runs" / "archive").iterdir())) == 2
