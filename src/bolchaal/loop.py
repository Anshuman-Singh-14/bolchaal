"""The automatic loop: score, train, score, look at the mistakes, try again.

Everything that is finished goes into runs/<kind>/state.json straight away. After a crash or
a restart, the same command skips what is finished and goes on from there.
"""

import json
import logging
import shutil
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from bolchaal import data, logs, ollama, report
from bolchaal.actions import from_json
from bolchaal.config import BASE, HELPER, RUNS, SEEDS, Kind, load
from bolchaal.guard import Heat, OnlyOne, Trouble, free_gb, full_speed, keep_awake, limit_cpu
from bolchaal.prompt import SYSTEM, explained_system
from bolchaal.score import Result, mark
from bolchaal.seeds import Seed
from bolchaal.status import Progress, make_current, now, replace_file

log = logging.getLogger("bolchaal")

ALLOWED_LOSS = 2  # points the compressed model may lose before a bigger size is tried


class State(dict):
    """The run's memory, saved in one file."""

    def __init__(self, path: Path):
        super().__init__(run_id=None, started_at=now(), active_seconds=0, baseline={}, rounds=[],
                         best_round=None, memory={"part": 16}, final={},
                         errors=[], finished=False)  # fmt: skip
        self.path = path
        if path.exists():
            self.update(json.loads(path.read_text(encoding="utf-8")))
        else:
            self["run_id"] = f"{path.parent.name}-{uuid.uuid4().hex[:8]}"

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        replace_file(self.path, json.dumps(self, indent=2, ensure_ascii=False))

    def best(self) -> dict | None:
        return next((r for r in self["rounds"] if r["round"] == self["best_round"]), None)


def inputs(kind: Kind) -> str:
    """Changes when the exam, the validation set or the first training set changes."""
    paths = [kind.data / "train.jsonl", SEEDS / "validation.txt", SEEDS / "exam.txt"]
    return data.fingerprint(paths)


def reviewed(kind: Kind) -> bool:
    path = kind.data / "reviewed.json"
    if not path.exists() or not (kind.data / "train.jsonl").exists():
        return False
    review = json.loads(path.read_text(encoding="utf-8"))
    return review.get("exam") == data.fingerprint([SEEDS / "exam.txt"]) and review.get(
        "sample"
    ) == data.fingerprint([kind.data / "train.jsonl"])


def work(kind: Kind, job) -> bool:
    """Runs job(loop) with progress files, a log and the guards around it. True if it went well."""
    config = load(kind)
    kind.run.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(kind.run / "bolchaal.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    log.setLevel(logging.INFO)
    with OnlyOne(RUNS / "lock"):
        state = State(kind.run / "state.json")
        state.save()
        current = make_current(RUNS, state["run_id"])
        best = state.best()
        progress = Progress(
            current,
            state["run_id"],
            kind.practice,
            state["started_at"],
            max_rounds=config["max_rounds"],
            target_score=config["target_score"],
            best_score=best and best["result"]["score"],
        )
        with logs.recording(RUNS / "logs", state["run_id"]), progress:
            settings = {name: config[name] for name in ("limits", "heat", "data")}
            logs.channel("run").info("opened", kind=kind.name, job=job.__name__, **settings)
            keep_awake(True)
            full_speed()
            try:
                job(Loop(kind, config, state, progress))
                return True
            except KeyboardInterrupt:
                progress.update(
                    state="stopped", eta_seconds=None, message="Stopped. Run it again to go on."
                )
                print("\nStopped. Your progress is saved. Run the same command to go on.")
            except Exception as error:
                log.exception("Failed")
                # Only our own messages are safe to publish. Others could quote a sentence.
                simple = str(error) if isinstance(error, (Trouble, ollama.OllamaProblem)) else (
                    f"Unexpected problem ({type(error).__name__}).")  # fmt: skip
                state["errors"].append(simple)
                progress.update(state="failed", eta_seconds=None, message="Something went wrong.",
                                last_error=simple)  # fmt: skip
                progress.event("error", name=type(error).__name__, message=simple)
                print(f"\nProblem: {simple}\nDetails are in {kind.run / 'bolchaal.log'}")
                print("Finished rounds are saved. Run the same command to go on.")
            finally:
                logs.channel("run").info("closed", active_seconds=state["active_seconds"])
                keep_awake(False)
                state.save()
                logging.getLogger().removeHandler(handler)
                handler.close()
    return False


class Loop:
    def __init__(self, kind: Kind, config: dict, state: State, progress: Progress):
        self.kind, self.config, self.state, self.progress = kind, config, state, progress
        self.heat = Heat(config["heat"]["pause_at"], config["heat"]["resume_at"], progress)
        self._clock = time.monotonic()

    # --- small helpers ---

    def save(self) -> None:
        clock = time.monotonic()
        self.state["active_seconds"] += round(clock - self._clock, 1)
        self._clock = clock
        self.state.save()

    def out_of_time(self) -> bool:
        used = self.state["active_seconds"] + time.monotonic() - self._clock
        return used >= self.config["max_hours"] * 3600

    def on_step(self, number: int) -> None:
        self.progress.step(number)
        self.heat.check()

    def folder(self, round: int) -> Path:
        return self.kind.models / f"round-{round}"

    def score(self, stage: str, message: str, seeds: list[Seed], ask) -> Result:
        self.progress.stage(stage, message, len(seeds))
        texts = [seed.text for seed in seeds]
        with logs.channel("scores").span(stage, level="info", what=message) as found:
            result = mark(texts, [seed.steps for seed in seeds], ask(texts))
            found.update(result.summary())
        return result

    def publish(self, name: str, result: Result) -> None:
        self.progress.event("metric", name=name, value=result.score)
        self.progress.event("metric", name="risky_mistakes", value=result.risky)
        print(f"  Score {result.score}, fully right {result.accuracy}%, risky {result.risky}")

    # --- the stages ---

    def generate(self) -> None:
        self.check()
        self.limit()
        examples = data.generate(self.kind, self.config, self.progress, self.heat)
        self.save()
        self.progress.update(state="stopped", eta_seconds=None, message="The data is ready.")
        print(f"\n{len(examples)} examples are ready.")

    def check(self) -> None:
        self.progress.stage("check", "Checking the PC.")
        free = free_gb(RUNS)
        if free < self.config["min_free_gb"]:
            raise Trouble(f"Only {free:.0f} GB of disk space is free. "
                          f"{self.config['min_free_gb']} GB is needed.")  # fmt: skip
        ollama.start()
        if not ollama.has(HELPER) or not (BASE / "config.json").exists():
            raise Trouble("Some downloads are missing. Run: .\\bolchaal setup")

    def limit(self) -> None:
        """After check(), so an Ollama that was started there doesn't keep the limit for ever."""
        ollama.threads = limit_cpu(self.config["limits"]["cpu"])
        percent = self.config["limits"]["gpu_memory"]
        if self.state.get("gpu_memory", 100) != percent:
            self.state["memory"] = {"part": 16}  # find out again what fits
        self.state["gpu_memory"] = percent

    def train(self) -> None:
        state, config, kind = self.state, self.config, self.kind
        self.check()
        self.limit()
        if kind.practice:
            data.generate(kind, config, self.progress, self.heat)
        elif not reviewed(kind):
            raise Trouble("Review the exam and the sample first. Run: .\\bolchaal review")
        state.setdefault("inputs", inputs(kind))
        if state["inputs"] != inputs(kind):
            raise Trouble("The data or the exam changed after this run began. "
                          "Start a new run: .\\bolchaal train --new")  # fmt: skip
        self.save()
        ollama.unload()
        self.baseline()
        while reason := self.next_round():
            self.round(reason)
        self.finish()

    def baseline(self) -> None:
        from bolchaal import model

        model.memory_percent = self.config["limits"]["gpu_memory"]

        sets = {
            "validation": data.validation(self.kind, self.config),
            "exam": data.exam(self.kind, self.config),
        }
        for name, seeds in sets.items():
            if name in self.state["baseline"]:
                continue
            result = self.score(
                "baseline",
                f"Scoring the untrained model ({name}).",
                seeds,
                lambda texts: model.answer_with(None, texts, explained_system(), self.on_step),
            )
            self.state["baseline"][name] = result.summary()
            self.publish(f"baseline_{name}_score", result)
            self.save()

    def next_round(self) -> int | None:
        """The number of the next round, or None when it is time to stop."""
        rounds, best = self.state["rounds"], self.state.best()
        if rounds and rounds[-1].get("result") is None:
            return rounds[-1]["round"]  # not finished yet
        why = None
        if best and best["result"]["score"] >= self.config["target_score"]:
            why = "The target is reached."
        elif (
            rounds
            and rounds[-1]["round"] - (self.state["best_round"] or 0) >= (self.config["patience"])
        ):
            why = f"No improvement in {self.config['patience']} rounds."
        elif len(rounds) >= self.config["max_rounds"]:
            why = "All rounds are done."
        elif rounds and self.out_of_time():
            why = "The time limit is reached."
        if why:
            self.state["stopped_because"] = why
            self.save()
            return None
        return len(rounds) + 1

    def round(self, number: int) -> None:
        from bolchaal import model

        state, kind = self.state, self.kind
        presets = self.config["settings"]
        if len(state["rounds"]) < number:
            settings = presets[(number - 1) % len(presets)]
            state["rounds"].append({"round": number, "settings": settings, "result": None})
            self.save()
        info = state["rounds"][number - 1]
        self.progress.update(round=number)
        self.progress.event("round", name="started", value=number, message=f"Round {number}.")
        print(f"\n===== Round {number} =====", flush=True)

        folder = self.folder(number)
        if not (folder / "adapter").exists():
            examples = self.examples_for(number)
            info["examples"] = len(examples)
            info.setdefault("seconds", 0)
            shutil.rmtree(folder / "adapter-new", ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
            began = time.monotonic()
            try:
                model.train(
                    examples,
                    info["settings"],
                    state["memory"],
                    folder,
                    self.progress,
                    self.heat,
                    self.out_of_time,
                    seed=number,
                    save_every=self.config["save_every"],
                    save_state=self.save,
                )
            finally:
                info["seconds"] += round(time.monotonic() - began)
                self.save()

        result = self.score(
            "validate",
            "Checking this version on the validation commands.",
            data.validation(kind, self.config),
            lambda texts: model.answer_with(folder / "adapter", texts, SYSTEM, self.on_step),
        )
        best = state.best()
        better = best is None or result.score > best["result"]["score"]
        info["result"] = result.summary()
        info["mistakes"] = [asdict(mistake) for mistake in result.mistakes]
        if better:
            state["best_round"] = number
        self.save()
        self.publish("validation_score", result)
        self.progress.update(best_score=state.best()["result"]["score"])
        words = "This is the best version so far." if better else "Not better, so it is not kept."
        self.progress.event("round", name="finished", value=number, message=words)
        print(f"  {words}")
        self.drop_old_versions()
        report.write(kind, state, self.config)

    def examples_for(self, number: int) -> list[data.Example]:
        """The first set, plus extra examples for what the best version got wrong."""
        examples = data.load(self.kind.data / "train.jsonl")
        for round in range(2, number + 1):
            weak: list[str] = []
            best = self.state.best()
            if round == number and best:
                for mistake in best["mistakes"]:
                    weak += [group_of(mistake["expected"]), group_of(mistake["got"])]
            examples += data.generate_extra(
                self.kind, self.config, round, weak, examples, self.progress, self.heat
            )
        ollama.unload()
        return data.without_near_copies(examples)

    def drop_old_versions(self) -> None:
        for folder in self.kind.models.glob("round-*"):
            if folder != self.folder(self.state["best_round"]):
                shutil.rmtree(folder, ignore_errors=True)

    def finish(self) -> None:
        from bolchaal import compress

        state, final = self.state, self.state["final"]
        adapter = self.folder(state["best_round"]) / "adapter"
        best_score = state.best()["result"]["score"]
        tried = final.setdefault("tried", {})
        full = self.kind.models / "full.gguf"
        if "size" not in final and not tried:
            full.unlink(missing_ok=True)  # could be left from an older best version

        def make(size: str) -> None:
            self.progress.stage("compress", "Making the small file for Ollama.", 4)
            ollama.unload()
            compress.compress(self.kind, adapter, size, self.progress.step)

        for size in compress.SIZES:
            if "size" in final:
                break
            if size not in tried:
                make(size)
                result = self.score(
                    "validate",
                    "Checking the compressed version.",
                    data.validation(self.kind, self.config),
                    self.ask_final,
                )
                tried[size] = result.summary()
                self.publish("compressed_validation_score", result)
                self.save()
            if tried[size]["score"] >= best_score - ALLOWED_LOSS:
                final["size"] = size
        if "size" not in final:
            final["size"] = max(tried, key=lambda size: tried[size]["score"])
            if final["size"] != list(tried)[-1]:
                make(final["size"])
        self.save()
        if "exam" not in final:
            result = self.score(
                "exam",
                "Taking the final exam.",
                data.exam(self.kind, self.config),
                self.ask_final,
            )
            final["exam"] = result.summary()
            final["exam_mistakes"] = [asdict(mistake) for mistake in result.mistakes]
            self.publish("final_exam_score", result)
        state["finished"] = True
        self.save()
        full.unlink(missing_ok=True)
        ollama.unload()
        report.write(self.kind, state, self.config)
        self.progress.update(state="finished", eta_seconds=None, message="Finished.")
        self.progress.event("stage", name="finished", message="Finished.")
        print(f"\nFinished. {state['stopped_because']} The report is in {self.kind.report}")

    def ask_final(self, texts: list[str]) -> list:
        """Asks the compressed model in Ollama, exactly as other programs will."""
        answers = []
        for number, text in enumerate(texts, 1):
            answers.append(from_json(ollama.ask(self.kind.model_name, text)))
            self.on_step(number)
        return answers


def group_of(short: str) -> str:
    """'resize_images files=x ; zip_files' -> 'resize_images+zip_files'"""
    if short.startswith("("):
        return ""
    return "+".join(part.split()[0] for part in short.split(" ; "))


def keep_best(kind: Kind) -> None:
    """Moves the best round of a real run to models/saved, so a new run can't delete it."""
    state = kind.run / "state.json"
    if kind.practice or not state.exists():
        return
    state = State(state)
    adapter = kind.models / f"round-{state['best_round']}" / "adapter"
    saved = kind.models.parent / "saved" / f"{state['run_id']}-round-{state['best_round']}"
    if adapter.exists() and not saved.exists():
        saved.mkdir(parents=True)
        adapter.rename(saved / "adapter")


def start_new(kind: Kind) -> None:
    """Puts the old run's files aside. Its finished model stays in Ollama until replaced."""
    keep_best(kind)
    if kind.run.exists():
        old = RUNS / "archive" / f"{kind.name}-run-{int(time.time())}"
        old.parent.mkdir(parents=True, exist_ok=True)
        kind.run.rename(old)
    for folder in kind.models.glob("round-*"):
        shutil.rmtree(folder, ignore_errors=True)
    (kind.models / "full.gguf").unlink(missing_ok=True)
    for path in kind.data.glob("extra-*"):
        path.unlink()
