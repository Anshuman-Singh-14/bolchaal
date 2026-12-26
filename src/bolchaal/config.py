"""Where things are, and the settings from config.toml."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = ROOT / "seeds"
RUNS = ROOT / "runs"
TOOLS = ROOT / "tools"
BASE = ROOT / "models" / "base"

# The model that is fine-tuned. Apache 2.0, checked 2026-12-26.
BASE_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
# The model that rewrites seeds. Qwen3-4B-Instruct-2507, Apache 2.0, checked 2026-12-26.
HELPER = "qwen3:4b-instruct-2507-q4_K_M"


@dataclass(frozen=True)
class Kind:
    """Real or practice. Each has its own data, run files and model, so they never mix."""

    name: str

    @property
    def practice(self) -> bool:
        return self.name == "practice"

    @property
    def data(self) -> Path:
        return ROOT / "data" / self.name

    @property
    def run(self) -> Path:
        return RUNS / self.name

    @property
    def models(self) -> Path:
        return ROOT / "models" / self.name

    @property
    def report(self) -> Path:
        return RUNS / ("practice-report.md" if self.practice else "report.md")

    @property
    def model_name(self) -> str:
        return "bolchaal-practice" if self.practice else "bolchaal"


REAL, PRACTICE = Kind("real"), Kind("practice")


def load(kind: Kind) -> dict:
    config = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    practice = config.pop("practice")
    if kind.practice:
        config |= practice
    return config
