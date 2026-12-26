"""Writes the short report. It stays under a page, so it can be pasted anywhere."""

from bolchaal.config import Kind


def _row(name: str, result: dict | None) -> str:
    if not result:
        return f"| {name} | - | - | - | - |"
    return (
        f"| {name} | {result['score']} | {result['accuracy']}% | "
        f"{result['actions_right']}% | {result['risky']} of {result['total']} |"
    )


def text(kind: Kind, state: dict, config: dict) -> str:
    best = next((r for r in state["rounds"] if r["round"] == state["best_round"]), None)
    final = state["final"]
    small = final.get("tried", {}).get(final.get("size"))
    lines = [
        f"# bolchaal {'PRACTICE ' if kind.practice else ''}report",
        "",
        f"Run {state['run_id']}. {state.get('stopped_because', 'Still going.')} "
        f"Training time: {state['active_seconds'] / 3600:.1f} hours. "
        f"Target: {config['target_score']}.",
        "",
        "| | Score | Fully right | Action right | Risky mistakes |",
        "|---|---|---|---|---|",
        _row("Exam, untrained", state["baseline"].get("exam")),
        _row("**Exam, final**", final.get("exam")),
        _row("Validation, untrained", state["baseline"].get("validation")),
        _row("Validation, best version", best and best["result"]),
        _row(f"Validation, compressed ({final.get('size', '-')})", small),
        "",
        "Score: 100 minus the cost of mistakes. A normal mistake costs 1, a risky one 5.",
        "",
        "## What was tried",
        "",
        "| Round | Rank | Learning rate | Epochs | Examples | Minutes | Score | Risky |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in state["rounds"][-10:]:
        settings, result = item["settings"], item.get("result")
        mark = " (best)" if item["round"] == state["best_round"] else ""
        lines.append(
            f"| {item['round']}{mark} | {settings['rank']} | {settings['learning_rate']} | "
            f"{settings['epochs']} | {item.get('examples', '-')} | "
            f"{item.get('seconds', 0) / 60:.0f} | {result['score'] if result else '-'} | "
            f"{result['risky'] if result else '-'} |"
        )
    where = "final exam" if "exam" in final else "validation, best version"
    mistakes = final.get("exam_mistakes") or (best or {}).get("mistakes") or []
    lines += ["", f"## Worst mistakes ({where})", ""]
    for item in sorted(mistakes, key=lambda m: not m["risky"])[:8]:
        risky = "RISKY: " if item["risky"] else ""
        lines.append(f"- {risky}\"{item['text']}\" should be `{item['expected']}`, "
                     f"got `{item['got'][:80]}`")  # fmt: skip
    if not mistakes:
        lines.append("None.")
    lines += ["", "## Errors", ""]
    lines += [f"- {error}" for error in state["errors"][-4:]] or ["None."]
    return "\n".join(lines) + "\n"


def write(kind: Kind, state: dict, config: dict) -> None:
    kind.report.parent.mkdir(parents=True, exist_ok=True)
    kind.report.write_text(text(kind, state, config), encoding="utf-8")
