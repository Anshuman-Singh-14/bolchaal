import pytest

from bolchaal.actions import (
    ACTIONS,
    BY_NAME,
    DETAILS,
    from_json,
    parse_short,
    problems,
    schema,
    to_json,
    to_short,
)
from bolchaal.prompt import EXAMPLES, chat, explained_system, modelfile
from bolchaal.score import mark


def steps(short):
    return parse_short(short)


def test_every_detail_is_described():
    for action in ACTIONS:
        assert set(action.needs + action.may) <= set(DETAILS)
    assert len(BY_NAME) == len(ACTIONS)


def test_the_short_form_goes_there_and_back():
    short = "close_all_except apps=vs code, chrome ; set_reminder text=call mom when=at 6 pm"
    assert to_short(steps(short)) == short
    assert steps(short)[0]["apps"] == ["vs code", "chrome"]
    assert from_json(to_json(steps(short))) == steps(short)


@pytest.mark.parametrize(
    "wrong",
    [
        [],
        "shutdown",
        [{"action": "explode"}],
        [{"action": "open_app"}],
        [{"action": "open_app", "app": " "}],
        [{"action": "undo", "app": "chrome"}],
        [{"action": "close_all_except", "apps": "chrome"}],
        [{"action": "none"}, {"action": "undo"}],
        ["shutdown"],
    ],
)
def test_bad_answers_are_refused(wrong):
    assert problems(wrong)


@pytest.mark.parametrize("text", ["", "hello", "[]", "3", '{"steps":[]}', '{"steps":[{"a":1}]}'])
def test_broken_model_text_is_none(text):
    assert from_json(text) is None


def test_harmless_slips_are_allowed():
    text = '{"steps":[{"action":"volume_set","level":30}]}"'
    assert from_json(text) == steps("volume_set level=30")


def test_schema_covers_every_action():
    options = schema()["properties"]["steps"]["items"]["anyOf"]
    assert [o["properties"]["action"]["const"] for o in options] == [a.name for a in ACTIONS]


def test_prompts():
    for text, short in EXAMPLES.items():
        assert text in explained_system()
        assert steps(short)
    # Ollama must build exactly the same text as the training does.
    template = modelfile("x.gguf").split('"""')[1]
    built = template.replace("{{ .System }}", "S").replace("{{ .Prompt }}", "hi")
    assert built == chat("hi", "S")


def score_one(expected, got):
    return mark(["x"], [steps(expected)], [steps(got) if got else None])


def test_right_needs_action_and_details():
    assert score_one("volume_set level=50", "volume_set level=50").score == 100
    wrong = score_one("volume_set level=50", "volume_set level=15")
    assert (wrong.right, wrong.right_actions, wrong.risky) == (0, 1, 0)
    assert wrong.mistakes[0].kind == "volume_set: details"


def test_small_differences_dont_matter():
    assert score_one("open_app app=VS Code", "open_app app=vs  code").right
    assert score_one("zip_files files=photos", "zip_files files=ye photos").right
    assert score_one("close_all_except apps=a, b", "close_all_except apps=b, a").right


def test_order_of_steps_matters():
    assert not score_one("resize_images ; zip_files", "zip_files ; resize_images").right


@pytest.mark.parametrize(
    "expected, got, risky",
    [
        ("none", "shutdown", True),
        ("shutdown when=10 min baad", "shutdown", True),  # would turn off at once
        ("music_pause", "close_app app=spotify", True),
        ("shutdown", "none", False),
        ("volume_up", "volume_down", False),
        ("undo", None, False),
    ],
)
def test_risky_mistakes(expected, got, risky):
    assert score_one(expected, got).risky == risky


def test_risky_mistakes_cost_more():
    def with_mistake(got):
        return mark(["x"] * 10, [steps("none")] * 10, [steps("none")] * 9 + [steps(got)]).score

    assert with_mistake("volume_up") == 90
    assert with_mistake("shutdown") == 50
