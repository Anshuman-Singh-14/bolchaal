"""No test here runs a real command. The menu's commands are only noted or parsed."""

import pytest

from bolchaal import cli, menu
from bolchaal.guard import OnlyOne


@pytest.fixture
def pc(monkeypatch):
    """Types the replies, and notes the commands instead of running them."""

    def use(*replies, busy=False):
        ran, waiting = [], iter(replies)
        monkeypatch.setattr("builtins.input", lambda _: next(waiting))
        monkeypatch.setattr(menu, "where_am_i", lambda: ("Hello.", "1"))
        monkeypatch.setattr(menu, "busy", lambda: busy)
        monkeypatch.setattr(menu, "run", ran.append)
        menu.menu()
        assert not list(waiting)
        return ran

    return use


def test_every_item_is_a_real_command():
    for _, command in [*menu.MAIN.values(), *menu.MORE.values()]:
        if command:
            assert cli.commands().parse_args(command).job


def test_numbers_and_wrong_replies(pc):
    assert pc("4", "", "3", "", "", "77", "0") == [["limits"], ["report"]]


def test_more_and_back(pc):
    assert pc("9", "1", "", "9", "0", "0") == [["check"]]


def test_starting_over_needs_a_yes(pc):
    assert pc("8", "", "0") == []
    assert pc("8", "yes", "", "0") == [["generate", "--again"]]


def test_trying_while_training_needs_a_yes(pc):
    assert pc("2", "no", "0", busy=True) == []


def test_no_command_opens_the_menu(monkeypatch):
    opened = []
    monkeypatch.setattr(menu, "menu", lambda: opened.append(True))
    monkeypatch.setattr("sys.argv", ["bolchaal"])
    assert cli.main() == 0
    assert opened


def test_it_sees_work_in_another_window(tmp_path, monkeypatch):
    monkeypatch.setattr(menu, "RUNS", tmp_path)
    assert not menu.busy()
    with OnlyOne(tmp_path / "lock"):
        assert menu.busy()
    assert not menu.busy()
