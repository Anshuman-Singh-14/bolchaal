import pytest

from bolchaal import data, logs, style


@pytest.fixture(autouse=True)
def no_real_logs(tmp_path, monkeypatch):
    """Tests must not write in the real log folder."""
    monkeypatch.setattr(logs, "FOLDER", tmp_path / "command-logs")


@pytest.fixture(autouse=True)
def no_real_chats(tmp_path_factory, monkeypatch):
    """Tests must never read your chats or your style list."""
    folder = tmp_path_factory.mktemp("personal")
    monkeypatch.setattr(style, "FOLDER", folder)
    monkeypatch.setattr(style, "FILE", folder / "style.toml")
    monkeypatch.setattr(data, "LEARNED", folder / "learned.txt")
