import pytest

from bolchaal import logs


@pytest.fixture(autouse=True)
def no_real_logs(tmp_path, monkeypatch):
    """Tests must not write in the real log folder."""
    monkeypatch.setattr(logs, "FOLDER", tmp_path / "command-logs")
