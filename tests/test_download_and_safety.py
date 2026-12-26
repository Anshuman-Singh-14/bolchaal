import hashlib
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from bolchaal import upload
from bolchaal.download import DownloadDamaged, ModelFile, download

ROOT = Path(__file__).parents[1]
BODY = bytes(range(256)) * 50
FILES = [ModelFile("m.gguf", len(BODY), hashlib.sha256(BODY).hexdigest())]


@pytest.fixture
def server():
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int(self.headers["Range"].split("=")[1].rstrip("-"))
            asked.append(start)
            self.send_response(206)
            self.end_headers()
            self.wfile.write(BODY[start:])

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", asked
    server.shutdown()


def test_download_continues_where_it_stopped(tmp_path, server):
    source, asked = server
    (tmp_path / "m.gguf.part").write_bytes(BODY[:5000])
    download(tmp_path, source, FILES)
    assert asked == [5000] and (tmp_path / "m.gguf").read_bytes() == BODY
    download(tmp_path, source, FILES)
    assert len(asked) == 1  # already there


def test_a_damaged_download_is_refused(tmp_path, server):
    (tmp_path / "m.gguf.part").write_bytes(b"x" * 5000)
    with pytest.raises(DownloadDamaged):
        download(tmp_path, server[0], FILES)
    assert not list(tmp_path.iterdir())


def test_the_model_card_has_scores_and_the_licence():
    result = {"accuracy": 91.5, "actions_right": 95, "risky": 2, "total": 100, "score": 80}
    state = {"baseline": {"exam": result}, "final": {
        "exam": result, "size": "Q4_K_M", "tried": {"Q4_K_M": result}}}  # fmt: skip
    card = upload.model_card(state)
    for words in (
        "license: apache-2.0",
        "base_model: Qwen/Qwen2.5-1.5B-Instruct",
        "91.5%",
        "Limits",
    ):
        assert words in card


def test_nothing_here_can_carry_out_an_action():
    """Only known programs may be started, and never one the model's answer names."""
    source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
    assert not re.search(r"shell=True|os\.system|os\.startfile|(?<!\.)\b(eval|exec)\(", source)
    assert "shutdown /" not in source and "pyautogui" not in source


def test_git_ignores_private_and_big_things():
    ignored = (ROOT / ".gitignore").read_text().split()
    for name in ("models/", "runs/", "data/", "personal/", "recordings/", ".env*", "*.gguf"):
        assert name in ignored
