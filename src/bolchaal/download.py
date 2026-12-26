"""Downloads the finished model, so other people don't have to train anything.

release.json names one fixed version on Hugging Face, with the size and SHA-256 of each file.
The upload command writes it. Needs only Python, no other packages.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

RELEASE = Path(__file__).with_name("release.json")


@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str


class DownloadDamaged(Exception):
    """A downloaded file isn't the one we expected."""


def release() -> tuple[str, list[ModelFile]] | None:
    """The address and files of the published model. None before the first upload."""
    if not RELEASE.exists():
        return None
    info = json.loads(RELEASE.read_text(encoding="utf-8"))
    source = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}"
    return source, [ModelFile(**file) for file in info["files"]]


def download(
    folder: Path,
    source: str,
    files: list[ModelFile],
    on_progress: Callable[[float], None] = lambda part: None,
) -> None:
    """Fetch the missing files. An interrupted download continues where it stopped."""
    folder.mkdir(parents=True, exist_ok=True)
    total = sum(file.size for file in files)
    before = 0  # the size of the files already finished
    for file in files:
        if not _done(folder, file):
            unfinished = folder / f"{file.name}.part"
            for size in _fetch(f"{source}/{file.name}", unfinished, file.size):
                on_progress((before + size) / total)
            with unfinished.open("rb") as data:
                found = hashlib.file_digest(data, "sha256").hexdigest()
            if found != file.sha256:
                # Too short means the connection dropped: keep it, the next try goes on.
                if unfinished.stat().st_size >= file.size:
                    unfinished.unlink()
                raise DownloadDamaged(file.name)
            unfinished.replace(folder / file.name)
        before += file.size


def _done(folder: Path, file: ModelFile) -> bool:
    path = folder / file.name  # only gets this name once it has been checked
    return path.exists() and path.stat().st_size == file.size


def _fetch(url: str, path: Path, size: int):
    """Append what is missing to a file. Yields its size as it grows."""
    have = path.stat().st_size if path.exists() else 0
    if have >= size:
        return
    with urlopen(Request(url, headers={"Range": f"bytes={have}-"}), timeout=30) as response:
        continues = response.status == 206  # 200 means it starts from the beginning again
        with path.open("ab" if continues else "wb") as out:
            have = have if continues else 0
            while piece := response.read(1 << 20):
                out.write(piece)
                have += len(piece)
                yield have
