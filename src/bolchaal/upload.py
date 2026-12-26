"""Publishes the finished model on Hugging Face, after showing what goes and asking."""

import hashlib
import json
import shutil

from bolchaal.config import BASE, BASE_REPO, HELPER, REAL
from bolchaal.download import RELEASE
from bolchaal.guard import Trouble
from bolchaal.loop import State
from bolchaal.prompt import SYSTEM

FILES = ("bolchaal.gguf", "Modelfile", "README.md", "LICENSE")


def model_card(state: dict) -> str:
    before, after = state["baseline"]["exam"], state["final"]["exam"]
    small = state["final"]["tried"][state["final"]["size"]]
    return f"""---
license: apache-2.0
base_model: {BASE_REPO}
language: [hi, en]
pipeline_tag: text-generation
tags: [hinglish, commands, gguf]
---

# bolchaal

Turns Hinglish (Roman script) and English PC commands into structured JSON steps. It only
predicts actions. It never carries one out.

`yaar laptop off kar de, sone ja raha hu` becomes `{{"steps":[{{"action":"shutdown"}}]}}`

## Scores

| | Fully right | Action right | Risky mistakes |
|---|---|---|---|
| Exam, before training | {before["accuracy"]}% | {before["actions_right"]}% | {before["risky"]} |
| **Exam, this file** | {after["accuracy"]}% | {after["actions_right"]}% | {after["risky"]} |
| Validation, this file | {small["accuracy"]}% | {small["actions_right"]}% | {small["risky"]} |

The exam has {after["total"]} commands that were never used for training or tuning, so its score is
only accurate to within several points. A risky mistake is a wrong power, close or clean-up action.

## Limits

- It makes mistakes. Always ask the user before a shutdown, closing apps or cleaning a folder.
- It knows a fixed list of actions, and Roman-script Hinglish and English only.
- Many training sentences were written by AI models, so real speech may differ.
- It copies names and times from the sentence. Your program must work out what they refer to.

## Use

Download the files, then run `ollama create bolchaal -f Modelfile` and `ollama run bolchaal`.
The system prompt must stay exactly: `{SYSTEM}`

## Made from

Fine-tuned with QLoRA from [{BASE_REPO}](https://huggingface.co/{BASE_REPO}) (Apache 2.0), and
compressed to {state["final"]["size"]} with llama.cpp. The weights were changed. Some training
sentences were rewritten by {HELPER.split(":")[0].capitalize()} 4B Instruct (Apache 2.0).
"""


def run() -> None:
    state = State(REAL.run / "state.json") if (REAL.run / "state.json").exists() else {}
    if not state.get("finished"):
        raise Trouble("There is no finished real model to upload yet.")
    from huggingface_hub import HfApi
    from huggingface_hub.errors import LocalTokenNotFoundError

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except LocalTokenNotFoundError:
        raise Trouble("Log in first, in your own terminal: .venv\\Scripts\\hf auth login") from None

    folder = REAL.models / "final"
    (folder / "README.md").write_text(model_card(state), encoding="utf-8", newline="\n")
    shutil.copyfile(BASE / "LICENSE", folder / "LICENSE")
    repo = f"{user}/bolchaal"
    print(f"\nThis will be PUBLIC at https://huggingface.co/{repo}\n")
    for name in FILES:
        print(f"  {(folder / name).stat().st_size / 1e6:9.2f} MB  {name}")
    print(f"\nThe model card says:\n\n{model_card(state)}")
    if input('Type "upload" to publish these files, anything else to stop: ').strip() != "upload":
        print("Nothing was uploaded.")
        return
    api.create_repo(repo, exist_ok=True)
    done = api.upload_folder(
        repo_id=repo, folder_path=folder, allow_patterns=list(FILES), commit_message="bolchaal"
    )
    files = []
    for name in FILES[:2]:
        with (folder / name).open("rb") as data:
            digest = hashlib.file_digest(data, "sha256").hexdigest()
        files.append({"name": name, "size": (folder / name).stat().st_size, "sha256": digest})
    info = {"repo": repo, "revision": done.oid, "files": files}
    RELEASE.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("Uploaded. Commit src/bolchaal/release.json, so the download command finds it.")
