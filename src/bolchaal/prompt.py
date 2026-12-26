"""The text the model sees. Training, scoring and Ollama all use exactly this."""

from bolchaal.actions import ACTIONS, DETAILS, parse_short, to_json

SYSTEM = "Turn the user's Hinglish or English command into JSON steps."

# The untrained model has never seen our format, so it gets it explained. Otherwise the
# starting score would only measure that it can't guess our action names.
EXAMPLES = {
    "laptop off kar do 5 min baad": "shutdown when=5 min baad",
    "photos ko zip karke spotify khol do": "zip_files files=photos ; open_app app=spotify",
    "steam aur discord chhod ke sab hata do": "close_all_except apps=steam, discord",
    "band karo": "clarify",
    "aaj mausam accha hai": "none",
}


def chat(text: str, system: str = SYSTEM) -> str:
    """One question in Qwen's chat format, up to where the answer starts."""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


END = "<|im_end|>"


def explained_system() -> str:
    lines = [SYSTEM, 'Reply only with {"steps":[...]}. Actions:']
    for action in ACTIONS:
        details = [*action.needs, *(f"{name}?" for name in action.may)]
        lines.append(f"- {action.name}({', '.join(details)}): {action.help}")
    lines.append("Details (copy the words from the command, leave out what is not said):")
    lines += [f"- {name}: {meaning}" for name, meaning in DETAILS.items()]
    lines.append("Examples:")
    lines += [f"{text} -> {to_json(parse_short(short))}" for text, short in EXAMPLES.items()]
    return "\n".join(lines)


def modelfile(gguf_name: str) -> str:
    """The recipe Ollama uses to load the finished model."""
    template = chat("{{ .Prompt }}", "{{ .System }}")
    return (
        f"FROM ./{gguf_name}\n"
        f'TEMPLATE """{template}"""\n'
        f'SYSTEM """{SYSTEM}"""\n'
        f'PARAMETER stop "{END}"\n'
        "PARAMETER temperature 0\n"
        "PARAMETER num_ctx 1024\n"
        "PARAMETER num_predict 200\n"
    )
