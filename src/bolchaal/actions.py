"""Every action the model can predict. To add one, add a line to ACTIONS (and some seeds).

This project only predicts actions. Nothing here, or anywhere else, carries one out.
"""

import json
import re
from dataclasses import dataclass

# What each detail means. Values are always copied from the sentence.
# Pointing words (ye, wo, mera, my, the) at the start are left out.
DETAILS = {
    "when": "time or delay, copied whole, like '10 min baad' or 'raat 11 baje'",
    "amount": "how much to change by, like '10' or '20%'",
    "level": "the exact level wanted, like '50' or '50%'",
    "app": "app name",
    "apps": "list of app names to keep open",
    "mode": "mode name, like 'padhai'",
    "description": "words describing the file",
    "files": "which files; left out if they come from the step before or are not named",
    "size": "wanted size, like '800 px' or '50%'",
    "format": "wanted image format, like 'png'",
    "folder": "folder name",
    "duration": "how long, like '10 min'",
    "text": "what to be reminded of",
    "what": "song, singer, mood, playlist or video",
    "where": "the app or site named for it, like 'yt' or 'spotify'",
    "site": "website name",
    "query": "words to search for",
}


@dataclass(frozen=True)
class Action:
    name: str
    help: str
    needs: tuple[str, ...] = ()
    may: tuple[str, ...] = ()
    risky: bool = False  # doing this by mistake loses work, so mistakes cost more


ACTIONS = [
    Action("shutdown", "turn the PC off", may=("when",), risky=True),
    Action("restart", "restart the PC", may=("when",), risky=True),
    Action("sleep", "put the PC to sleep", may=("when",), risky=True),
    Action("cancel_power", "cancel a planned shutdown, restart or sleep", risky=True),
    Action("volume_up", "louder", may=("amount",)),
    Action("volume_down", "quieter", may=("amount",)),
    Action("volume_set", "set volume to a level", needs=("level",)),
    Action("volume_mute", "no sound"),
    Action("volume_unmute", "sound back on after mute"),
    Action("brightness_up", "brighter screen", may=("amount",)),
    Action("brightness_down", "dimmer screen", may=("amount",)),
    Action("brightness_set", "set brightness to a level", needs=("level",)),
    Action("wifi_on", "turn Wi-Fi on"),
    Action("wifi_off", "turn Wi-Fi off"),
    Action("bluetooth_on", "turn Bluetooth on"),
    Action("bluetooth_off", "turn Bluetooth off"),
    Action("hotspot_on", "turn hotspot on"),
    Action("hotspot_off", "turn hotspot off"),
    Action("open_app", "open an app", needs=("app",)),
    Action("close_app", "close an app", needs=("app",), risky=True),
    Action("close_all_except", "close everything except these", needs=("apps",), risky=True),
    Action("start_mode", "start a mode like padhai, gaming, hostel", needs=("mode",)),
    Action("find_file", "find a file", needs=("description",)),
    Action("resize_images", "make images smaller or a given size", may=("files", "size")),
    Action("convert_images", "change image format", needs=("format",), may=("files",)),
    Action("zip_files", "zip files", may=("files",)),
    Action("clean_folder", "clean up a folder", needs=("folder",), risky=True),
    Action("set_timer", "start a timer", needs=("duration",)),
    Action("set_reminder", "remind about something", needs=("text",), may=("when",)),
    Action("music_play", "play music or a video", may=("what", "where")),
    Action("music_pause", "pause or stop music"),
    Action("music_next", "next song"),
    Action("music_previous", "previous song"),
    Action("open_mail", "open the user's mail inbox"),
    Action("open_site", "open a website in the browser", needs=("site",)),
    Action("web_search", "search the internet", needs=("query",), may=("where",)),
    Action("record_start", "start recording the screen"),
    Action("record_stop", "stop and save the screen recording"),
    Action("buffer_start", "start the replay buffer, so that clips can be saved"),
    Action("buffer_stop", "stop the replay buffer"),
    Action("clip_save", "clip: save what just happened in the game", may=("duration",)),
    Action("screenshot", "take a screenshot"),
    Action("lock_pc", "lock the PC"),
    Action("undo", "undo the last thing"),
    Action("clarify", "the request is unclear or a needed detail is missing"),
    Action("none", "not a command, or no action fits, or the user says NOT to do it"),
]
BY_NAME = {action.name: action for action in ACTIONS}
SPECIAL = ("clarify", "none")  # always alone, never mixed with other steps

Step = dict  # {"action": "shutdown", "when": "10 min baad"}


def problems(steps: object) -> list[str]:
    """Why this is not a valid answer. Empty when it is fine."""
    if not isinstance(steps, list) or not steps:
        return ["there must be at least one step"]
    found = []
    for step in steps:
        action = BY_NAME.get(step.get("action")) if isinstance(step, dict) else None
        if action is None:
            found.append("unknown action")
            continue
        details = {key: value for key, value in step.items() if key != "action"}
        for name in action.needs:
            if name not in details:
                found.append(f"{action.name} needs {name}")
        for name, value in details.items():
            if name not in action.needs + action.may:
                found.append(f"{action.name} has no {name}")
            elif name == "apps":
                if not (isinstance(value, list) and value and all(_is_text(v) for v in value)):
                    found.append("apps must be a list of names")
            elif not _is_text(value):
                found.append(f"{name} must be text")
        if action.name in SPECIAL and len(steps) > 1:
            found.append(f"{action.name} must be the only step")
    return found


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def to_json(steps: list[Step]) -> str:
    """The exact text the model learns to write."""
    return json.dumps({"steps": steps}, ensure_ascii=False, separators=(",", ":"))


def from_json(text: str) -> list[Step] | None:
    """Read the model's text. None if it is not a valid answer.

    Two harmless slips are allowed: anything after the JSON, and a number without quotes.
    """
    try:
        steps = json.JSONDecoder(parse_int=str, parse_float=str).raw_decode(text.strip())[0][
            "steps"
        ]
    except (ValueError, TypeError, KeyError):
        return None
    return None if problems(steps) else steps


def schema() -> dict:
    """The same rules as a JSON Schema, for programs that use the model."""
    options = []
    for action in ACTIONS:
        fields: dict = {"action": {"const": action.name}}
        for name in action.needs + action.may:
            fields[name] = {"type": "string", "minLength": 1}
            if name == "apps":
                fields[name] = {"type": "array", "items": fields[name], "minItems": 1}
        options.append(
            {
                "type": "object",
                "properties": fields,
                "required": ["action", *action.needs],
                "additionalProperties": False,
            }
        )
    return {
        "type": "object",
        "properties": {"steps": {"type": "array", "minItems": 1, "items": {"anyOf": options}}},
        "required": ["steps"],
        "additionalProperties": False,
    }


# The short way answers are written in seed files:  resize_images files=photos ; zip_files


def parse_short(line: str) -> list[Step]:
    steps = []
    for part in line.split(";"):
        name, _, rest = part.strip().partition(" ")
        step: Step = {"action": name}
        pieces = re.split(rf"\b({'|'.join(DETAILS)})=", rest)
        for key, value in zip(pieces[1::2], pieces[2::2]):
            value = value.strip()
            step[key] = [v.strip() for v in value.split(",")] if key == "apps" else value
        steps.append(step)
    if wrong := problems(steps):
        raise ValueError(f"{line!r}: {', '.join(wrong)}")
    return steps


def to_short(steps: list[Step]) -> str:
    parts = []
    for step in steps:
        words = [step["action"]]
        for key, value in step.items():
            if key != "action":
                words.append(f"{key}={', '.join(value) if isinstance(value, list) else value}")
        parts.append(" ".join(words))
    return " ; ".join(parts)
