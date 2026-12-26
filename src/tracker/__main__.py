import argparse
from pathlib import Path

from tracker.app import run

parser = argparse.ArgumentParser(prog="tracker", description="Plots a training log and this PC.")
parser.add_argument("settings", nargs="?", default="tracker.json", help="default: tracker.json")
run(Path(parser.parse_args().settings).resolve())
