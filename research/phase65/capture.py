"""Revisit the recorded signed-out desktop posts. Web contents can change."""

import argparse
import json
from pathlib import Path

from research.phase55 import capture

from .prepare import ACCOUNTS


def run(root):
    source = Path(__file__).resolve().parents[1] / "results/phase65/posts.json"
    posts = json.loads(source.read_text())
    original = capture.URL
    try:
        for key in ACCOUNTS:
            capture.URL = f"https://www.flickr.com/photos/{key}/"
            capture.capture(root / key, posts[key])
    finally:
        capture.URL = original


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
