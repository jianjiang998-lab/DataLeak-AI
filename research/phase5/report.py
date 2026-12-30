"""Aggregate dashboard. Photo samples are only written outside the repository."""

import argparse
import base64
import csv
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results/phase5"


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def samples(folder, root):
    truth = {
        k: read(root / "confirm" / k / "images/truth.csv")
        for k in ("flowers", "textures")
    }
    selected = Counter()
    for r in read(folder / "pairs.csv"):
        if r["truth"] == "0":
            if r["v5"] != "1":
                continue
            cat = "false"
        elif r["v5"] == "0":
            cat = "miss"
        elif r["core"] == "0":
            cat = "rotation"
        elif r["old_full"] == "0":
            cat = "gain"
        else:
            continue
        domain = r["domain"]
        key = cat, domain, r["kind"]
        if selected[key] >= 4:
            continue
        selected[key] += 1

        def thumb(index, domain=domain):
            folder = root / "confirm" / domain / "images"
            path = (folder / truth[domain][int(index)]["path"]).resolve()
            if not path.is_relative_to(folder.resolve()):
                raise ValueError("Unexpected source")
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((380, 300))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=81)
                return base64.b64encode(buf.getvalue()).decode()

        yield {**r, "cat": cat, "a": thumb(r["g"]), "b": thumb(r["q"])}


def render(root=None):
    data = {}
    for cohort, folder in (("first", RESULTS), ("confirm", RESULTS / "confirmation")):
        data[cohort] = {
            k: read(folder / (k + ".csv"))
            for k in ("scores", "edits", "ablations", "intervals")
        }
    data["cases"] = list(samples(RESULTS / "confirmation", root)) if root else []
    return (
        (HERE / "dashboard.html")
        .read_text(encoding="utf8")
        .replace(
            "__JSON__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--photos", type=Path)
    p.add_argument(
        "--output", type=Path, default=HERE.parents[1] / "docs/transfer.html"
    )
    a = p.parse_args()
    if a.photos and a.output.resolve().is_relative_to(HERE.parents[1]):
        p.error("Keep image reports outside the project directory.")
    a.output.write_text(render(a.photos), encoding="utf8")
