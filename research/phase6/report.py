"""Build a self-contained results page. Photo mode is only for local review."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

from .prepare import read

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results/phase6"


def examples(root, pairs):
    def thumb(path):
        with Image.open(path) as f:
            im = ImageOps.exif_transpose(f)
            im.thumbnail((440, 340))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=84)
            return base64.b64encode(buf.getvalue()).decode()

    for group in ["mixed", "field", "social", "confirm", "holdout"]:
        folder = (root.parent / "p55" if group in ("mixed", "field") else root) / group
        rows = read(folder)
        used = {}
        for r in pairs:
            if r["scope"] != group:
                continue
            if r["truth"] == "0":
                label = "残留误报" if r["v6"] == "1" else "排除误报"
            elif r["v6"] == "0":
                label = "漏检"
            else:
                label = "新找回" if r["v55"] == "0" else "共同命中"
            key = (label, r["kind"])
            if used.get(key, 0) >= 2:
                continue
            used[key] = used.get(key, 0) + 1
            a, b = [rows[int(r[k])] for k in ("g", "q")]
            if int(a["source"] == b["source"]) != int(r["truth"]):
                raise ValueError("Source order mismatch")
            yield {
                "scope": group,
                "label": label,
                "a": thumb(folder / "images" / a["path"]),
                "b": thumb(folder / "images" / b["path"]),
                "left": a["source"],
                "right": b["source"],
                "old": r["v55"],
                "new": r["v6"],
            }


def render(root=None):
    data = {}
    for k in ("retrieval", "geometry", "scores", "pairs", "intervals"):
        with (RESULTS / (k + ".csv")).open() as f:
            data[k] = list(csv.DictReader(f))
    pairs = data.pop("pairs")
    data["cases"] = list(examples(root, pairs)) if root else []
    data["training"] = json.loads((RESULTS / "fit.json").read_text())
    return (
        (HERE / "dashboard.html")
        .read_text(encoding="utf8")
        .replace(
            "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--photos", type=Path)
    p.add_argument(
        "--output", type=Path, default=HERE.parents[1] / "docs/retrieval.html"
    )
    a = p.parse_args()
    if a.photos and a.output.resolve().is_relative_to(HERE.parents[1]):
        p.error("Keep image reports outside the source tree.")
    a.output.write_text(render(a.photos), encoding="utf8")
