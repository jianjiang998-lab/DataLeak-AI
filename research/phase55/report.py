"""Rebuild the public, photo-free dashboard or a private review page."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results/phase55"


def cases(root):
    def thumb(file):
        with Image.open(file) as im:
            im = ImageOps.exif_transpose(im)
            im.thumbnail((530, 420))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode()

    with (RESULTS / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    for name in ["field", "mixed", "pets", "textures", "flowers"]:
        folder = root / name
        with (folder / "images/truth.csv").open() as f:
            rows = list(csv.DictReader(f))
        used = {}
        for p in pairs:
            if p["domain"] != name:
                continue
            tag = (
                "误报"
                if p["truth"] == "0"
                else (
                    "漏检"
                    if p["v55"] == "0"
                    else ("新增" if p["v5"] == "0" else "共同命中")
                )
            )
            key = tag, p["kind"]
            if used.get(key, 0) >= (3 if name == "field" else 1):
                continue
            used[key] = used.get(key, 0) + 1
            left, right = rows[int(p["g"])], rows[int(p["q"])]
            yield {
                "domain": name,
                "kind": p["kind"],
                "tag": tag,
                "a": thumb(folder / "images" / left["path"]),
                "b": thumb(folder / "images" / right["path"]),
                "l": left["source"],
                "r": right["source"],
                "before": p["v5"] == "1",
                "candidate": p["candidate"] == "1",
            }


def render(root=None):
    data = {}
    for key in ("scores", "intervals"):
        with (RESULTS / (key + ".csv")).open() as f:
            data[key] = list(csv.DictReader(f))
    data["cases"] = list(cases(root)) if root else []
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
        "--output", type=Path, default=HERE.parents[1] / "docs/geometry.html"
    )
    a = p.parse_args()
    if a.photos and a.output.resolve().is_relative_to(HERE.parents[1]):
        p.error("Keep image reports outside the source tree.")
    a.output.write_text(render(a.photos), encoding="utf8")
