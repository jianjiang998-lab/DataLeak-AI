"""Create a public aggregate page, optionally include local review thumbnails."""

import argparse
import base64
import csv
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def cases(root, folder):
    records = read(root / "truth.csv")
    if len(records) != 7138:
        raise ValueError("Expected the phase 4 benchmark")

    def thumb(i):
        path = (root / records[int(i)]["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Unexpected path")
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((360, 320))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=78)
        return base64.b64encode(buf.getvalue()).decode()

    sizes = Counter()
    review = []
    for row in read(folder / "pairs.csv"):
        if row["positive"] == "0":
            if row["hybrid"] == "1":
                category = "fp" if row["control"] == "1" else "newfp"
            elif row["lightglue"] == "1":
                category = "lgfp"
            else:
                continue
        elif row["hybrid"] == "0":
            category = "rejected" if row["retrieved"] == "1" else "miss"
        elif row["control"] == "0":
            category = "added"
        else:
            continue
        key = (category, row["kind"])
        if category in ("lgfp", "added") and sizes[key] >= 5:
            continue
        sizes[key] += 1
        if (
            records[int(row["g"])]["source"] != row["gallery"]
            or records[int(row["q"])]["source"] != row["source"]
        ):
            raise ValueError("Dataset differs from results")
        review.append(
            {**row, "cat": category, "a": thumb(row["g"]), "b": thumb(row["q"])}
        )
    return review


def render(folder, images=None):
    data = {
        name: read(folder / f"{name}.csv")
        for name in ["scores", "edits", "sensitivity", "misses", "intervals"]
    }
    data["run"] = json.loads((folder / "run.json").read_text())
    data["cases"] = cases(images, folder) if images else []
    template = (HERE / "dashboard.html").read_text(encoding="utf8")
    return template.replace(
        "__JSON__",
        json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--images", type=Path)
    args = p.parse_args()
    if args.images and args.output.resolve().is_relative_to(HERE.parents[1]):
        p.error("Keep photo reports outside the repository.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(args.folder, args.images), encoding="utf8")
