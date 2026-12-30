"""Build an open-set panel. Present and absent sources receive identical edits."""

import argparse
import hashlib
import tarfile
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase55.prepare import EDITS, FILES, Gallery, alter, decode, sha256


def prepare(root, data, old, prev, latest, exclude=None):
    panels = [
        old,
        old / "holdout",
        old / "social",
        old / "confirm",
        prev / "probe",
        prev / "screens",
        latest / "check",
    ]
    if exclude is not None:
        panels.append(exclude)
    history = [r for folder in panels for r in read(folder)]
    known = {r["source"] for r in history}
    used = {r["rgb"] for r in history}
    queried = {r["source"] for r in history[10000:]}
    rng = np.random.default_rng(7555 if exclude is None else 7657)
    panel = Gallery(root, 7501 if exclude is None else 7658)

    def add(blob, source, slot):
        image = decode(blob)
        fraction = 1.0
        if slot % 3 == 0:
            w, h = image.size
            a, b = round(0.63246 * w), round(0.63246 * h)
            x, y = rng.integers([w - a + 1, h - b + 1])
            image = image.crop((x, y, x + a, y + b)).resize((w, h))
            fraction = a * b / (w * h)
        kind = EDITS[slot % 4]
        query, area = alter(image, kind, slot % 3 != 2, rng)
        panel.put(
            query, source, kind, fraction * area, ["0.8-2", "2-5", "5-10"][slot % 3]
        )

    for name in ["flowers", "textures"]:
        sources = [
            r
            for r in history[:10000]
            if r["block"] == "fresh"
            and r["source"].startswith(name + "_")
            and r["source"] not in queried
        ]
        rng.shuffle(sources)
        for slot, r in enumerate(sources[:96]):
            add((old / "images" / r["path"]).read_bytes(), r["source"], slot)
        archive, digest = FILES[name]
        if sha256(data / archive) != digest:
            raise ValueError(archive)
        with tarfile.open(data / archive) as tar:
            items = sorted(
                [
                    m
                    for m in tar
                    if m.isfile()
                    and m.name.lower().endswith(".jpg")
                    and not Path(m.name).name.startswith(".")
                    and (name != "textures" or "/images/" in m.name)
                ],
                key=lambda m: m.name,
            )
            ids = [
                i
                for i in rng.permutation(len(items))
                if name + "_" + str(i) not in known
            ][:420]
            chosen = []
            for i in sorted(ids, key=lambda k: items[k].offset):
                blob = tar.extractfile(items[i]).read()
                im = decode(blob)
                rgb = hashlib.sha256(im.tobytes()).hexdigest()
                if rgb in used or min(im.size) < 145:
                    continue
                used.add(rgb)
                chosen.append((blob, name + "_" + str(i)))
            rng.shuffle(chosen)
            assert len(chosen) >= 384
            for slot, (blob, source) in enumerate(chosen[:384]):
                add(blob, source, slot)
        print(name, len(panel.rows), flush=True)
    assert len({r["source"] for r in panel.rows}) == 960
    assert not used.intersection(r["rgb"] for r in panel.rows)
    panel.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "data", "old", "prev", "latest"):
        p.add_argument(name, type=Path)
    p.add_argument("--exclude", type=Path)
    a = p.parse_args()
    prepare(a.root, a.data, a.old, a.prev, a.latest, a.exclude)
