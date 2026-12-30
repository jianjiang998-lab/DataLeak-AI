"""A second, larger pooled index. No sources reused from the exploratory run."""

import argparse
import tarfile
from pathlib import Path

import numpy as np

from .prepare import EDITS, FILES, SEEDS, Gallery, alter, decode, sha256


def mixed(root, old):
    group = Gallery(root / "mixed", 5590)
    for name in ("flowers", "textures"):
        file, digest = FILES[name]
        if sha256(old / file) != digest:
            raise ValueError("Archive mismatch")
        with tarfile.open(old / file) as tar:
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
            select = np.random.default_rng(SEEDS[name]).permutation(len(items))[
                2500:3220
            ]
            # DTD indices 1311 and 1281 are pixel-identical. 1281 was used earlier.
            if name == "textures":
                select[select == 1311] = np.random.default_rng(SEEDS[name]).permutation(
                    len(items)
                )[3220]
            rng = np.random.default_rng(SEEDS[name] + 5555)
            slots = rng.permutation(720)
            for j in sorted(range(len(select)), key=lambda j: items[select[j]].offset):
                i = select[j]
                slot = slots[j]
                blob = tar.extractfile(items[i]).read()
                source = f"{name}_{i}"
                group.put(blob, source, "gallery" if slot < 600 else "negative")
                if slot < 400:
                    kind = EDITS[slot // 100]
                    tiny = slot % 2 == 0
                    query, area = alter(decode(blob), kind, tiny, rng)
                    group.put(query, source, kind, area, "2-5" if tiny else "5-10")
    group.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    a = p.parse_args()
    mixed(a.root, a.old)
