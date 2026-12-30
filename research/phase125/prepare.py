"""Fresh Oxford-IIIT Pet sources and second-generation JPEG transformations."""

import hashlib
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from research.phase6.prepare import read
from research.phase11.prepare import BANDS
from research.phase55.prepare import Gallery, alter, decode


def build(work, base):
    raw = base / "p55/pets.tar.gz"
    with raw.open("rb") as f:
        if (
            hashlib.sha256(f.read(118108160)).hexdigest()
            != "094e530cda93474ae1f1d94ed7faa44d7ae59c993f1682e4cff60eb16791f15d"
        ):
            raise ValueError("Unexpected archive prefix")
    past = read(base / "p55/pets") + read(base / "p6")
    seen = {r["rgb"] for r in past}
    used = {r["source"] for r in past}
    pool = []
    i = -1
    with tarfile.open(raw, "r|gz") as tar:
        for m in tar:
            if not (
                m.isfile()
                and m.name.endswith(".jpg")
                and not Path(m.name).name.startswith(".")
            ):
                continue
            i += 1
            if i < 800:
                continue
            blob = tar.extractfile(m).read()
            try:
                im = decode(blob)
            except OSError:
                continue
            dig = hashlib.sha256(im.tobytes()).hexdigest()
            if not blob.startswith(b"\xff\xd8") or dig in seen or min(im.size) < 145:
                continue
            key = f"pets_{i}"
            assert key not in used
            seen.add(dig)
            pool.append((key, blob))
            if len(pool) == 240:
                break
    assert len(pool) == 240
    rng = np.random.default_rng(12507)
    rng.shuffle(pool)
    gallery = Gallery(work / "test", 12508)
    for i, (key, blob) in enumerate(pool):
        band = list(BANDS)[i % 3]
        if i < 144:
            gallery.put(blob, key, "gallery")
        query, area = alter(decode(blob), "combined", True, rng, area_range=BANDS[band])
        if i % 2:
            im = decode(query)
            data = np.asarray(im, dtype=np.float32)
            data = np.clip(
                data * rng.uniform(0.7, 1.25, (1, 1, 3)) + rng.uniform(-8, 8), 0, 255
            )
            buf = io.BytesIO()
            Image.fromarray(data.astype(np.uint8)).resize(
                (352, 288), Image.Resampling.LANCZOS
            ).save(buf, "JPEG", quality=42)
            query = buf.getvalue()
        gallery.put(query, key, "reshared" if i % 2 else "combined", area, band)
        assert gallery.rows[-1]["rgb"] not in seen
        seen.add(gallery.rows[-1]["rgb"])
    for n, folder in [(500, "p55/pets"), (856, "p6")]:
        rows = [
            r
            for r in read(base / folder)
            if r["kind"] == "gallery"
            and r["source"] not in {s for s, _ in pool}
            and (folder != "p6" or r["block"] == "fresh")
        ]
        rng.shuffle(rows)
        for r in rows[:n]:
            gallery.put(
                (base / folder / "images" / r["path"]).read_bytes(),
                r["source"],
                "gallery",
            )
    assert len(gallery.rows) == 1740 and len({r["rgb"] for r in gallery.rows}) == 1740
    gallery.save()


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
