"""Out-of-domain pet verification, with distinct query IDs and a pet-only gallery."""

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
    archive = work / "data.bin"
    with archive.open("rb") as stream:
        if (
            hashlib.sha256(stream.read(255000000)).hexdigest()
            != "8550e8ae046058fda9824432b6842178369c2f0eb754d217933567ec24c691d2"
        ):
            raise ValueError("Wrong Oxford-IIIT Pet prefix")
    old = read(base / "p55/pets") + read(base / "p125/test")
    history = {r["source"] for r in old}
    pixels = {r["rgb"] for r in old}
    i = -1
    pool = []
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            if not (
                m.isfile()
                and m.name.endswith(".jpg")
                and not Path(m.name).name.startswith(".")
            ):
                continue
            i += 1
            if i < 1100:
                continue
            blob = tar.extractfile(m).read()
            try:
                im = decode(blob)
            except OSError:
                continue
            dig = hashlib.sha256(im.tobytes()).hexdigest()
            if not blob.startswith(b"\xff\xd8") or dig in pixels or min(im.size) < 145:
                continue
            key = f"pets_{i}"
            if key in history:
                continue
            pixels.add(dig)
            pool.append((key, blob))
            if len(pool) == 900:
                break
    assert len(pool) == 900
    rng = np.random.default_rng(16002)
    rng.shuffle(pool)
    g = Gallery(work / "test", 16003)
    for j, (key, blob) in enumerate(pool):
        if j < 300 or j >= 600:
            g.put(blob, key, "gallery")
        if j >= 600:
            continue
        band = list(BANDS)[j % 3]
        q, area = alter(decode(blob), "combined", True, rng, area_range=BANDS[band])
        if j % 2:
            x = np.asarray(decode(q), np.float32)
            im = Image.fromarray(
                np.clip(
                    x * rng.uniform(0.74, 1.22, (1, 1, 3)) + rng.uniform(-12, 12),
                    0,
                    255,
                ).astype(np.uint8)
            )
            buf = io.BytesIO()
            im.resize((rng.choice([209, 383]), 288), Image.Resampling.LANCZOS).save(
                buf, "JPEG", quality=42
            )
            q = buf.getvalue()
        g.put(q, key, "stretched" if j % 2 else "combined", area, band)
        assert g.rows[-1]["rgb"] not in pixels
        pixels.add(g.rows[-1]["rgb"])
    for row in read(base / "p55/pets")[:400]:
        assert row["kind"] == "gallery"
        g.put(
            (base / "p55/pets/images" / row["path"]).read_bytes(),
            row["source"],
            "gallery",
        )
    assert len(g.rows) == len({r["rgb"] for r in g.rows}) == 1600
    g.save()


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
