"""A pet-only transfer panel with held-out query identities and real crop geometry."""

import hashlib
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from research.phase6.prepare import read
from research.phase21.prepare import BANDS, geometry, source
from research.phase55.prepare import Gallery, decode


def build(work, base):
    archive = base / "p16/data.bin"
    with archive.open("rb") as stream:
        if (
            hashlib.sha256(stream.read(255000000)).hexdigest()
            != "8550e8ae046058fda9824432b6842178369c2f0eb754d217933567ec24c691d2"
        ):
            raise ValueError("Wrong archive prefix")
    old = read(base / "p16/test")
    history = old + read(base / "p125/test") + read(base / "p55/pets")
    names = {r["source"] for r in history}
    pixels = {r["rgb"] for r in history}
    pool = []
    with tarfile.open(archive, "r|gz") as tar:
        index = -1
        for m in tar:
            if (
                not m.isfile()
                or not m.name.endswith(".jpg")
                or Path(m.name).name.startswith(".")
            ):
                continue
            index += 1
            key = f"pets_{index}"
            if index < 2002 or key in names:
                continue
            blob = tar.extractfile(m).read()
            if not blob.startswith(b"\xff\xd8"):
                continue
            try:
                im = decode(blob)
            except OSError:
                continue
            dig = hashlib.sha256(im.tobytes()).hexdigest()
            if dig in pixels or min(im.size) < 145:
                continue
            pixels.add(dig)
            pool.append((key, blob))
            if len(pool) == 360:
                break
    assert len(pool) == 360
    rng = np.random.default_rng(215011)
    rng.shuffle(pool)
    g = Gallery(work / "test", 215012)
    for j, (key, blob) in enumerate(pool):
        if j < 180:
            g.put(blob, key, "gallery")
        band = list(BANDS)[j % 3]
        q, area = source.alter(
            decode(blob), "combined", True, rng, area_range=BANDS[band]
        )
        if j % 2:
            x = np.asarray(decode(q), np.float32)
            im = Image.fromarray(
                np.clip(
                    x * rng.uniform(0.72, 1.26, (1, 1, 3)) + rng.uniform(-12, 12),
                    0,
                    255,
                ).astype(np.uint8)
            )
            buf = io.BytesIO()
            im.resize(
                (int(rng.integers(245, 369)), 300), Image.Resampling.LANCZOS
            ).save(buf, "JPEG", quality=int(rng.integers(39, 72)))
            q = buf.getvalue()
        g.put(q, key, "reshared" if j % 2 else "combined", area, band)
        assert g.rows[-1]["rgb"] not in pixels
        pixels.add(g.rows[-1]["rgb"])
    for row in old[:620]:
        assert row["kind"] == "gallery"
        g.put(
            (base / "p16/test/images" / row["path"]).read_bytes(),
            row["source"],
            "gallery",
        )
    assert len(g.rows) == len({r["rgb"] for r in g.rows}) == 1160
    g.save()


if __name__ == "__main__":
    geometry(build, *map(Path, sys.argv[1:]))
