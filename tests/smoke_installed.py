"""Check the packaged CLI in a fresh directory without a model download."""

import json
import shutil
import subprocess
from importlib import metadata, resources
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps


def smoke():
    print("Installed dataleak-ai", metadata.version("dataleak-ai"))
    for name in ("report.html", "chroma.npz", "local_descriptor.npz", "micro.npz"):
        assert resources.files("dataleak").joinpath(name).is_file(), name
    command = shutil.which("dataleak")
    assert command, "Activate the environment containing the installed CLI"
    with TemporaryDirectory() as folder:
        base = Path(folder)
        root = base / "sample dataset"
        for split in ("train", "val", "test"):
            (root / split).mkdir(parents=True)
        photo = Image.fromarray(
            np.random.default_rng(30).integers(0, 256, (64, 64), dtype=np.uint8)
        )
        photo.save(root / "train/a.png")
        shutil.copyfile(root / "train/a.png", root / "val/b.png")
        ImageOps.mirror(photo).save(root / "test/c.png")
        before = {p: p.read_bytes() for p in root.rglob("*.png")}
        subprocess.run(
            [command, str(root), "--lang", "en", "--out", "report"],
            cwd=base,
            check=True,
        )
        assert before == {p: p.read_bytes() for p in root.rglob("*.png")}
        result = json.loads((base / "report/findings.json").read_text(encoding="utf8"))
        assert "Export review" in (base / "report/report.html").read_text(
            encoding="utf8"
        )
        assert len(result["images"]) == 3 and not result["skipped"]
        assert sorted(p["kind"] for p in result["pairs"]) == [
            "exact",
            "mirror",
            "mirror",
        ]


if __name__ == "__main__":
    smoke()
