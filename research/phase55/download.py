"""Retrieve only the paired samples using pinned, verified HTTP byte ranges."""

import argparse
import hashlib
import json
import struct
import subprocess
import zlib
from pathlib import Path

URLS = {
    "recapture": "https://huggingface.co/datasets/leegwang/uhdm/resolve/9b06328be55fbc609c6bb1d60ddc3fdab179c4b2/uhdm.zip",
    "shared": "https://loki.disi.unitn.it/~rvsmud/D2-release.zip",
}


def fetch(root):
    data = root / "real"
    cache = root / "ranges"
    for path in [data, cache]:
        path.mkdir(exist_ok=True, parents=True)
    here = Path(__file__).resolve().parent
    rows = json.loads((here.parent / "results/phase55/sources.json").read_text())
    expected = {
        r[key]: r[key + "_sha"]
        for r in rows
        if r["kind"] in URLS
        for key in ("reference", "query")
    }
    for item in json.loads((here / "ranges.json").read_text()):
        start, size = item["start"], item["size"]
        target = cache / item["sha"]
        if not target.exists():
            tmp = target.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-filesize",
                    str(size),
                    "-r",
                    f"{start}-{start + size - 1}",
                    URLS[item["dataset"]],
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != item["sha"]:
                raise ValueError("Unexpected download contents")
            tmp.replace(target)
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha"]:
            raise ValueError("Cache checksum mismatch")
        for filename, offset, length in item["files"]:
            if (
                filename != Path(filename).name
                or raw[offset : offset + 4] != b"PK\x03\x04"
            ):
                raise ValueError(filename)
            begin = offset + 30 + sum(struct.unpack_from("<HH", raw, offset + 26))
            blob = zlib.decompress(raw[begin : begin + length], -15)
            if hashlib.sha256(blob).hexdigest() != expected.pop(filename):
                raise ValueError(filename)
            (data / filename).write_bytes(blob)
    if expected:
        raise ValueError("Missing archive members")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    fetch(p.parse_args().root)
