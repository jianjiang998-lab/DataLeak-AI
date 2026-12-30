"""Optional SIFT LightGlue inference, with a verified local checkpoint."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .embeddings import sha256
from .geometry import check_geometry

HASH = "5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0"


def load_model(model_dir, device):
    import torch

    try:
        from lightglue import LightGlue
    except ImportError as exc:
        raise RuntimeError(
            "See research/PHASE45.md for LightGlue setup or use --encoder adaptive."
        ) from exc
    home = Path(model_dir).resolve() / "lightglue"
    target = home / "checkpoints/sift_lightglue_v0-1_arxiv.pth"
    if not target.is_file() or sha256(target) != HASH:
        raise ValueError(
            "Missing or incorrect local SIFT LightGlue checkpoint. See research/PHASE45.md."
        )
    old = torch.hub.get_dir()
    try:
        torch.hub.set_dir(str(home))
        return (
            LightGlue(
                features="sift", flash=False, depth_confidence=-1, width_confidence=-1
            )
            .eval()
            .to(device)
        )
    finally:
        torch.hub.set_dir(old)


def match(samples, device, model, batch=12):
    import torch

    def pack(rows):
        v = torch.from_numpy(np.stack(rows)).to(device)
        return {
            "keypoints": v[:, :, :2],
            "image_size": v[:, 0, 4:6],
            "scales": v[:, :, 2],
            "oris": v[:, :, 3],
            "descriptors": v[:, :, 6:],
        }

    groups = defaultdict(list)
    for a, b, info in samples:
        if min(len(a), len(b)) < 8:
            yield {**info, **check_geometry(a, b, [])}
        else:
            groups[len(a), len(b)].append((a, b, info))
    for _, group in sorted(groups.items(), key=lambda x: -len(x[1])):
        for start in range(0, len(group), batch):
            chunk = group[start : start + batch]
            x, y, _ = zip(*chunk, strict=True)
            with torch.inference_mode():
                matches = (
                    model({"image0": pack(x), "image1": pack(y)})["matches0"]
                    .cpu()
                    .numpy()
                )
            for (a, b, info), ids in zip(chunk, matches, strict=True):
                ok = np.flatnonzero(ids >= 0)
                indices = np.column_stack((ok, ids[ok]))
                yield {**info, **check_geometry(a, b, indices)}
