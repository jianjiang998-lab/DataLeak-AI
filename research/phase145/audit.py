"""Audit full source images separately from the scanner. Do not change source-ID labels."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth


def support(left, right):
    def describe(file):
        with Image.open(file) as im:
            x = ImageOps.exif_transpose(im).convert("L")
            x.thumbnail((768, 768))
            kp, d = cv2.SIFT_create(nfeatures=2500).detectAndCompute(np.array(x), None)
            return np.float32([p.pt for p in kp]), d, np.float32(x.size)

    a, x, sz = describe(left)
    b, y, t = describe(right)
    if x is None or y is None or min(len(x), len(y)) < 2:
        return 0, 0, 0
    m = [
        p
        for p, q in cv2.BFMatcher().knnMatch(x, y, k=2)
        if p.distance < 0.7 * q.distance
    ]
    if len(m) < 6:
        return len(m), 0, 0
    u = np.array([a[p.queryIdx] for p in m])
    v = np.array([b[p.trainIdx] for p in m])
    h, mask = cv2.findHomography(u, v, cv2.RANSAC, 2.5)
    if h is None:
        return len(m), 0, 0
    ok = mask.ravel().astype(bool)
    coverage = min(
        cv2.contourArea(cv2.convexHull(pts[ok] / s)) for pts, s in [(u, sz), (v, t)]
    )
    return len(m), int(ok.sum()), round(coverage, 5)


def audit(base, work, name, n, folder):
    root = work / "test"
    rows = read(root)
    files = {
        r["source"]: base / "p6/images" / r["path"] for r in read(base / "p6")[:10000]
    }
    pairs = scan(folder, rows, "consensus")
    result = []
    for i, j in sorted(set(pairs) - truth(rows, n)):
        left, right = rows[i]["source"], rows[j]["source"]
        m, k, c = support(files[left], files[right])
        result.append(
            {
                "dataset": name,
                "g": i,
                "q": j,
                "left": left,
                "right": right,
                "distinctive": m,
                "inliers": k,
                "coverage": c,
            }
        )
    return result


if __name__ == "__main__":
    base = Path(sys.argv[1])
    cv2.setNumThreads(1)
    d = audit(base, base / "p13", "development", 1000, base / "p13/consensus")
    if "--full" in sys.argv:
        d.extend(audit(base, base / "p145", "test", 1600, base / "p145/ref"))
    print(d)
    write_csv(Path(__file__).resolve().parents[1] / "results/phase145/audit.csv", d)
