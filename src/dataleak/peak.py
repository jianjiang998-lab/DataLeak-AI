"""Find a distant position with simultaneously competitive tone and detail."""

import cv2
import numpy as np


def ambiguity(a, b, quad):
    """Compare the central match with shifted fits in the same rectified image."""
    corners = np.float32(np.asarray(quad) * [a.shape[1], a.shape[0]] - 0.5)
    pts = np.float32([[0, 0], [64, 0], [64, 64], [0, 64]]) + 63.5
    H = cv2.getPerspectiveTransform(pts, corners)
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    x = cv2.warpPerspective(a, H, (192, 192), flags=flags)
    y = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA)
    valid = cv2.warpPerspective(
        np.ones(a.shape[:2], np.uint8),
        H,
        (192, 192),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
    area = cv2.boxFilter(valid, cv2.CV_32S, (40, 40), normalize=False)[20:-19, 20:-19]
    legal = area == 1600
    yy, xx = np.ogrid[-76:77, -76:77]
    d2 = xx * xx + yy * yy

    def planes(z):
        smooth = cv2.GaussianBlur(z.astype(np.float32), (5, 5), 1.1)
        gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
        return gray, gray - cv2.GaussianBlur(gray, (0, 0), 3.2)

    def match(u, v):
        patch = v[12:-12, 12:-12]
        if patch.std() < 1e-4:
            return np.zeros(legal.shape, dtype=np.float32)
        return cv2.matchTemplate(u, patch, cv2.TM_CCOEFF_NORMED)

    tone, detail = [match(u, v) for u, v in zip(planes(x), planes(y), strict=True)]
    near = float(np.max(detail[d2 <= 9]))
    valid = legal & (d2 >= 100) & (tone > 0.98)
    far = float(np.max(detail[valid], initial=-1))
    return near, far


def ambiguous(files, p):
    from dataleak.evidence import photo

    if p["kind"] != "tiny":
        return False
    near, far = ambiguity(
        photo(files[p["a"]]), photo(files[p["b"]]), p["alignment"]["quad"]
    )
    return far > near - 0.02
