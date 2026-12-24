"""Synthetic demonstration: fixed vs tracked vs camera motion, and the SR verdict.

Builds a static textured background with one moving object, then writes three
frame sets derived from the same scene:

  * ``demo_fixed/``   -- a fixed crop window (same pixels every frame): the
    camera is still static and the object still moves, so there is no
    sub-pixel diversity and triage says the scene cannot be resolved.
  * ``demo_tracked/`` -- a crop window re-centred on the object each frame: the
    object is stationary and the background shifts, but the high-contrast
    object dominates the global phase correlation, so the shift measures ~0
    and triage does NOT flip to viable -- tracking cannot rescue the estimate
    once the tracked object becomes the strongest feature in the crop.
  * ``demo_camera/``  -- the textured scene itself shifted between frames (no
    object): genuine scene motion with nothing to dominate the correlation,
    so triage flips to viable -- the clean demonstration case.

Run, then triage all three dirs:
    ./.venv/bin/python poc/demo_tracking.py
    ./.venv/bin/python poc/analyze_sequence.py poc/output/demo_fixed
    ./.venv/bin/python poc/analyze_sequence.py poc/output/demo_tracked
    ./.venv/bin/python poc/analyze_sequence.py poc/output/demo_camera
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image
from scipy import ndimage

W, H = 320, 180          # full frame size
CROP = 120               # crop window edge
N = 6                    # frames
VEL = (8.0, 5.0)         # object velocity per frame (x, y)
RAD = 15                 # object radius

OUT = os.path.join(os.path.dirname(__file__), "output")


def background() -> np.ndarray:
    # Unique, non-periodic smooth field so phase correlation is unambiguous
    # (a periodic texture aliases and corrupts the shift estimate).
    rng = np.random.default_rng(7)
    small = rng.normal(0, 1, (H // 8 + 1, W // 8 + 1))
    field = ndimage.zoom(small, 8, order=3)[:H, :W]
    field = (field - field.min()) / (np.ptp(field) + 1e-9)
    # mid-frequency texture so the background has enough high-frequency energy
    # to dominate the (stationary-object's) correlation peak.
    mid = ndimage.zoom(rng.normal(0, 1, (H // 3 + 1, W // 3 + 1)), 3,
                       order=1)[:H, :W]
    mid = (mid - mid.min()) / (np.ptp(mid) + 1e-9)
    return np.clip(0.2 + 0.4 * field + 0.4 * mid, 0, 1)


def frame(bg: np.ndarray, cx: float, cy: float) -> np.ndarray:
    img = bg.copy()
    yy, xx = np.mgrid[0:H, 0:W]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= RAD ** 2
    img[disk] = 0.95
    return np.clip(img, 0, 1)


def save_crop(img: np.ndarray, cx: float, cy: float, path: str) -> None:
    x0 = int(np.clip(cx - CROP / 2, 0, W - CROP))
    y0 = int(np.clip(cy - CROP / 2, 0, H - CROP))
    crop = img[y0:y0 + CROP, x0:x0 + CROP]
    Image.fromarray((crop * 255).astype(np.uint8)).save(path)


def main() -> None:
    bg = background()
    c0 = np.array([W * 0.35, H * 0.5])
    for sub in ("demo_fixed", "demo_tracked", "demo_camera"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    for k in range(N):
        cx, cy = c0 + np.array(VEL) * k
        img = frame(bg, cx, cy)
        # fixed: same window every frame (anchored at the object's start)
        save_crop(img, c0[0], c0[1],
                  os.path.join(OUT, "demo_fixed", f"f_{k:04d}.png"))
        # tracked: window re-centred on the object each frame
        save_crop(img, cx, cy,
                  os.path.join(OUT, "demo_tracked", f"f_{k:04d}.png"))
        # camera: whole textured scene shifted between frames (no object) --
        # genuine scene motion, the condition SR needs
        shifted = ndimage.shift(bg, (2.0 * k, 1.0 * k), order=1, mode="reflect")
        Image.fromarray((shifted * 255).astype(np.uint8)).save(
            os.path.join(OUT, "demo_camera", f"f_{k:04d}.png"))
    print(f"wrote {N} frames each to demo_fixed/, demo_tracked/, demo_camera/ "
          f"under {OUT}/")


if __name__ == "__main__":
    main()