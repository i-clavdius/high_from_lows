"""Dynamically re-centre a crop window on a moving object across a sequence.

For a scene with a static background and one dominant moving object, builds a
background model from the temporal median, locates the moving blob in each frame
by background subtraction (largest connected component centroid), and writes a
crop window re-centred on that blob per frame. The resulting tracked crops hold
the object stationary while the background shifts -- genuine inter-frame scene
motion -- which is the condition multi-frame super-resolution needs.

Usage:
    ./.venv/bin/python poc/recentre.py <frames_dir> [--crop 320] [--out DIR]
    ./.venv/bin/python poc/analyze_sequence.py <out_dir>
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from PIL import Image
from scipy import ndimage

EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def load_gray(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")).astype(float) / 255.0


def blob_centroid(diff: np.ndarray, thresh: float, default):
    """Centroid of the largest connected component above ``thresh``."""
    mask = diff > thresh
    lbl, n = ndimage.label(mask)
    if n == 0:
        return default
    sizes = ndimage.sum(mask, lbl, np.arange(1, n + 1))
    biggest = 1 + int(np.argmax(sizes))
    cy, cx = ndimage.center_of_mass(lbl == biggest)
    return cy, cx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frames", help="directory of frame images")
    ap.add_argument("--crop", type=int, default=320, help="crop window edge")
    ap.add_argument("--thresh", type=float, default=0.05,
                    help="background-difference threshold")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "output", "tracked"))
    args = ap.parse_args()

    paths: list[str] = []
    for ext in EXTS:
        paths += sorted(glob.glob(os.path.join(args.frames, ext)))
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 frames in {args.frames}")
    os.makedirs(args.out, exist_ok=True)

    ims = [load_gray(p) for p in paths]
    h, w = ims[0].shape
    bg = np.median(np.stack(ims), axis=0)  # static background model

    for i, im in enumerate(ims):
        cy, cx = blob_centroid(np.abs(im - bg), args.thresh,
                               default=(h / 2, w / 2))
        x0 = int(np.clip(cx - args.crop / 2, 0, max(0, w - args.crop)))
        y0 = int(np.clip(cy - args.crop / 2, 0, max(0, h - args.crop)))
        crop = im[y0:y0 + args.crop, x0:x0 + args.crop]
        Image.fromarray((crop * 255).astype(np.uint8)).save(
            os.path.join(args.out, f"f_{i:04d}.png"))
        print(f" frame {i}: blob centroid=({cy:.0f},{cx:.0f}) "
              f"-> crop at ({y0},{x0})")
    print(f"\nwrote tracked crops to {args.out}/; triage with analyze_sequence.py")


if __name__ == "__main__":
    main()