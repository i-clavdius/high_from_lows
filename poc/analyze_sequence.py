"""Triage a dumped frame sequence before fusing it.

Reads a directory of frames and reports, per frame (relative to frame 0):
the global sub-pixel shift (phase correlation) and the fraction of pixels that
changed. It then prints a verdict on whether multi-frame super-resolution is
likely to help:

  * sub-pixel global motion present  -> SR is viable;
  * static background, ~no shift     -> SR adds nothing beyond denoising;
  * large scene change               -> fusion will ghost; pick a frame.

Usage:
    ./.venv/bin/python poc/analyze_sequence.py <frames_dir> [--work 240]
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from PIL import Image

from superres_poc import phase_correlation_shift

EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def load_gray(path: str, work: int) -> np.ndarray:
    """Grayscale float [0,1], longest edge scaled to ``work``."""
    im = Image.open(path).convert("L")
    w, h = im.size
    sc = work / max(w, h)
    w, h = max(2, int(w * sc)), max(2, int(h * sc))
    w -= w % 2  # even dims keep the FFT quadrant padding well-defined
    h -= h % 2
    im = im.resize((w, h))
    return np.asarray(im).astype(float) / 255.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frames", help="directory of frame images")
    ap.add_argument("--work", type=int, default=240,
                    help="working resolution (longest edge) for analysis")
    ap.add_argument("--thresh", type=float, default=0.05,
                    help="per-pixel difference counted as 'changed'")
    ap.add_argument("--motion-px", type=float, default=0.2,
                    help="global shift magnitude treated as real motion")
    args = ap.parse_args()

    paths: list[str] = []
    for ext in EXTS:
        paths += sorted(glob.glob(os.path.join(args.frames, ext)))
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 frames in {args.frames}")

    ims = [load_gray(p, args.work) for p in paths]
    print(f"{len(ims)} frames @ {ims[0].shape[1]}x{ims[0].shape[0]} working res\n")

    smags, changed = [], []
    for i in range(1, len(ims)):
        dy, dx = phase_correlation_shift(ims[0], ims[i], up=8)
        d = np.abs(ims[0] - ims[i])
        smags.append(float(np.hypot(dy, dx)))
        changed.append(float((d > args.thresh).mean()))
        print(f" frame {i:3d}: shift=({dy:+.3f},{dx:+.3f}) |s|={smags[-1]:.3f}px "
              f"changed={changed[-1] * 100:5.2f}% mean|d|={d.mean():.4f}")

    print("\nSummary:")
    print(f"  mean |global shift| : {np.mean(smags):.3f} px (max {np.max(smags):.3f})")
    print(f"  max changed fraction: {max(changed) * 100:.2f}%")
    if max(changed) > 0.25:
        verdict = ("LARGE scene change -> fusion will ghost; treat as video SR "
                   "or pick a single frame.")
    elif np.mean(smags) >= args.motion_px:
        verdict = ("Sub-pixel global motion present -> multi-frame SR is viable.")
    else:
        verdict = ("Static background, ~no global shift -> SR adds nothing "
                   "beyond denoising.")
    print(f"  VERDICT: {verdict}")


if __name__ == "__main__":
    main()