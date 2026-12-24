"""Triage a dumped frame sequence before fusing it.

Reads a directory of frames and reports, per frame (relative to the reference
frame, ``--ref``): the global sub-pixel shift (phase correlation) and the
fraction of pixels that changed. It then prints a verdict on whether multi-frame super-resolution is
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
from scipy import ndimage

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
    ap.add_argument("--ref", type=int, default=0,
                    help="0-based index (negatives allowed) of the reference frame")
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
    if not -len(ims) <= args.ref < len(ims):
        raise SystemExit(f"--ref {args.ref} out of range for {len(ims)} frames")
    ref = args.ref % len(ims)  # allow negative indices
    print(f"{len(ims)} frames @ {ims[0].shape[1]}x{ims[0].shape[0]} working res, "
          f"ref=frame {ref}\n")

    smags, chg_b, chg_a, res_b, res_a = [], [], [], [], []
    for i in range(len(ims)):
        if i == ref:
            continue
        dy, dx = phase_correlation_shift(ims[ref], ims[i], up=8)
        aligned = ndimage.shift(ims[ref], (dy, dx), order=1, mode="reflect")
        d_before = np.abs(ims[ref] - ims[i])
        d_after = np.abs(aligned - ims[i])
        smags.append(float(np.hypot(dy, dx)))
        chg_b.append(float((d_before > args.thresh).mean()))
        chg_a.append(float((d_after > args.thresh).mean()))
        res_b.append(float(d_before.mean()))
        res_a.append(float(d_after.mean()))
        print(f" frame {i:3d}: shift=({dy:+.3f},{dx:+.3f}) |s|={smags[-1]:.3f}px "
              f"changed {chg_b[-1] * 100:5.2f}%->{chg_a[-1] * 100:5.2f}% "
              f"mean|d| {res_b[-1]:.4f}->{res_a[-1]:.4f}")

    print("\nSummary:")
    print(f"  mean |global shift| : {np.mean(smags):.3f} px (max {np.max(smags):.3f})")
    print(f"  changed fraction    : {max(chg_b) * 100:.2f}% before aligning, "
          f"{max(chg_a) * 100:.2f}% after")
    # Real global motion = a consistent shift that actually aligns the frames:
    # after applying it the changed fraction drops to roughly the object-only
    # level. A spurious object-driven shift leaves the residual high.
    aligned = bool(np.mean(smags) >= args.motion_px and max(chg_a) < 0.10)
    if aligned:
        verdict = ("Global camera motion confirmed -> multi-frame SR is viable.")
    elif max(chg_b) > 0.25:
        verdict = ("LARGE scene change -> fusion will ghost; treat as video SR "
                   "or pick a single frame.")
    elif max(chg_b) > 0.05:
        verdict = ("Local object motion over a static background -> SR cannot "
                   "resolve the scene; fusion only denoises (and ghosts the object).")
    else:
        verdict = ("Static background, ~no global shift -> SR adds nothing "
                   "beyond denoising.")
    print(f"  VERDICT: {verdict}")


if __name__ == "__main__":
    main()