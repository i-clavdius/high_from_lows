"""Visual-only multi-frame fusion for real (no ground truth) frame sequences.

Treats a directory of frames as the low-res input, registers them with phase
correlation, fuses them into a higher-resolution still by iterative
back-projection, and writes a side-by-side comparison (single-frame upsample vs
frame-average vs fusion) for visual inspection. There is no ground truth, so no
PSNR is reported -- judge by eye.

Grayscale only (colour channels are discarded); this is a demonstration tool.

Usage:
    ./.venv/bin/python poc/fuse_real.py <frames_dir> [--scale 4] [--low-size 320]
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from superres_poc import (backproject_fuse, phase_correlation_shift,
                          upsample_bicubic)

EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def load_gray(path: str, low_size: int) -> np.ndarray:
    """Grayscale float [0,1], longest edge scaled to ``low_size``."""
    im = Image.open(path).convert("L")
    w, h = im.size
    sc = low_size / max(w, h)
    w, h = max(2, int(w * sc)), max(2, int(h * sc))
    w -= w % 2  # even dims keep the FFT quadrant padding well-defined
    h -= h % 2
    im = im.resize((w, h))
    return np.asarray(im).astype(float) / 255.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frames", help="directory of frame images")
    ap.add_argument("--ref", type=int, default=0,
                    help="0-based index (negatives allowed) of the frame used as "
                         "the registration/enhancement basis")
    ap.add_argument("--scale", type=int, default=4, help="upsampling factor")
    ap.add_argument("--low-size", type=int, default=320,
                    help="working low-res longest edge (frames are downscaled)")
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "output"))
    args = ap.parse_args()

    paths: list[str] = []
    for ext in EXTS:
        paths += sorted(glob.glob(os.path.join(args.frames, ext)))
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 frames in {args.frames}")
    os.makedirs(args.out, exist_ok=True)

    ims = [load_gray(p, args.low_size) for p in paths]
    if not -len(ims) <= args.ref < len(ims):
        raise SystemExit(f"--ref {args.ref} out of range for {len(ims)} frames")
    ref = args.ref % len(ims)  # allow negative indices
    print(f"{len(ims)} frames @ {ims[0].shape[1]}x{ims[0].shape[0]} (low-res), "
          f"upscale {args.scale}x, basis=frame {ref}")

    shifts = [phase_correlation_shift(ims[ref], f, up=8) for f in ims]
    for i, (dy, dx) in enumerate(shifts):
        print(f" frame {i}: shift=({dy:+.3f},{dx:+.3f})")

    smag = float(np.mean([np.hypot(dy, dx) for dy, dx in shifts]))
    if smag < 0.2:
        print("\nNOTE: near-zero global shift across frames (static camera). There "
              "is no sub-pixel diversity to exploit, so fusion cannot add "
              "resolution and will resemble the frame-average; it can only "
              "denoise. Run analyze_sequence.py for a full triage.")

    fused = backproject_fuse(ims, shifts, args.scale, args.step, args.iters,
                             init=ims[ref])
    single = upsample_bicubic(ims[ref], args.scale)
    mean_up = upsample_bicubic(np.mean(ims, axis=0), args.scale)

    panels = [(f"basis frame {ref}", ims[ref]),
              (f"single-frame upsample", single),
              (f"frame-average upsample", mean_up),
              (f"multi-frame fusion", fused)]
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(3.4 * len(panels), 3.6))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Real frames: fusion vs baselines (no ground truth -- judge by eye)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(args.out, "comparison_real.png"), dpi=130)
    plt.close(fig)

    Image.fromarray((fused * 255).astype(np.uint8)).save(
        os.path.join(args.out, "fused_real.png"))
    print(f"\nWrote comparison_real.png and fused_real.png to {args.out}/")


if __name__ == "__main__":
    main()