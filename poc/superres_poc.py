"""
Proof of concept: multi-frame super-resolution from sub-pixel-shifted frames.

Demonstrates the *reconstruction* regime of super-resolution: a series of
low-resolution frames that sample the same scene at slightly different
sub-pixel offsets can be fused back into a single higher-resolution still.

Pipeline
--------
1.  Synthesise a high-resolution scene containing fine detail.
2.  Render N low-resolution frames, each the scene shifted by a known
    sub-pixel offset, box-averaged down, and lightly noised.
3.  Recover each frame's offset from the data alone with phase correlation.
4.  Reconstruct a high-resolution image by iterative back-projection
    (POCS-style regularised least squares).
5.  Compare against naive baselines (single-frame upsample, frame-average
    upsample) with PSNR, and save a comparison figure.

This is a teaching/demonstration PoC, not a production tool: the forward and
backward operators use an approximate (reverse-shift) adjoint, and the scene is
synthetic so ground truth is known and PSNR is meaningful.

Usage
-----
    python superres_poc.py [--scale 4] [--grid 5] [--noise 0.01]
                           [--step 0.05] [--iters 300] [--out output]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from scipy import ndimage

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
#  Scene synthesis
# --------------------------------------------------------------------------- #

def make_scene(h: int, w: int) -> np.ndarray:
    """Synthetic high-resolution scene with fine detail at many frequencies.

    Combines a smooth gradient background, a USAF-style line-pair target, a
    fine checkerboard, sharp geometric shapes, and rendered text. Returns a
    float array in [0, 1].
    """
    yy, xx = np.mgrid[0:h, 0:w]
    x = xx / w
    y = yy / h

    # Smooth background gradient (low frequency only).
    img = 0.15 + 0.55 * (0.5 * x + 0.5 * y)

    # --- USAF-style line-pair target: groups of 3 vertical bars, periods
    # decreasing left-to-right. Tests recovery of mid-to-high frequencies.
    ty0, ty1 = int(0.08 * h), int(0.42 * h)
    tx0, tx1 = int(0.06 * w), int(0.94 * w)
    target = np.zeros((ty1 - ty0, tx1 - tx0))
    n_groups = 6
    group_w = (tx1 - tx0) // n_groups
    for g in range(n_groups):
        # bar period in high-res pixels, shrinking each group
        period = max(2.0, 32.0 / (2 ** g))
        gx0 = g * group_w
        gx1 = min(group_w, (tx1 - tx0) - gx0)
        cols = np.arange(gx0, gx1)
        # three bars: positive, negative, positive within the group
        phase = np.sin(2 * np.pi * cols / (2 * period))
        target[:, gx0:gx1] = np.where(phase[None, :] > 0, 1.0, 0.0)
    img[ty0:ty1, tx0:tx1] = 0.5 + 0.45 * target

    # --- Fine checkerboard patch (high frequency, 2D).
    cy0, cy1 = int(0.52 * h), int(0.92 * h)
    cx0, cx1 = int(0.06 * w), int(0.40 * w)
    check = int(0.02 * w)  # check size in high-res px (a few px)
    checker = (((yy[cy0:cy1, cx0:cx1] // check) +
                (xx[cy0:cy1, cx0:cx1] // check)) % 2).astype(float)
    img[cy0:cy1, cx0:cx1] = 0.15 + 0.7 * checker

    # --- Sharp geometric shapes (edges test localisation).
    # Circle
    ch, cw = int(0.30 * h), int(0.62 * w)
    rad = int(0.13 * min(h, w))
    disk = ((yy - ch) ** 2 + (xx - cw) ** 2) <= rad ** 2
    img[disk] = 0.9
    # Square outline + fill
    sy0, sy1 = int(0.55 * h), int(0.90 * h)
    sx0, sx1 = int(0.55 * w), int(0.92 * w)
    img[sy0:sy1, sx0:sx1] = 0.25
    img[sy0:sy0 + 3, sx0:sx1] = 0.95
    img[sy1 - 3:sy1, sx0:sx1] = 0.95
    img[sy0:sy1, sx0:sx0 + 3] = 0.95
    img[sy0:sy1, sx1 - 3:sx1] = 0.95

    # --- Rendered text (intuitive "can you read it?" detail).
    img = _overlay_text(img, "SUPER-RES", (0.50, 0.47), size=0.05)
    img = _overlay_text(img, "1234567890", (0.50, 0.955), size=0.032)

    return np.clip(img, 0.0, 1.0)


def _overlay_text(img: np.ndarray, text: str, frac_pos, size: float) -> np.ndarray:
    """Draw ``text`` onto ``img`` at a fractional position, via matplotlib."""
    h, w = img.shape
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    fig.patch.set_alpha(0.0)  # transparent background so alpha isolates text
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("none")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)  # match image row order (top = 0)
    ax.axis("off")
    ax.text(frac_pos[0] * w, frac_pos[1] * h, text,
            fontsize=size * h, color="white", family="monospace",
            ha="center", va="center")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., 3].astype(float) / 255.0
    plt.close(fig)
    # buf is the text mask (0 everywhere except the glyphs); composite white text.
    return img * (1 - buf) + buf


# --------------------------------------------------------------------------- #
#  Forward model: high-res scene -> low-res frames
# --------------------------------------------------------------------------- #

def box_average(img: np.ndarray, s: int) -> np.ndarray:
    """Average s x s blocks of ``img`` down by factor ``s``."""
    hh, ww = img.shape
    return img.reshape(hh // s, s, ww // s, s).mean(axis=(1, 3))


def make_shifts(grid: int, span: float) -> list[tuple[float, float]]:
    """A ``grid`` x ``grid`` lattice of sub-pixel offsets, frame 0 as origin.

    Offsets span ``[-span/2, +span/2]`` low-res pixels in each axis; the first
    offset is subtracted so that frame 0 sits at (0, 0).
    """
    vals = np.linspace(-span / 2, span / 2, grid)
    offs = [(a, b) for a in vals for b in vals]
    ref = offs[0]
    return [(a - ref[0], b - ref[1]) for a, b in offs]


def make_frames(hr: np.ndarray, shifts, s: int, noise: float,
                rng: np.random.Generator) -> list[np.ndarray]:
    """Render low-res frames: shift the scene by each offset, box-average, noise."""
    frames = []
    for dy, dx in shifts:
        shifted = ndimage.shift(hr, (dy * s, dx * s), order=1, mode="reflect")
        low = box_average(shifted, s)
        if noise > 0:
            low = low + rng.normal(0.0, noise, low.shape)
        frames.append(np.clip(low, 0.0, 1.0))
    return frames


# --------------------------------------------------------------------------- #
#  Registration: phase correlation with sub-pixel refinement
# --------------------------------------------------------------------------- #

def phase_correlation_shift(ref: np.ndarray, other: np.ndarray, up: int = 16):
    """Estimate the (sub-pixel) shift of ``other`` relative to ``ref``.

    Uses a normalised cross-power spectrum and an upsampled (zero-padded)
    inverse transform so the peak can be localised to ~1/up of a pixel, which
    is far more reliable than parabolic interpolation on the raw correlation.

    Returns (dy, dx) such that ``other`` ~= shift(ref, (dy, dx)).
    """
    ny, nx = ref.shape
    fa = np.fft.fft2(ref)
    fb = np.fft.fft2(other)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-12

    # Zero-pad the spectrum to upsample the correlation by `up`.
    Py, Px = ny * up, nx * up
    hy, hx = ny // 2, nx // 2
    spec = np.zeros((Py, Px), complex)
    spec[:hy, :hx] = cross[:hy, :hx]
    spec[:hy, Px - hx:] = cross[:hy, hx:]
    spec[Py - hy:, :hx] = cross[hy:, :hx]
    spec[Py - hy:, Px - hx:] = cross[hy:, hx:]
    corr = np.fft.ifft2(spec).real

    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    # Wrap to the centre, then undo the upsampling and the sign convention
    # (a shift of d by ref->other places the peak at -d).
    iy = iy - Py if iy > Py // 2 else iy
    ix = ix - Px if ix > Px // 2 else ix
    return -iy / up, -ix / up


def register_frames(frames) -> list[tuple[float, float]]:
    """Estimate each frame's shift relative to frame 0."""
    ref = frames[0]
    return [phase_correlation_shift(ref, f) for f in frames]


# --------------------------------------------------------------------------- #
#  Reconstruction: iterative back-projection (POCS-style)
# --------------------------------------------------------------------------- #

def backproject_fuse(frames, shifts, s: int, step: float, iters: int,
                     smooth: float = 0.0, init=None) -> np.ndarray:
    """Reconstruct a high-res image from low-res frames and their shifts.

    Minimises the data term || boxavg(shift(H, shift_k)) - L_k ||^2 by
    iterative back-projection: project each frame's residual onto the
    high-res grid and accumulate. ``smooth`` (optional) applies a light
    Gaussian blur each iteration to suppress noise. ``init`` (optional) is the
    low-res image to start from; defaults to the first frame.
    """
    base = frames[0] if init is None else init
    lh, lw = base.shape
    hh, ww = lh * s, lw * s
    # Initialise from an upsampled reference frame.
    # grid_mode aligns pixel areas; the default aligns corner pixel centres and
    # displaces the image by up to (s - 1) / 2 high-res pixels.
    hr = ndimage.zoom(base, s, order=3, mode="nearest", grid_mode=True)[:hh, :ww]
    if hr.shape != (hh, ww):  # guard against zoom rounding
        hr = np.pad(hr, ((0, hh - hr.shape[0]), (0, ww - hr.shape[1])))

    ones = np.ones((s, s))
    for _ in range(iters):
        accum = np.zeros_like(hr)
        for k, (dy, dx) in enumerate(shifts):
            pred = box_average(
                ndimage.shift(hr, (dy * s, dx * s), order=1, mode="reflect"), s)
            resid = frames[k] - pred
            up = np.kron(resid, ones)
            accum += ndimage.shift(up, (-dy * s, -dx * s), order=1,
                                   mode="reflect")
        hr = hr + step * accum
        if smooth > 0:
            hr = ndimage.gaussian_filter(hr, smooth)
        hr = np.clip(hr, 0.0, 1.0)
    return hr


def upsample_bicubic(low: np.ndarray, s: int) -> np.ndarray:
    """Upscale a single low-res frame by ``s`` (baseline)."""
    up = ndimage.zoom(low, s, order=3, mode="nearest", grid_mode=True)
    return np.clip(up, 0.0, 1.0)


# --------------------------------------------------------------------------- #
#  Metrics
# --------------------------------------------------------------------------- #

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)  # peak = 1.0 (images in [0, 1])


# --------------------------------------------------------------------------- #
#  Visualisation
# --------------------------------------------------------------------------- #

def save_comparison(gt, single, mean_up, fused, fused_known, path, zoom_box):
    zy0, zy1, zx0, zx1 = zoom_box
    panels = [
        ("Ground truth (high-res)", gt),
        (f"Single-frame upsample\nPSNR {psnr(single, gt):.2f} dB", single),
        (f"Frame-average upsample\nPSNR {psnr(mean_up, gt):.2f} dB", mean_up),
        (f"Multi-frame fusion (est.)\nPSNR {psnr(fused, gt):.2f} dB", fused),
        (f"Multi-frame fusion (known)\nPSNR {psnr(fused_known, gt):.2f} dB",
         fused_known),
    ]

    fig, axes = plt.subplots(2, len(panels), figsize=(3.2 * len(panels), 7.2))
    for ax, (title, im) in zip(axes[0], panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax, (title, im) in zip(axes[1], panels):
        ax.imshow(im[zy0:zy1, zx0:zx1], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    axes[1][0].set_ylabel("zoom", rotation=0, labelpad=28, fontsize=9)
    fig.suptitle("Multi-frame super-resolution: reconstruction vs. baselines",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", type=int, default=4,
                    help="upsampling factor (high-res is this x low-res)")
    ap.add_argument("--low-size", type=int, default=128,
                    help="low-res frame edge length in pixels")
    ap.add_argument("--grid", type=int, default=5,
                    help="sub-pixel shift lattice size (frames = grid^2)")
    ap.add_argument("--span", type=float, default=0.75,
                    help="sub-pixel offset span in low-res pixels")
    ap.add_argument("--noise", type=float, default=0.01,
                    help="Gaussian noise std added to low-res frames")
    ap.add_argument("--step", type=float, default=0.02,
                    help="back-projection step size")
    ap.add_argument("--iters", type=int, default=300,
                    help="back-projection iterations")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="optional Gaussian smoothing per iteration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "output"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    s = args.scale
    lh = args.low_size
    hh, ww = lh * s, lh * s

    print(f"High-res scene      : {hh} x {ww}")
    print(f"Low-res frames      : {lh} x {lh}, {args.grid ** 2} frames")
    print(f"Scale factor        : {s}x  (noise={args.noise})")

    # 1. Ground-truth high-res scene.
    gt = make_scene(hh, ww)

    # 2. Low-res frames at known sub-pixel offsets.
    shifts = make_shifts(args.grid, args.span)
    frames = make_frames(gt, shifts, s, args.noise, rng)

    # 3. Registration: recover offsets from the frames alone.
    est = register_frames(frames)
    reg_err = [np.hypot(e[0] - t[0], e[1] - t[1]) for e, t in zip(est, shifts)]
    print(f"Registration error  : mean {np.mean(reg_err):.4f} px, "
          f"max {np.max(reg_err):.4f} px (low-res px)")

    # 4. Reconstruction.
    fused = backproject_fuse(frames, est, s, args.step, args.iters, args.smooth)
    fused_known = backproject_fuse(frames, shifts, s, args.step, args.iters,
                                   args.smooth)

    # 5. Baselines.
    single = upsample_bicubic(frames[0], s)
    mean_up = upsample_bicubic(np.mean(frames, axis=0), s)

    # 6. Metrics.
    print("\nPSNR vs. ground truth:")
    print(f"  single-frame upsample   : {psnr(single, gt):6.2f} dB")
    print(f"  frame-average upsample  : {psnr(mean_up, gt):6.2f} dB")
    print(f"  fusion (est. shifts)    : {psnr(fused, gt):6.2f} dB")
    print(f"  fusion (known shifts)   : {psnr(fused_known, gt):6.2f} dB")

    # 7. Outputs.
    zoom = (int(0.05 * hh), int(0.45 * hh), int(0.05 * ww), int(0.95 * ww))
    save_comparison(gt, single, mean_up, fused, fused_known,
                    os.path.join(args.out, "comparison.png"), zoom)
    np.save(os.path.join(args.out, "ground_truth.npy"), gt)
    np.save(os.path.join(args.out, "fused.npy"), fused)
    print(f"\nWrote comparison figure and arrays to {args.out}/")


if __name__ == "__main__":
    main()