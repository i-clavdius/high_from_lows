"""Object-level multi-frame super-resolution onto a reference frame.

Follows one roughly rigid object through a sequence and fuses *its* pixels onto
the reference frame, whatever the camera and background are doing:

  1. register: starting at the reference frame and working outwards, align the
     object box to every other frame with a coarse shift/scale search followed
     by robust, gradient-weighted Gauss-Newton (inverse compositional). Edges
     and corners carry the weight; flat areas contribute nothing. Each frame is
     refined directly against the reference, so errors do not accumulate.
  2. reject: frames that correlate poorly are dropped, and pixels that disagree
     with the consensus (occlusion, background, reflections) are down-weighted.
  3. fuse: solve one regularised least-squares problem in which every observed
     pixel is an area integral of the high-res object seen through its warp.

``--patch`` (repeatable) fuses a small flat part of the object, such as a number
plate or grille, on its own. Each patch starts from the whole-object warp, so it
inherits its scale, and then corrects only its own shift.

Luminance is super-resolved; colour is interpolated from the reference frame.

``--validate`` measures the result: every frame is halved, the object is
reconstructed at 2x from the halved frames only, and the outcome is scored
against the real reference frame. The "single-frame solve" uses the same solver
on the reference alone, so the gap to it is what the extra frames contribute.

Mark the object in a window with ``--pick``, or give ``--box`` in pixels. Marks
are made on one frame (``--box-frame``) and followed from there. Unless ``--ref``
is given, the reference is the largest view of the object that still matches
both neighbouring frames well.

Usage:
    ./.venv/bin/python poc/fuse_object.py <frames_dir> --pick
    ./.venv/bin/python poc/fuse_object.py <frames_dir> --ref 3 \
        --box X0 Y0 X1 Y1 [--scale 2] [--model affine] [--validate]
"""

from __future__ import annotations

import argparse
import glob
import os
import shlex
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse.linalg import LinearOperator, cg

EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
MODELS = ("translation", "similarity", "affine", "homography")


# ----------------------------- registration -------------------------------- #

def apply_h(H, x, y):
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    return ((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w,
            (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w)


def sample(im, x, y, order=1):
    return ndimage.map_coordinates(im, [y, x], order=order, mode="nearest")


def basis(model, x, y, gx, gy):
    """Steepest-descent images and the map from parameters to a 3x3 update."""
    if model == "translation":
        cols = [gx, gy]
        def mat(p): return np.array([[1, 0, p[0]], [0, 1, p[1]], [0, 0, 1.]])
    elif model == "similarity":
        cols = [gx * x + gy * y, gy * x - gx * y, gx, gy]
        def mat(p): return np.array([[1 + p[0], -p[1], p[2]],
                                     [p[1], 1 + p[0], p[3]], [0, 0, 1.]])
    else:
        cols = [gx * x, gx * y, gx, gy * x, gy * y, gy]
        if model == "homography":
            r = gx * x + gy * y
            cols += [-r * x, -r * y]
        def mat(p):
            q = list(p[6:]) if len(p) > 6 else [0., 0.]
            return np.array([[1 + p[0], p[1], p[2]],
                             [p[3], 1 + p[4], p[5]], [q[0], q[1], 1.]])
    return np.stack(cols, 1), mat


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def register(ref, other, box, init, model, search):
    """Homography taking reference pixel coordinates to ``other``'s; and NCC."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2
    size = max(x1 - x0, y1 - y0) / 2
    # Normalised coordinates (centre 0, half-size 1) keep the solve conditioned.
    N = np.array([[size, 0, cx], [0, size, cy], [0, 0, 1.]])
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    xn, yn = (xx.ravel() - cx) / size, (yy.ravel() - cy) / size
    G = init @ N

    # Coarse search on blurred images: shift and scale about the prediction.
    if search > 0:
        sig = 2.0
        rb, ob = (ndimage.gaussian_filter(i, sig) for i in (ref, other))
        t = rb[y0:y1:3, x0:x1:3].ravel()
        sx = ((xx[::3, ::3] - cx) / size).ravel()
        sy = ((yy[::3, ::3] - cy) / size).ravel()
        def best(cands):
            return max(cands, key=lambda c: ncc(
                t, sample(ob, *apply_h(shifted(c), sx, sy))))
        def shifted(c):
            T = np.array([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1.]])
            return T @ G @ np.diag([c[2], c[2], 1.])
        r = np.arange(-search, search + 1, 4)
        c = best([(dx, dy, s) for s in (.85, .92, 1, 1.08, 1.17)
                  for dx in r for dy in r])
        c = best([(c[0] + dx, c[1] + dy, c[2] * s) for s in (.96, 1, 1.04)
                  for dx in range(-3, 4) for dy in range(-3, 4)])
        G = shifted(c)

    corr = 0.0
    for sig, iters in ((2.0, 30), (1.0, 30), (0.6, 40)):
        rb, ob = (ndimage.gaussian_filter(i, sig) for i in (ref, other))
        gy, gx = np.gradient(rb)
        t = rb[y0:y1, x0:x1].ravel()
        J, mat = basis(model, xn, yn, gx[y0:y1, x0:x1].ravel() * size,
                       gy[y0:y1, x0:x1].ravel() * size)
        # Two extra unknowns absorb exposure (gain and bias) changes.
        A = np.concatenate([J, t[:, None], np.ones((t.size, 1))], 1)
        ob = ndimage.spline_filter(ob, order=3)
        for _ in range(iters):
            v = ndimage.map_coordinates(ob, apply_h(G, xn, yn)[::-1], order=3,
                                        mode="nearest", prefilter=False)
            gain = v.std() / (t.std() + 1e-9)
            e = (v - v.mean()) / (gain + 1e-9) + t.mean() - t
            k = 1.345 * 1.4826 * np.median(np.abs(e - np.median(e))) + 1e-6
            w = np.minimum(1.0, k / (np.abs(e) + 1e-12))
            Aw = A * w[:, None]
            with np.errstate(all="ignore"):  # spurious Accelerate warnings
                AtA, Ate = Aw.T @ A, Aw.T @ e
            if not (np.isfinite(AtA).all() and np.isfinite(Ate).all()):
                raise FloatingPointError("registration diverged")
            p = np.linalg.lstsq(AtA, Ate, rcond=None)[0][:J.shape[1]]
            G = G @ np.linalg.inv(mat(p))
            G /= G[2, 2]
            if np.abs(p).max() * size < 1e-3:
                break
        corr = ncc(t, v)
    H = G @ np.linalg.inv(N)
    return H / H[2, 2], corr


def register_all(ims, ref, box, model, search, span=None):
    """Track outwards from ``ref``, predicting from the neighbouring frame.

    Frames further than ``span`` away are left out (None).
    """
    span = len(ims) if span is None else span
    out = {ref: (np.eye(3), 1.0)}

    def walk(order):
        prev, res = np.eye(3), {}
        for k in order:
            res[k] = register(ims[ref], ims[k], box, prev, model, search)
            prev = res[k][0]
        return res
    with ThreadPoolExecutor(2) as ex:
        for r in ex.map(walk, (
                range(ref - 1, max(-1, ref - span - 1), -1),
                range(ref + 1, min(len(ims), ref + span + 1)))):
            out.update(r)
    return [out.get(k) for k in range(len(ims))]


def moved(H, box):
    """Bounding box of ``box`` after the warp ``H``."""
    x0, y0, x1, y1 = box
    x, y = apply_h(H, np.array([x0, x1, x0, x1], float),
                   np.array([y0, y0, y1, y1], float))
    return tuple(int(round(v)) for v in (x.min(), y.min(), x.max(), y.max()))


def follow(ims, start, box, search, min_link=0.8):
    """Follow a marked box frame by frame: {frame: (warp, link)}.

    ``link`` is how well a frame matches the one before it on the way out from
    ``start``. Following stops where the object is lost or leaves the picture.
    """
    h, w = ims[0].shape

    def walk(step):
        H, k, res = np.eye(3), start, {}
        while 0 <= k + step < len(ims):
            try:
                L, link = register(ims[k], ims[k + step], moved(H, box),
                                   np.eye(3), "affine", search)
            except (FloatingPointError, np.linalg.LinAlgError):
                break
            H, k = L @ H, k + step
            x0, y0, x1, y1 = moved(H, box)
            if link < min_link or x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                break
            res[k] = (H, link)
        return res
    out = {start: (np.eye(3), 1.0)}
    with ThreadPoolExecutor(2) as ex:
        for part in ex.map(walk, (-1, 1)):
            out.update(part)
    return out


def choose_reference(track, start, good=0.9):
    """The largest view that matches both of its neighbours well."""
    def link(a, b):  # links are stored on whichever frame is further out
        far = a if abs(a - start) > abs(b - start) else b
        return track[far][1] if a in track and b in track else 0.0

    def size(k): return np.sqrt(abs(np.linalg.det(track[k][0][:2, :2])))
    worst = {k: min(link(k - 1, k), link(k, k + 1)) for k in track}
    ok = [k for k in track if worst[k] >= good]
    if ok:
        return max(ok, key=size)
    return max(track, key=lambda k: (worst[k], k == start))


def local_flow(ref, other, H, box, window, limit=3.0):
    """Smooth residual displacement left over after the whole-object warp.

    Windowed Lucas-Kanade on the already aligned frame: a vehicle is not a
    plane, so its front, screen and side each drift slightly. Returns (dx, dy)
    in reference pixels with ref(x) ~= other(H(x + d(x))). Damping keeps d near
    zero wherever the window holds no edges to measure it from.
    """
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    dx, dy = np.zeros(xx.shape), np.zeros(xx.shape)
    def G(a): return ndimage.gaussian_filter(a, window, mode="nearest")
    for sig in (1.2, 0.8):
        rb, ob = (ndimage.gaussian_filter(i, sig) for i in (ref, other))
        gy, gx = (g[y0:y1, x0:x1] for g in np.gradient(rb))
        t = rb[y0:y1, x0:x1]
        a, b, c = G(gx * gx), G(gx * gy), G(gy * gy)
        damp = 0.05 * float((a + c).mean()) + 1e-9
        a, c = a + damp, c + damp
        det = a * c - b * b
        for _ in range(12):
            v = sample(ob, *apply_h(H, xx + dx, yy + dy), order=3)
            mv, mt = G(v), G(t)  # local brightness and contrast
            sv, st = (np.sqrt(np.maximum(G(q * q) - m * m, 1e-6))
                      for q, m in ((v, mv), (t, mt)))
            e = (v - mv) * np.clip(st / sv, .67, 1.5) - (t - mt)
            w = 1 / (1 + (e / 0.08) ** 2)
            p, q = G(w * gx * e), G(w * gy * e)
            dx = np.clip(dx - (c * p - b * q) / det, -limit, limit)
            dy = np.clip(dy - (a * q - b * p) / det, -limit, limit)
    return dx, dy


# -------------------------------- fusion ----------------------------------- #

def observe(im, H, box, s, psf, flow=None, sub=4):
    """Pixels of ``im`` that see the box, and the operator that predicts them.

    Each row integrates the high-res grid over one camera pixel (unit box plus
    Gaussian blur ``psf``), using sub x sub samples mapped through H^-1.
    """
    x0, y0, x1, y1 = box
    hw, hh = (x1 - x0) * s, (y1 - y0) * s
    cx, cy = apply_h(H, np.array([x0, x1, x0, x1], float),
                     np.array([y0, y0, y1, y1], float))
    ax, bx = max(0, int(cx.min()) - 1), min(im.shape[1], int(cx.max()) + 2)
    ay, by = max(0, int(cy.min()) - 1), min(im.shape[0], int(cy.max()) + 2)
    yy, xx = np.mgrid[ay:by, ax:bx].astype(float)
    grid = xx.shape
    xx, yy = xx.ravel(), yy.ravel()
    Hi = np.linalg.inv(H)
    # Quantiles of box * Gaussian, approximated by widening the box.
    half = 0.5 * np.sqrt(1 + 12 * psf ** 2)
    off = ((np.arange(sub) + .5) / sub * 2 - 1) * half
    n, rows, cols, vals = xx.size, [], [], []
    ok = np.ones(n, bool)
    for oy in off:
        for ox in off:
            u, v = apply_h(Hi, xx + ox, yy + oy)
            if flow is not None:  # small and smooth, so inverted by negation
                du, dv = (sample(f, u - x0, v - y0) for f in flow)
                u, v = u - du, v - dv
            u, v = (u - x0 + .5) * s - .5, (v - y0 + .5) * s - .5
            ok &= (u >= 0) & (v >= 0) & (u < hw - 1) & (v < hh - 1)
            iu = np.clip(np.floor(u).astype(int), 0, hw - 2)
            iv = np.clip(np.floor(v).astype(int), 0, hh - 2)
            fu, fv = u - iu, v - iv
            for dv, wv in ((0, 1 - fv), (1, fv)):
                for du, wu in ((0, 1 - fu), (1, fu)):
                    rows.append(np.arange(n))
                    cols.append((iv + dv) * hw + iu + du)
                    vals.append(wv * wu / sub ** 2)
    A = sparse.csr_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, hw * hh))
    return A[ok], im[ay:by, ax:bx].ravel()[ok], ok.reshape(grid)


def bicubic(ref, box, s):
    x0, y0, x1, y1 = box
    gy = y0 + (np.arange((y1 - y0) * s) + .5) / s - .5
    gx = x0 + (np.arange((x1 - x0) * s) + .5) / s - .5
    return ndimage.map_coordinates(ref, np.meshgrid(gy, gx, indexing="ij"),
                                   order=3, mode="nearest")


def local_mean(r, ok, sig):
    """Gaussian mean over neighbouring camera pixels, ignoring unseen ones."""
    a = np.zeros(ok.shape)
    a[ok] = r
    return (ndimage.gaussian_filter(a, sig)
            / (ndimage.gaussian_filter(ok.astype(float), sig) + 1e-9))[ok]


def fuse(ims, warps, flows, keep, ref, box, s, lam, psf, tol=0.25, rounds=4):
    """Robust regularised least squares, started from the bicubic upsample."""
    x = bicubic(ims[ref], box, s)
    shape = x.shape
    with ThreadPoolExecutor(4) as ex:
        obs = list(ex.map(lambda k: observe(
            ims[k], warps[k], box, s, psf, flows[k]), keep))
    # Match exposure to the reference using the starting estimate.
    ys = []
    for k, (A, y, _) in zip(keep, obs):
        if k != ref:
            p = A @ x.ravel()
            g = p.std() / (y.std() + 1e-9)
            y = (y - y.mean()) * g + p.mean()
        ys.append(y)
    used = np.ones(len(keep))
    for _ in range(rounds):
        ws = []
        for j, ((A, _, ok), y) in enumerate(zip(obs, ys)):
            r = y - A @ x.ravel()
            # One absolute tolerance for all frames (a poor frame must not
            # excuse itself), judged over a neighbourhood rather than a pixel.
            w = 1 / (1 + local_mean(r ** 2, ok, 1.5) / tol ** 2) ** 2
            if keep[j] == ref:
                w = np.ones_like(w)  # always anchored to the reference
            ws.append(w)
            used[j] = w.mean()
        dx, dy = np.diff(x, axis=1), np.diff(x, axis=0)
        ex_, ey_ = (1 / np.sqrt(1 + (d / 0.02) ** 2) for d in (dx, dy))

        def normal(v):
            v2 = v.reshape(shape)
            out = np.zeros(shape)
            a, b = ex_ * np.diff(v2, axis=1), ey_ * np.diff(v2, axis=0)
            out[:, 1:] += a; out[:, :-1] -= a
            out[1:] += b; out[:-1] -= b
            out = lam * out.ravel()
            for (A, _, _), w in zip(obs, ws):
                out += A.T @ (w * (A @ v))
            return out
        rhs = sum(A.T @ (w * y) for (A, _, _), y, w in zip(obs, ys, ws))
        x = cg(LinearOperator((x.size, x.size), normal, dtype=float), rhs,
               x0=x.ravel(), rtol=1e-4, maxiter=80)[0].reshape(shape)
    return np.clip(x, 0, 1), used


# --------------------------------- driver ----------------------------------- #

def psnr(a, b):
    return -10 * np.log10(np.mean((a - b) ** 2) + 1e-12)


def halve(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))


def reconstruct(ims, ref, box, s, args, tag, psf, patch=None):
    """Fuse ``box``, or only ``patch`` with ``box`` supplying its first guess."""
    # Patches share the whole-object registration, so do it once.
    if tag not in args.cache:
        args.cache[tag] = register_all(ims, ref, box, args.model, args.search,
                                       args.span)
    regs = list(args.cache[tag])
    print(f"[{tag}] {args.model} registration against frame {ref}:")
    def use(k, c): return abs(k - ref) <= args.span and c >= args.min_ncc
    for k, reg in enumerate(regs):
        if reg is None:
            continue
        H, c = reg
        px, py = apply_h(H, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        mag = np.sqrt(abs(np.linalg.det(H[:2, :2])))
        print(f"  frame {k}: centre=({px:.2f},{py:.2f}) size x{mag:.3f} "
              f"ncc={c:.4f}{'' if use(k, c) else '  not fused'}")
    warps = [r and r[0] for r in regs]
    window = args.window
    if patch is not None:
        box, window = patch, 0  # too small to support a local flow estimate
        for k in range(len(ims)):
            if k != ref and regs[k] and use(k, regs[k][1]):
                warps[k], c = register(ims[ref], ims[k], box, warps[k],
                                       args.patch_model, 0)
                regs[k] = (warps[k], c)
                print(f"  patch, frame {k}: ncc={c:.4f}"
                      f"{'' if use(k, c) else '  not fused'}")
    keep = [k for k, r in enumerate(regs) if r and use(k, r[1])]
    flows = [None] * len(ims)
    if window > 0:
        for k in keep:
            if k != ref:
                flows[k] = local_flow(ims[ref], ims[k], warps[k], box, window)
    fused, used = fuse(ims, warps, flows, keep, ref, box, s, args.lam, psf, args.tol)
    print("  mean pixel weight: " +
          ", ".join(f"{k}:{u:.2f}" for k, u in zip(keep, used)))
    single, _ = fuse(ims, warps, flows, [ref], ref, box, s, args.lam, psf)
    return np.clip(bicubic(ims[ref], box, s), 0, 1), single, fused


def sheet(panels, path, height=560):
    tiles = []
    for title, a in panels:
        im = Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))
        im = im.convert("RGB").resize(
            (round(im.width * height / im.height), height), Image.NEAREST)
        t = Image.new("RGB", (im.width, height + 22))
        t.paste(im, (0, 22))
        ImageDraw.Draw(t).text((6, 5), title, fill="white")
        tiles.append(t)
    out = Image.new("RGB", (sum(t.width + 4 for t in tiles), height + 22))
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.width + 4
    out.save(path)


def run(ims, paths, ref, args, patch, out):
    region = patch or args.box
    if args.validate:
        def half(b): return b and tuple(v // 2 for v in b)
        hb = half(region)
        bic, single, fused = reconstruct([halve(i) for i in ims], ref,
                                         half(args.box), 2, args,
                                         "validate, half-size input", 0.0,
                                         half(patch))
        truth = ims[ref][hb[1] * 2:hb[3] * 2, hb[0] * 2:hb[2] * 2]
        m = 8  # ignore the rim, which other frames only partly cover
        print("  PSNR against the real reference frame:")
        res = []
        for name, a in (("bicubic", bic), ("single-frame solve", single),
                        ("multi-frame fusion", fused)):
            v = psnr(a[m:-m, m:-m], truth[m:-m, m:-m])
            res.append((f"{name} {v:.2f} dB", a))
            print(f"    {name:20s} {v:6.2f} dB")
        sheet(res + [("real frame", truth)], os.path.join(out, "validate.png"))
        return
    bic, single, fused = reconstruct(ims, ref, args.box, args.scale, args,
                                     "native", args.psf, patch)
    rgb = np.asarray(Image.open(paths[ref]).convert("RGB")).astype(float) / 255
    col = np.stack([bicubic(rgb[..., c], region, args.scale)
                    for c in range(3)], -1)
    def tint(luma): return np.clip(col + (luma - bic)[..., None], 0, 1)
    sheet([("bicubic", tint(bic)), ("single-frame solve", tint(single)),
           ("multi-frame fusion", tint(fused))],
          os.path.join(out, "comparison.png"))
    Image.fromarray((tint(fused) * 255 + .5).astype(np.uint8)).save(
        os.path.join(out, "fused.png"))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames")
    ap.add_argument("--ref", type=int, default=None,
                    help="0-based reference frame (default: chosen for you)")
    ap.add_argument("--box", type=int, nargs=4,
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="object box, in pixels of --box-frame")
    ap.add_argument("--pick", action="store_true",
                    help="mark the object, and any details, in a window")
    ap.add_argument("--box-frame", type=int, default=None,
                    help="frame the marks are made on (default: --ref, else 0); "
                         "with --pick, the frame shown first (default: middle)")
    ap.add_argument("--patch", type=int, nargs=4, action="append", default=[],
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="fuse only this flat part of the object (repeatable)")
    ap.add_argument("--patch-model", choices=MODELS, default="translation",
                    help="how a patch may move relative to the whole object")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--model", choices=MODELS, default="affine")
    ap.add_argument("--search", type=int, default=40,
                    help="largest unpredicted shift between frames, in pixels")
    ap.add_argument("--span", type=int, default=8,
                    help="fuse frames at most this far from the reference")
    ap.add_argument("--min-ncc", type=float, default=0.8,
                    help="drop frames that correlate worse than this")
    ap.add_argument("--lam", type=float, default=None,
                    help="smoothness weight (default 2.0; 0.1 with --validate)")
    ap.add_argument("--psf", type=float, default=0.3,
                    help="lens/codec blur beyond the pixel box (sigma, pixels)")
    ap.add_argument("--window", type=float, default=8.0,
                    help="local alignment window (sigma, pixels); 0 disables it")
    ap.add_argument("--tol", type=float, default=None,
                    help="disagreement at which a frame's pixels lose weight "
                         "(default 0.25; 0.06 with --validate)")
    ap.add_argument("--validate", action="store_true",
                    help="halve the frames, rebuild at 2x, score against reality")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "output", "object"))
    args = ap.parse_args()
    # Halving averages away much of the codec noise, so it needs less smoothing.
    if args.lam is None:
        args.lam = 0.1 if args.validate else 2.0
    if args.tol is None:
        args.tol = 0.06 if args.validate else 0.25

    paths = sorted(p for e in EXTS for p in glob.glob(os.path.join(args.frames, e)))
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 frames in {args.frames}")
    for name in ("ref", "box_frame"):
        v = getattr(args, name)
        if v is not None:
            if not -len(paths) <= v < len(paths):
                raise SystemExit(f"--{name.replace('_', '-')} {v} out of range "
                                 f"for {len(paths)} frames")
            setattr(args, name, v % len(paths))
    if args.pick == bool(args.box):
        raise SystemExit("give either --pick or --box")
    start = args.box_frame if args.box_frame is not None else args.ref
    if args.pick:
        from pick import pick
        marked = pick(paths, len(paths) // 2 if start is None else start)
        if marked is None:
            raise SystemExit("cancelled")
        start, args.box, args.patch = marked
    start = start or 0
    with ThreadPoolExecutor(4) as ex:
        ims = list(ex.map(lambda p: np.asarray(
            Image.open(p).convert("L")).astype(float) / 255, paths))
    if len({i.shape for i in ims}) > 1:
        raise SystemExit("frames differ in size")
    h, w = ims[0].shape
    x0, y0, x1, y1 = args.box
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise SystemExit(f"--box must lie inside the {w}x{h} frame")
    for a, b, c, d in args.patch:
        if not (x0 <= a and a + 20 <= c <= x1 and y0 <= b and b + 20 <= d <= y1):
            raise SystemExit("--patch must lie inside --box, at least 20 px a side")
    marks = [args.box] + args.patch
    if args.ref is None or args.ref != start:
        track = follow(ims, start, args.box, args.search)
        ref = choose_reference(track, start) if args.ref is None else args.ref
        if ref not in track:
            raise SystemExit(f"lost the object between frame {start} and --ref "
                             f"{ref}; followed it through frames "
                             f"{min(track)}-{max(track)}")
        print(f"followed the object from frame {start} through frames "
              f"{min(track)}-{max(track)}")
        H = track[ref][0]
        args.box = moved(H, args.box)
        X0, Y0, X1, Y1 = args.box
        args.patch = [(max(a, X0), max(b, Y0), min(c, X1), min(d, Y1))
                      for a, b, c, d in (moved(H, p) for p in args.patch)]
        for a, b, c, d in args.patch:
            if min(c - a, d - b) < 20:
                raise SystemExit(f"a patch is under 20 px in frame {ref}; mark "
                                 "it larger or choose a closer --ref")
    else:
        ref = args.ref
    args.cache = {}
    def show(b): return " ".join(str(v) for v in b)
    print("to repeat: fuse_object.py " + shlex.quote(args.frames)
          + f" --box-frame {start} --ref {ref} --box {show(marks[0])}"
          + "".join(f" --patch {show(m)}" for m in marks[1:]))
    print(f"{len(ims)} frames {w}x{h}; reference = frame {ref} "
          f"({os.path.basename(paths[ref])})")

    for i, patch in enumerate(args.patch or [None]):
        out = args.out if patch is None else os.path.join(args.out, f"patch{i}")
        os.makedirs(out, exist_ok=True)
        run(ims, paths, ref, args, patch, out)
        print(f"wrote results to {out}/")


if __name__ == "__main__":
    main()
