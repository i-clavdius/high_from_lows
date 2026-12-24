# PoC: multi-frame super-resolution

Self-contained demonstration that low-resolution frames sampled at different
sub-pixel offsets can be fused back into a single higher-resolution still.
See `../docs/research/high_from_lows.md` for the full research note.

Set up the Python environment first: see [Setup](../README.md#setup).

## Run

```bash
poc/run.sh                      # defaults: 4x upscale, 25 frames
poc/run.sh --scale 4 --grid 5 --noise 0.01 --step 0.02 --iters 300
poc/run.sh --help               # all options
```

Outputs land in `poc/output/` (`comparison.png`, plus `.npy` arrays).

## Working with real sequences

```bash
# Triage a dumped sequence first: is there sub-pixel motion to exploit?
./.venv/bin/python poc/analyze_sequence.py <frames_dir> [--ref N]

# Visual-only fusion (no ground truth): writes comparison_real.png + fused_real.png
./.venv/bin/python poc/fuse_real.py <frames_dir> [--scale 4] [--low-size 320] [--ref N]
```

`--ref N` picks the basis frame (0-based index into the sorted directory,
negatives allowed) that registration and the enhancement are measured against;
it defaults to the first frame.

`analyze_sequence.py` reports inter-frame global shift and changed-fraction and
prints a verdict (SR viable / object-motion / scene-change / static).
`fuse_real.py` runs the same registration + fusion on real frames and writes a
side-by-side for eyeballing; both are grayscale.

## Fusing one moving object onto a reference frame

`fuse_object.py` registers the object's own pixels between frames (gradient-
weighted affine alignment), then solves for the high-res object that best
explains all of them, at native resolution. `--patch` (repeatable, inside
`--box`) fuses a small flat part on its own: it inherits the object's scale and
corrects only its own shift. Without it, a small local correction is applied.

The easiest way in is to mark the object in a window:

```bash
./.venv/bin/python poc/fuse_object.py tmp/car_frames2 --pick
```

Step to a clear frame with the arrow keys, drag a rectangle around one roughly
flat side of the object, optionally drag details inside it, and press Enter. The
object is followed through the clip, and the reference is the largest view that
still matches both neighbouring frames well (`--ref N` overrides it). The run
prints an equivalent command, so it can be repeated without the window. Press
`u` to undo, scroll to zoom, Esc to cancel.

The same thing with pixel coordinates (`--box-frame` says which frame they were
measured on; it defaults to `--ref`):

```bash
# number plate and grille of the approaching car
./.venv/bin/python poc/fuse_object.py tmp/car_frames2 --ref 7 \
    --box 1500 780 1636 862 --patch 1546 822 1612 856 --patch 1530 796 1628 842
# number plate of the van
./.venv/bin/python poc/fuse_object.py tmp/car_frames --ref 3 \
    --box 1480 770 1606 880 --patch 1514 834 1586 868
```

### Measured at native resolution

The approaching car allows a real test: fuse the distant car, then score it
against a later close-up (frame 18) that the fusion never sees; frames after 15
are excluded. PSNR after matching brightness and contrast:

| Part, reference | Bicubic | Best single later frame | Earlier frames only | All frames |
|-----------------|---------|-------------------------|---------------------|------------|
| plate, 5 (tuned)  | 18.02 | 19.19 | 18.49 | **19.88** |
| plate, 7          | 18.19 | 19.84 | 18.74 | **20.70** |
| plate, 9 (tuned)  | 18.99 | 19.70 | 19.36 | **20.65** |
| plate, 11         | 19.47 | 20.11 | 20.17 | **20.95** |
| grille, 5         | 17.91 | 18.61 | 17.70 | **18.98** |
| grille, 7         | 17.87 | 19.17 | 18.01 | **19.64** |
| grille, 9         | 18.52 | 19.20 | 18.39 | **19.89** |
| grille, 11        | 19.18 | 19.08 | 18.99 | **19.96** |

- Much of the gain comes from frames where the object is larger. Fusion still
  beats the best of those on its own by 0.4-0.9 dB.
- What unlocked it was stronger smoothing (`--lam 2`), a looser rejection
  tolerance (`--tol 0.25`) and more frames (`--span 8`). The earlier settings
  reproduced each frame's codec artefacts and discarded most neighbour pixels.
- The looser tolerance gives less protection when something passes in front of
  the object; lower `--tol` in that case.

`--validate` halves every frame, rebuilds at 2x and scores against the real
reference. Halving averages away codec noise, so it uses lighter settings and
does **not** predict which settings work best at native resolution.

## Tracking a moving object

A static camera with one moving object has no global sub-pixel diversity — but
re-centring the crop on the object each frame manufactures it: the object holds
still and the background shifts, which is the scene motion SR needs.

```bash
# Track a blob per frame (temporal-median background model + largest-component
# centroid), then triage the tracked crops like any other sequence
./.venv/bin/python poc/recentre.py <frames_dir> [--crop 320] [--thresh 0.05] [--out DIR]
./.venv/bin/python poc/analyze_sequence.py <out_dir>
```

`demo_tracking.py` synthesises the comparison: `demo_fixed/` (static camera,
moving object — cannot resolve), `demo_tracked/` (re-centred on the object),
and `demo_camera/` (the scene itself shifted — the clean viable case). Note the
tracked crops do *not* flip the verdict: re-centred on a high-contrast object
it dominates the phase correlation and the background shift measures ~0.
Tracking itself is a heuristic — on sparse footage with fast motion the blob
can jump between frames, so it works best on denser video with smaller
inter-frame motion.

## What it does

1. synthesises a high-res scene with fine detail (line-pair target, checkerboard,
   shapes, text);
2. renders low-res frames at known sub-pixel offsets (shift -> box-average -> noise);
3. re-estimates the offsets with upsampled phase correlation;
4. reconstructs via iterative back-projection (POCS-style regularised LS);
5. compares against single-frame and frame-average upsample (PSNR) and writes a
   comparison figure.

## Notes

- The "known offsets" fusion is the clean algorithm demonstration; the
  "registered offsets" fusion measures the real-world registration bottleneck.
- This is a teaching PoC on synthetic data, not a production tool.