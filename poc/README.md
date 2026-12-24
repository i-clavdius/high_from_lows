# PoC: multi-frame super-resolution

Self-contained demonstration that low-resolution frames sampled at different
sub-pixel offsets can be fused back into a single higher-resolution still.
See `../docs/research/high_from_lows.md` for the full research note.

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
weighted affine alignment plus a small local correction), rejects pixels that
disagree, and fuses the rest onto the reference at native resolution.

```bash
./.venv/bin/python poc/fuse_object.py <frames_dir> --ref 3 --box X0 Y0 X1 Y1
./.venv/bin/python poc/fuse_object.py <frames_dir> --ref 3 --box X0 Y0 X1 Y1 --validate
```

`--validate` halves every frame, rebuilds at 2x and scores against the real
reference. On the 7-frame dashcam set (`--box 1436 740 1606 884`) fusion scores
25.99 dB against 25.75 for bicubic. Settings were tuned on that case; on
references 2 and 4 the van came out 0.2-0.3 dB *below* bicubic, while a static
barrier gained 0.3-0.6 dB. Only adjacent frames helped (`--span 1`).

On a second clip of 14 consecutive frames, with the same settings, fusion beat
bicubic for both boxes (whole car, front) at all five references tested (3, 5,
7, 9, 11): mean +0.8 dB for the car and +1.3 dB for the front at `--span 2`.
Gains usually fade beyond span 2. The same motion applied to clean simulated
frames gained 5-6 dB at span 2, so the rest is lost to real-footage effects
(compression, in-camera processing, changing viewpoint and reflections). At
native resolution the visible change is mostly noise removal, not new detail.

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