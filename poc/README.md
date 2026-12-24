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
prints a verdict (SR viable / denoise-only / scene-change). `fuse_real.py` runs
the same registration + fusion on real frames and writes a side-by-side for
eyeballing; both are grayscale.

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