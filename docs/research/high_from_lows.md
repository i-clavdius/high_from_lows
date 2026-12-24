# High-resolution stills from multiple low-resolution frames

Research note for the `high_from_lows` project: can we combine a series of
low-resolution frames (e.g. CCTV) that overlap a progressively changing scene
into a single higher-resolution still?

## TL;DR

Yes — this is a solved problem, and it has a name: **super-resolution**,
specifically the **multi-frame** (multi-image) variant. The mechanism you
described — inter-frame variation encoding the sub-pixel detail that a single
frame averages away — is the classic case. Whether it actually buys you
resolution for a given clip depends entirely on one thing: **whether the frames
sample the scene at genuinely different sub-pixel positions.** If they do, the
detail is recoverable in principle. If the camera and scene are both perfectly
static, averaging frames reduces noise but adds *zero* resolution.

## The core constraint

A low-resolution pixel is an integral (an average) over the region of the true
scene it covers. One frame therefore throws away the high-frequency structure
inside each of its pixels. Multiple frames only recover that structure if their
sampling grids sit at **different sub-pixel offsets** relative to the scene —
each frame then measures a different weighted average of the same underlying
high-resolution pixels, and enough of those measurements can be inverted.

This requires sub-pixel *relative* motion between frames and scene:

- camera vibration / jitter / rolling-shutter wobble,
- a slowly drifting or panning viewpoint,
- scene (object) motion at sub-pixel granularity.

If the camera is rock-steady and the scene is static, every frame integrates the
*same* region identically: averaging N frames improves SNR by roughly √N but
cannot invent resolution. For a fixed CCTV camera the practical question is
always "is there any sub-pixel motion to exploit?" — often there is
(mechanical vibration, codec wobble, moving subjects), which is what makes the
problem tractable.

A second subtlety: if the scene *content* changes over time, you are not
reconstructing one fixed high-resolution target. You would typically
reconstruct a **particular moment** (using neighbouring frames for alignment and
denoising) — that is video super-resolution — rather than merging all frames
into one still.

## Two regimes — and they are not the same thing

It is important to separate two things that both get called "super-resolution":

1. **Reconstruction (true multi-frame super-resolution).** Invert the imaging
   model to recover detail that is genuinely present in the data but aliased or
   averaged away. This is the hard, specialised case and the one this project is
   about. It needs careful sub-pixel **registration** (alignment) — that is the
   hard part in practice.
2. **Enhancement / hallucination (single-frame super-resolution).** Upscale one
   frame and let a neural network *plausibly invent* detail. This is far easier
   and is what most consumer "upscaler" tools do, but the added detail is
   generated, not measured — it may look convincing and still be wrong (a real
   risk for forensic or evidentiary CCTV work).

A pragmatic pipeline for "make this CCTV frame sharper" is often: denoise /
average aligned frames to improve SNR, then run a single-frame enhancer. That
is *not* reconstruction, and the output should be treated accordingly.

## Tooling

### True multi-frame fusion (reconstruction)

- **[BasicSR](https://github.com/XPixelGroup/BasicSR)** — PyTorch toolbox
  (Apache-2.0) for image/video restoration. Includes multi-frame methods
  **EDVR**, **BasicVSR**, **IconVSR**, plus DUF and TOF, which align and fuse
  information across frames. Research-grade; heavier setup.
- **RealBasicVSR / BasicVSR++** — related projects aimed at *real-world*
  footage (compression artefacts, noise), a better fit for CCTV than models
  trained on clean data.
- **MMagic / MMEditing** (OpenMMLab) — additional video super-resolution
  models, similar setup.
- **Classical route:** Irani & Peleg's *super-resolution from image sequences*
  (early 1990s) — estimate sub-pixel translations between frames (e.g. phase
  correlation), then solve a regularised least-squares / POCS problem to
  reconstruct the high-resolution image. No deep learning; there are research
  and MATLAB implementations. This is the direct ancestor of the approach
  prototyped in this repo.

### Practical single-frame enhancement (easier, but it is enhancement)

- **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** — Python CLI or
  portable NCNN binaries (no PyTorch needed). Upscales a single frame (×4 by
  default). Makes a frame *look* sharper but hallucinates detail rather than
  recovering measured sub-pixel information.
- **OpenCV** `cv2.dnn_superres` — single-frame super-resolution (EDSR, FSRCNN,
  LapSRN, ESPCN models). Also useful for the registration / optical-flow steps
  if you build a custom multi-frame pipeline.
- **ffmpeg** `superres` filter and similar are *not* true multi-frame
  reconstruction; they are single-frame temporal/spatial filters.

## Decision guide

| Goal | Path |
|------|------|
| Recover measured detail (reconstruction) | Multi-frame SR: BasicSR / MMagic (EDVR, BasicVSR), or classical Irani–Peleg. Alignment is the hard part. |
| Just want a sharper still, detail may be invented | Single-frame enhancer (Real-ESRGAN) on a denoised frame. |
| Fixed camera, static scene, no sub-pixel motion | No resolution gain is possible — only noise averaging. |

## Proof of concept

`poc/superres_poc.py` is a self-contained demonstration of the reconstruction
regime on synthetic data (ground truth is known, so PSNR is meaningful). It:

1. synthesises a high-resolution scene containing fine detail,
2. renders low-resolution frames at known sub-pixel offsets,
3. re-estimates those offsets from the frames alone (phase correlation),
4. reconstructs a high-resolution still by iterative back-projection,
5. compares against naive baselines and writes `poc/output/comparison.png`.

Run with `poc/run.sh` (or `./.venv/bin/python poc/superres_poc.py --help`).

### Results (4x upscale, 25 frames, light noise)

| method                              | PSNR    |
|-------------------------------------|---------|
| single-frame bicubic upsample       | 21.0 dB |
| frame-average upsample              | 18.7 dB |
| multi-frame fusion, known offsets   | **25.4 dB** |
| multi-frame fusion, registered offs | 18.7 dB |

Two findings worth keeping:

- **Fusion recovers resolution.** With correct offsets, fusion beats the
  single-frame baseline by ~4.4 dB (averaged: ~6.7 dB) — the sub-pixel diversity is
  genuinely doing work, not just denoising.
- **Registration is the bottleneck.** Re-estimating offsets lands within ~0.17 px,
  which sounds small but is enough to degrade the reconstruction. This mirrors
  the real-world difficulty: the result is only as good as the alignment, and
  because "shift-then-average != average-then-shift", phase correlation on
  downsampled frames carries a systematic error.

### Reality check on real CCTV frames

The three `tmp/` frames (1920x1080, 1 s apart, motion-detection triggered) were
measured, not assumed: mean |diff| ~0.01, ~2-3% of pixels changed, and phase
correlation puts the global shift at (0,0) with strength 0.9. That is a
locked-off camera with a static background — the *opposite* of "too dissimilar".
With no sub-pixel global motion there is nothing to reconstruct beyond
denoising, exactly the static-camera constraint above.

### Dumping a real sequence with ffmpeg

```bash
# all frames, lossless PNG
ffmpeg -i input.mp4 -fps_mode passthrough frames/f_%05d.png
# one frame per second
ffmpeg -i input.mp4 -vf fps=1 frames/f_%05d.png
# every 10th frame
ffmpeg -i input.mp4 -vf "select='not(mod(n\,10))'" -fps_mode passthrough frames/f_%05d.png
# quarter-scale low-res set (even dims)
ffmpeg -i input.mp4 -vf "scale=trunc(iw/4/2)*2:trunc(ih/4/2)*2" -fps_mode passthrough frames/f_%05d.png
```

Before fusing a dumped sequence, check registration (inter-frame shift): if it
is ~0 against a static background, super-resolution will not help. Two helpers
in `poc/` automate this: `analyze_sequence.py` triages a frames directory
(shift + changed-fraction + verdict) and `fuse_real.py` runs visual-only fusion
on real frames (no ground truth), writing a side-by-side for eyeballing.

## References

- BasicSR — https://github.com/XPixelGroup/BasicSR
- Real-ESRGAN — https://github.com/xinntao/Real-ESRGAN
- M. Irani and S. Peleg, "Improving resolution by image registration,"
  *CVGIP: Graphical Models and Image Processing*, 1991. (Classic
  super-resolution from shifted image sequences.)
- S. C. Park, M. K. Park, M.-G. Kang, "Super-resolution image reconstruction: a
  technical overview," *IEEE Signal Processing Magazine*, 2003. (Survey.)