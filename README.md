# High from Lows

## Purposed

Explore options to generate high quality stills from multiple low resolution video frames or overlapping stills.

## Setup

Needs Python 3.9 or newer. From the repository root:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

The commands in this repository call `./.venv/bin/python` directly, so the
environment doesn't need activating. To check it works:

```bash
./.venv/bin/python poc/fuse_object.py --help
```

`ffmpeg` is only needed to extract frames from a video; see the
[research note](docs/research/high_from_lows.md#dumping-a-real-sequence-with-ffmpeg)
for the commands.

## Where to look

- [poc/README.md](poc/README.md): how to run the tools, and measured results
- [docs/research/high_from_lows.md](docs/research/high_from_lows.md): background
  and research
