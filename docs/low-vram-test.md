# MAGI-2 on a small card: test script

`vmcompressor/models/magi2_backend.py` answers two questions with the stock [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) backend:

1. Does MAGI-2 run on an 8 GB card with 32 GB of RAM, and how long does a video take?
2. Are some experts used so little that a smaller model could work without them?

Both answers are yes: see [the results](results.md) and [how we got there](../blog/pruning-magi2.md). This test is the first step we took. For your own cut, use [the tool](../vmcompressor/README.md).

Run the commands from the folder of this repo.

## Setup

About 130 GB on an NVMe SSD, `ffmpeg`, and a Python with CUDA PyTorch and Triton. A hard disk is too slow.

```bash
git clone https://github.com/alisson-anjos/MAGI-2-ComfyUI
pip install -r MAGI-2-ComfyUI/requirements.txt triton
python -m vmcompressor.models.magi2_backend check --nodes-dir MAGI-2-ComfyUI --models-dir /path/to/models
```

`check` prints the download commands for whatever is missing.

## Run

```bash
# 4 videos with 6 steps, and the first one again with 8 steps. Writes report.md after every video.
python -m vmcompressor.models.magi2_backend run --nodes-dir MAGI-2-ComfyUI --models-dir /path/to/models --card-gb 8 --out-dir out_8gb

# The last video again, without the 25% least used experts, next to the original.
python -m vmcompressor.models.magi2_backend prune --nodes-dir MAGI-2-ComfyUI --models-dir /path/to/models --card-gb 8 --out-dir out_8gb --drop 0.25
```

Start with one short video: `run --prompts portrait --steps 6 --seconds 2 --out-dir out_try`.

## How to read the results

- `--card-gb 8` limits the memory of a larger card. **Times are those of the real card**, so an actual 8 GB card can be slower.
- It leaves 0.6 GB for the driver and the desktop. Windows and a browser can take more.
- `prune` hides experts from the router to show the **quality** of a smaller model. It is not faster: everything is still read from the SSD.
- Experts are ranked by router weight, separately for video, audio and text. The size of each expert's output is not measured, so this is a first estimate and not full [REAP](https://arxiv.org/abs/2510.13999).
- Four prompts are enough to see whether pruning is worth a closer look, not enough to choose the experts for a release.
