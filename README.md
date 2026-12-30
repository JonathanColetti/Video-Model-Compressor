# Video Model Compressor

[![964 GB to 88 GB, 91% smaller: a neon street in the rain](assets/neon_street.webp)](assets/neon_street.mp4)

**Left:** MAGI-2 from a paid API (WaveSpeed), 1080p made smaller here. We do not know which weights it runs. **Right:** our 88 GB version on an RTX 3070 with 8 GB, 640×352, 6 steps. Same prompt, first result each. Most of the 91% comes from Alissonerdx's 113 GB compressed version, and removing 25% of the experts does the rest. [Play the video](assets/neon_street.mp4)

Make big video models small enough for normal graphics cards, and see **what breaks** before you do.

It finds the experts that a mixture-of-experts video model hardly uses, removes them, and shows which kinds of video suffer.

## First result: MAGI-2, 91% smaller, on an 8 GB card

964 GB → 88 GB, against Sand.ai's original.

| RTX 3070, 8 GB, 5 seconds of video, 6 steps | Before (113 GB) | Smaller model | Change |
| --- | ---: | ---: | ---: |
| Model size | 113.1 GB | 87.6 GB | **−23%** |
| Read from the SSD | 633 GB | 482 GB | **−24%** |
| Time, 640×352 (two runs each) | 336 s | 290 s | **−14%** |
| Time, 896×512 (one run each) | 627 s | 600 s | **−4%** |
| Peak card memory, 640×352 | 6.8 GB | 7.2 GB | +7% |

[![A fisherman, three ways](assets/fisherman.webp)](assets/fisherman.mp4)

**Left:** MAGI-2 from a paid API (WaveSpeed), 1080p at 25 frames per second, made smaller here. **Middle:** the 113 GB version. **Right:** the 88 GB version. Middle and right: RTX 3070 with 8 GB, same seed, 896×512, 6 steps. Same prompt for all three. [Play the video](assets/fisherman.mp4)

The API makes other scenes from the same prompt, and we do not know which weights it runs. So it shows what the official service looks like, and it does not measure what we lost. We have not run the 964 GB original ourselves.

**These two prompts were also among the 13 that picked which experts to keep**, so they show the smaller model at its best.

### 24 prompts it had never seen

Drawn at random from [VBench](https://github.com/Vchitect/VBench). 32 other prompts picked the experts. This is every result, one try each. In each pair, the left has all experts and the right has 25% switched off.

[![All 24 tests](assets/vbench_all_24.jpg)](assets/vbench_all_24.mp4)

[Play all 24](assets/vbench_all_24.mp4)

By eye, from five frames of each video, 23 of 24 hold up. Details often change, and that is normal. The clear loss is a meeting where the charts on the screen became a burst of colour:

![Left: charts on the screen. Right: a burst of colour.](assets/vbench_worst.jpg)

**This test used a newer choice of experts than the 88 GB file here.** The two remove 76% of the same experts. On these 24 prompts the newer one loses less router weight (7.8% against 8.8% on average). It is not an official VBench score, and nobody has checked the sound.

**Experimental.** How much quality it costs is still being measured. Videos and the model page: [Hugging Face](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo).

MAGI-2 is by [Sand.ai](https://huggingface.co/sand-ai/MAGI-2). The 113 GB version, the turbo LoRA and the ComfyUI nodes are by [Alissonerdx](https://github.com/alisson-anjos/MAGI-2-ComfyUI): most of the 91% is that compression. Removing 25% of the experts is our part.

## Run it in ComfyUI

In your `ComfyUI/custom_nodes` folder:

```bash
git clone https://github.com/JonathanColetti/Video-Model-Compressor
python Video-Model-Compressor/setup_magi2_lite.py
```

On Windows you can double-click `setup_magi2_lite.bat` instead of the second line.

Then restart ComfyUI, open `Workflow > Browse Templates > Video-Model-Compressor > magi2_lite25_t2v_8step` and press **Run**.

You need an NVIDIA card with 8 GB, 32 GB of RAM and 115 GB free on a fast SSD. The script downloads about 135 GB once, and asks first. If it stops, run it again: it goes on where it was.

| If | Then |
| --- | --- |
| ComfyUI is not found | Add `--comfy /path/to/ComfyUI` |
| The disk is too small | Add `--models /path/on/another/disk` |
| Nodes are red | Restart ComfyUI. Still red: run the command again and read its last lines |

## Compress a model yourself

```bash
pip install -e ".[search]"
```

```python
from vmcompressor import Project

project = Project.create("work", model="magi2", nodes_dir="MAGI-2-ComfyUI", models_dir="models")
project.record()                      # make 56 videos, record which experts they use
project.cut("lite25", drop=0.25)      # choose the least used quarter
print(project.map("lite25"))          # what is at risk, for each type of video
project.preview("lite25")             # the test videos without those experts
project.export("lite25", "models/diffusion_models/lite25")   # write the smaller model
```

Every step is also a command: `vmcompressor record`, `cut`, `map`, `preview`, `score`, `search`, `export`. No graphics card? Try `--model toy`.

[Full guide: your own prompts, benchmarks, automatic search, adding a model](vmcompressor/README.md) · [How we did it, and what went wrong](blog/pruning-magi2.md)

## Works with

| Model | Status |
| --- | --- |
| MAGI-2 (QTIP versions) | works |
| Other mixture-of-experts video models | one plug-in class each, see the guide |

## Limits

- It does not make a 4 GB card work. Card memory stays about the same.
- Glass buildings with many small windows can turn into tiles or coloured shapes. The full 113 GB version has a milder form of this.
- The sound has not been checked.

## Licence

The MAGI-2 files and everything made from them follow the [MAGI Model Community License](LICENSE): non-commercial use only without permission from Sand.ai. The smaller model is a modification based on the MAGI model: 25% of the experts are removed, the other weights are unchanged. It is unofficial, not made or approved by Sand.ai. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
