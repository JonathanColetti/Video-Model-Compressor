# Video Model Compressor

**Make huge video models small enough for a normal graphics card, and choose what they stay good at.**

You pick prompts like the videos you want to make. The tool finds the parts of the model, called experts, that those prompts need most, keeps them, and removes the ones that do the least.

[![A dog drinks from a stream: MAGI-2 by Sand.ai on WaveSpeed on the left, our 87 GB on the right](assets/magi_dog_stream.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/magi_dog_stream.mp4)

*Left: [MAGI-2 by Sand.ai on WaveSpeed](https://wavespeed.ai/models/sand-ai/magi-2/image-to-video), a paid service, at 1080p. Right: our 87 GB version, at 640×352. The original model is 964 GB, and ours runs on an 8 GB card.*

| Ready to use | Size | Makes | You need | |
| --- | --- | --- | --- | --- |
| **MAGI-2** | 964 GB → **87 GB** | video with sound | 8 GB card, 32 GB RAM, 115 GB on an SSD | [Run it](#run-magi-2) · [Demos](#magi-2-demos) |
| **LingBot-Video** | 60 GB → **8 GB** | video without sound | 8 GB card, 32 GB RAM, 18 GB of disk | [Run it](#run-lingbot-video) · [Demos](#lingbot-video-demos) |

**[Try MAGI-2 in your browser](https://huggingface.co/spaces/JonathanColetti/MAGI-2-8GB)** (free Hugging Face login) · [Compress a model yourself](#compress-a-model-yourself)

## Run it in ComfyUI

You need [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and an NVIDIA card. Open a terminal in your `ComfyUI/custom_nodes` folder and get this repo:

```bash
git clone --depth 1 https://github.com/JonathanColetti/Video-Model-Compressor
```

### Run MAGI-2

1. Download the model (109 GB) and the nodes:
   ```bash
   python Video-Model-Compressor/setup_magi2_lite.py
   ```
2. Restart ComfyUI.
3. Open `Workflow > Browse Templates > Video-Model-Compressor > magi2_lite25_t2v_8step`.
4. Write your prompt, with the sounds you want to hear, and press **Run**.

A 5 second video at 640×352 takes about 5 to 9 minutes. For non-commercial use only.

### Run LingBot-Video

1. Download the model (8 GB) and its text encoder and decoder (10 GB):
   ```bash
   python Video-Model-Compressor/setup_lingbot.py
   ```
2. Restart ComfyUI.
3. Open `Workflow > Browse Templates > Video-Model-Compressor > lingbot_small_t2v`.
4. Write one sentence and press **Run**. The node turns it into the long description that the model needs.

A 5 second video at 832×480 takes about 8 minutes on an RTX 5060 Ti. Commercial use is allowed. [Smaller cards and known mistakes](docs/lingbot.md)

<details>
<summary><b>Something does not work, or you are updating</b></summary>

| If | Then |
| --- | --- |
| ComfyUI is not found | Add `--comfy /path/to/ComfyUI` |
| The disk is too small for MAGI-2 | Add `--models /path/on/another/disk` |
| The download stopped | Run the command again. It goes on where it was |
| Nodes are red | Restart ComfyUI. Still red: run the command again and read its last lines |
| You are on Windows | For MAGI-2 you can double-click `setup_magi2_lite.bat`. We have only tested Linux, so please [tell us](https://github.com/JonathanColetti/Video-Model-Compressor/issues) what goes wrong |
| You installed MAGI-2 before 31 December 2026 | Run `git pull` in the `Video-Model-Compressor` folder, then the command again. You get better speech, and the 87 GB download starts again |
| You made the small MAGI-2 from your own 113 GB copy | Delete `models/diffusion_models/magi2_lite25` before you update |

</details>

## Is it still good?

**On most measures, removing 25% of MAGI-2's experts changes the score by less than 1 point.** Two drop more: fewer videos really move (-4.2), and speech has more mistakes (-2.5). We made the same videos before and after our cut and scored them with [VBench](https://github.com/Vchitect/VBench), a standard test for video models:

| Higher is better | Tested on | QTIP only, 113 GB | **QTIP + our cut, 87 GB** | Change, in points |
| --- | ---: | ---: | ---: | ---: |
| Picture quality | 84 videos | 65.1% | **64.9%** | -0.2 |
| Looks good | 84 videos | 64.1% | **64.4%** | +0.3 |
| Subject stays the same | 48 videos | 89.0% | **89.6%** | +0.6 |
| Smooth motion | 48 videos | 98.2% | **98.5%** | +0.3 |
| Shows the right action | 24 videos | 100% | **100%** | 0 |
| Videos that really move | 48 videos | 87.5% | **83.3%** | -4.2 |
| Words spoken correctly (our own test) | 321 words, 40 videos | 93.5% | **91.0%** | -2.5 |

**What the scores miss:** we also looked at all 84 pairs. In about 7, ours made a mistake that the 113 GB version did not, such as a second motorbike. Another seed often helps.

**What we compare with:** MAGI-2 with QTIP compression, which stores each number in about 2 bits instead of 16. That alone takes it from 964 GB to 113 GB, and removing experts takes it to 87 GB. We have not tested the 964 GB original, which needs 8 cards with about 240 GB each. <sub>QTIP version by [Alissonerdx](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI).</sub>

We used VBench's own scoring code on 84 of its 946 prompts, with one video each instead of five. That is fair for comparing before and after, but don't compare these numbers with VBench's leaderboard.

[How we tested, with examples of what went wrong](docs/results.md)

## How does it compare with other models for 8 GB?

[MiniMax H3](https://huggingface.co/Comfy-Org/MiniMax-H3) is one of the most popular video models that run at home. Same prompt, 10 seconds, 640×352:

[![A dog drinks from a stream: MiniMax H3 on the left, our MAGI-2 on the right](assets/magi_vs_h3_dog.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/magi_vs_h3_dog.mp4)

*Left: H3, pruned INT8 version with the 8-step Turbo LoRA. Right: our 87 GB MAGI-2. Both videos are AI-generated, with sound. Our clip was made on a 48 GB card. The time below is from an 8 GB card.*

| | MiniMax H3 | **Ours, MAGI-2** |
| --- | ---: | ---: |
| Model alone | **21 GB** | 87 GB |
| Whole download, with text encoder and decoders | **42 GB** | 109 GB |
| 10 seconds of video on 8 GB | 6.5 minutes, RTX 5060 Ti limited to 8 GB | 16 minutes, RTX 3070 |
| Licence | [Its own](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE). To run it in the USA, the EU, the UK or South Korea you need [MiniMax's permission](https://platform.minimax.io/h3-license) | [Its own](licenses/MAGI-2-LICENSE). Non-commercial use only |

The two times are from different cards, so they are not a race.

**What is different about ours: you choose what it protects.** You are not stuck with the cut that someone else chose. Give the tool the kind of videos that you make, and it keeps the experts that they need. This works for MAGI-2 and LingBot-Video. Speech is an example: with all experts, 21 of 321 words were wrong. Our first cut got 59 wrong. We added spoken sentences to the prompts, and the next cut, at the same size, got 29 wrong. [Make your own](#compress-a-model-yourself)

One dog does not show which model is better. H3 is the smaller download, so try both on your own prompts.

## How it works

These models are a mixture of experts: thousands of small networks, of which only a few work at a time. MAGI-2 has 147,456.

![Record how much each expert is used, rank them, remove 25%, check on new prompts, and export the smaller model](blog/images/architecture.svg)

The quarter that we remove does only about 9% of the picture work, and the other experts take it over. There is no training. LingBot-Video is then also stored in 2 bits instead of 16. **You choose the prompts, and the tool protects the experts that they need.**

[More about the method](docs/how-it-works.md) · [The whole story, and what went wrong](blog/pruning-magi2.md)

## Compress a model yourself

**With a window:** [the app](app/README.md) for Windows and Linux. It is new, and not tried on a Windows PC yet.

<a href="app/README.md"><img src="app/assets/compare.webp" width="560" alt="The app, with example data: a smaller model next to the full one"></a>

**With Python:** `pip install -e ".[search]"`, then

```python
from vmcompressor import Project

project = Project.create("work", model="magi2", nodes_dir="MAGI-2-ComfyUI", models_dir="models")
project.record()                      # make videos, and record which experts they use
project.search("lite25", drop=0.25)   # find the 25% that is missed least
project.preview("lite25")             # test videos without those experts
project.export("lite25", "models/diffusion_models/lite25")   # write the smaller model
```

Every step is also a command, such as `vmcompressor record`. [Full guide: your own prompts, tests, adding a model](vmcompressor/README.md)

## Questions

| Question | Answer |
| --- | --- |
| I have more than 8 GB | You change nothing. It uses the extra memory |
| Does MAGI-2 run on 4 GB? | No. LingBot-Video should, with [smaller or shorter videos](docs/lingbot.md) |
| Can MAGI-2 make longer videos? | Yes, up to 30 seconds in **Empty Latent**. 10 seconds took 16 minutes on an RTX 3070 |
| Does it wear out my SSD? | Hardly. Making a video mostly reads |
| A building turned into tiles | That also happens before our cut. [What we know](blog/pruning-magi2.md#the-rainbow) |
| AMD card? | Not tested |

**Want to help?** Small fixes, issues and ideas are welcome. Larger contributions have to wait until v1 is finished. [Roadmap](docs/roadmap.md)

## More demos

Click a picture for the full video. We picked the ones that came out best. [More results, with examples of what went wrong](docs/results.md)

### MAGI-2 demos

**Against MAGI-2 by Sand.ai on WaveSpeed, in fast motion** (WaveSpeed on the left, our 87 GB on the right, 10 seconds)

[![A zebra gallops to its herd](assets/magi_zebra.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/magi_zebra.mp4)

[![A cat jumps for a leaf and climbs a tree](assets/magi_kitten.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/magi_kitten.mp4)

*Same prompt. WaveSpeed got the first frame of our video, so that both start the same. From there, each makes its own video. WaveSpeed's is sharper, because it makes 1080p and ours here is 640×352. WaveSpeed does not say if it runs the full 964 GB, and we have not run that ourselves.*

**Against QTIP compression alone** (113 GB on the left, our 87 GB on the right, same prompt and seed)

| | |
| --- | --- |
| [![A coral reef with a turtle](assets/magi_reef.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/magi_reef.mp4) | [![A hand lifts a slice of pizza](assets/pizza.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/pizza.mp4) |
| [![A dog catches a frisbee on the beach](assets/action.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/action.mp4) | |

[Pizza in all three versions](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/magi_pizza_3way.mp4)

### LingBot-Video demos

**Against the full model**

[![A frozen river: 60 GB on the left, ours with 8 GB on the right](assets/river.webp)](https://huggingface.co/JonathanColetti/LingBot-Video-MoE-DMD-Small/blob/main/samples/river.mp4)

*Same prompt and seed. Left: the 60 GB original. Right: our 8 GB version.*

**Step by step**

[![A glass building: the original, without 25% of the experts, and ours](assets/lingbot_building_3way.webp)](https://huggingface.co/JonathanColetti/LingBot-Video-MoE-DMD-Small/blob/main/samples/lingbot_building_3way.mp4)

*Left: the 60 GB original. Middle: 25% of the experts removed. Right: ours, which also stores the rest in 2 bits.*

**From one short sentence**

<a href="https://huggingface.co/JonathanColetti/LingBot-Video-MoE-DMD-Small/blob/main/samples/lingbot_car.mp4"><img src="assets/lingbot_car.webp" width="560" alt="A red vintage car on a coast road"></a>

*"A red vintage car drives along a coast road." Made in ComfyUI on an RTX 5060 Ti that we limited to 7.5 GB.*

## Thanks

MAGI-2 is by [Sand.ai](https://huggingface.co/sand-ai/MAGI-2). The QTIP-compressed version, the turbo LoRA and the ComfyUI nodes are by [Alissonerdx](https://github.com/alisson-anjos/MAGI-2-ComfyUI): most of the 91% is that compression. Removing 25% of the experts is our part.

[LingBot-Video](https://github.com/Robbyant/lingbot-video), the second model the tool supports, is by Robbyant.

<details>
<summary><b>Cite this tool</b></summary>

If you use this tool in your work, please cite it:

```bibtex
@software{coletti2026videomodelcompressor,
  author  = {Coletti, Jonathan},
  title   = {{Video Model Compressor: Make MoE Video Models Work on Smaller Graphics Cards}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/JonathanColetti/Video-Model-Compressor}
}
```

Please also credit the work it builds on: [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) by Sand.ai, [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) by Alissonerdx, and [REAP](https://arxiv.org/abs/2510.13999) for expert pruning in text models.

</details>

## Licence

**The tool is [Apache 2.0](LICENSE).** Use it for anything, also commercially.

**Models keep their own licence.** What you make with the tool follows the licence of the model you put in. MAGI-2 and the smaller version of it follow the [MAGI Model Community License](licenses/MAGI-2-LICENSE): non-commercial use only without permission from Sand.ai. LingBot-Video is Apache 2.0.

A few files here come from MAGI-2 projects or were made with MAGI-2, and follow its licence too. [NOTICE](NOTICE) lists them.

The smaller MAGI-2 is an unofficial modification based on the MAGI model: 25% of the experts are removed, the other weights are unchanged. It is not made or approved by Sand.ai. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
