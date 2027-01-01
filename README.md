# Video Model Compressor

**Run huge video models on a normal graphics card.** This tool finds the parts of a model that do the least work and removes them.

[![MAGI-2: 964 GB to 87 GB. A fisherman at sunrise](assets/fisherman.webp)](assets/fisherman.mp4)

*Left: MAGI-2 from a paid online service, which does not say if it runs the full 964 GB. Right: our 87 GB version on an 8 GB card. [How we made it](docs/results.md#compared-with-qtip-compression-alone)*

| Ready to use | Size | Makes | You need |
| --- | --- | --- | --- |
| [**MAGI-2**](#magi-2) | 964 GB → **87 GB** | video with sound | 8 GB card, 32 GB RAM, 115 GB on an SSD |
| [**LingBot-Video**](#lingbot-video) | 60 GB → **8 GB** | video without sound | 8 GB card, 32 GB RAM, 18 GB of disk |

**[Try MAGI-2 in your browser](https://huggingface.co/spaces/JonathanColetti/MAGI-2-8GB)** (free Hugging Face login) · [Compress a model yourself](#compress-a-model-yourself)

## Install

Both run in [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and need an NVIDIA card. In your `ComfyUI/custom_nodes` folder:

```bash
git clone https://github.com/JonathanColetti/Video-Model-Compressor
```

### MAGI-2

```bash
python Video-Model-Compressor/setup_magi2_lite.py
```

Restart ComfyUI, open `Workflow > Browse Templates > Video-Model-Compressor > magi2_lite25_t2v_8step` and press **Run**. The download is 109 GB. A 5 second video at 640×352 takes about 5 to 9 minutes. For non-commercial use only.

### LingBot-Video

```bash
python Video-Model-Compressor/setup_lingbot.py
```

Restart ComfyUI, open `lingbot_small_t2v` in the same place and press **Run**. The download is 18 GB. A 5 second video at 832×480 takes about 8 minutes on an RTX 5060 Ti. Commercial use is allowed. [Smaller cards, speed and known mistakes](docs/lingbot.md)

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

[![A dog catches a frisbee: 113 GB on the left, 87 GB on the right](assets/action.webp)](assets/action.mp4)

*MAGI-2, same prompt and seed. Left: 113 GB, before our cut. Right: 87 GB, after it. We picked this one because it came out well.*

- **Most videos hold up.** On 24 random prompts, 23 still look good to us.
- **Fast action is the weak spot.** In about 7 of 84 longer clips, our cut made a mistake that the 113 GB version did not, such as a second motorbike. Another seed often helps.
- **Speech is slightly worse.** 29 of 321 words were wrong, against 21 before.
- **We have not tested the 964 GB original.** It needs 8 cards with about 240 GB each. We compare with [Alissonerdx's 113 GB version](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI), and most of the saving comes from that compression.

[All results, with every test video, good and bad](docs/results.md)

## How it works

These models are a mixture of experts: thousands of small networks, of which only a few work at a time. MAGI-2 has 147,456.

![Record how much each expert is used, rank them, remove 25%, check on new prompts, and export the smaller model](blog/images/architecture.svg)

The quarter that we remove does only about 9% of the picture work, and the other experts take it over. There is no training. **You choose the prompts, and the tool protects the experts that they need.**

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
