# Video Model Compressor

### Make MoE video models work on smaller graphics cards

MoE (mixture of experts) models are built from thousands of small networks called experts, and only a few work at a time. **Video Model Compressor finds the experts a model uses least and removes them.** No training, and the weights that stay are not changed.

[![964 GB to 87 GB, 91% smaller: a fisherman at sunrise](assets/fisherman.webp)](assets/fisherman.mp4)

*Left: MAGI-2 from a paid service, which does not say if it runs the full 964 GB model. Right: ours, on an 8 GB card. [How we made it](#compared-with-qtip-compression-alone)*

MAGI-2 is an AI model that turns text into video with sound. The original is far too big for a home PC, so we made it **91% smaller**.

It runs on a gaming PC with an **8 GB graphics card, 32 GB of RAM and 115 GB free on a fast SSD**. Most of the model stays on the SSD and is read while it works, so a fast SSD matters. Type what you want to see, and you get a 5 second video at 640×352 in about 5 to 9 minutes.

**[Try it in your browser](https://huggingface.co/spaces/JonathanColetti/MAGI-2-8GB)** · [Run it in ComfyUI](#run-it-in-comfyui) · [See the results](#results) · [Watch the video](assets/fisherman.mp4)

## Choose what it protects

**You pick the prompts, and the tool protects the experts they need.** Start from the built-in mix and add the kinds of video you care about.

An example: our first MAGI-2 cut made speech worse. We added spoken sentences to the search, and wrong words fell from 59 to 29 out of 321, at the same size. With all experts it is 21.

Keep the general mix and add yours to it. A cut chosen with only one kind of video [did not do better](blog/pruning-magi2.md#cuts-for-one-kind-of-video). How to do it: [your own prompts](vmcompressor/README.md#your-own-prompts).

## How it works

MAGI-2 has 147,456 experts, in groups of 256. For each small piece of the video, 8 per group do the work. They are not used equally. We remove 25% of the experts, but they do only about 9% of the picture work. That work is not lost, because the experts that stay take it over.

![Record how much each expert is used, rank them, remove 25%, check on new prompts, and export the smaller model](blog/images/architecture.svg)

1. **Record.** The model makes videos from standard [VBench](https://github.com/Vchitect/VBench) prompts: people, animals, food, cities and more, plus street cars, fast movement and spoken sentences. The tool records how much every expert is used.
2. **Rank.** Every expert gets a score for how much it is used. Video, sound and text are measured separately and the highest one counts, so an expert that matters for sound is not thrown out because the picture hardly needs it.
3. **Remove.** 25% of the experts go: 36,880. An automatic search decides how many to take from each layer.
4. **Check.** It makes videos from new prompts, before and after, and lists which kinds of video are most at risk.

The automatic search is inspired by [Heretic](https://github.com/p-e-w/heretic). It tries many ways to spread the cut and keeps the one that changes the model's output least. For MAGI-2 it takes most from the middle and the last layers, and least from the layers in between:

![From 7% to 43% of the experts go, depending on the layer](blog/images/cut_per_layer_2.svg)

Removing experts by how much they are used is a known idea for text models, for example [REAP](https://arxiv.org/abs/2510.13999). This tool brings it to video with sound, and shows what breaks.

This is one real group, from our first cut. The brighter an expert, the more it is used:

![193 of 256 experts stay. The 63 least used are removed.](blog/images/expert_group.svg)

## How much you save

| | Original MAGI-2 | This version |
| --- | ---: | ---: |
| Size | 964 GB | **87 GB (91% smaller)** |
| What it needs | 8 cards with about 240 GB each, says Sand.ai | **one 8 GB card** |

Most of that saving comes from QTIP, a compression method that stores each number of the model in about 2 bits instead of 16. [Alissonerdx's QTIP version](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) is 113 GB. We then removed 25% of the experts. That makes the file smaller and the video a bit faster. It does not lower the card memory: fitting on 8 GB comes from Alissonerdx's low-memory code.

**QTIP is not part of this tool yet.** We are working on it, and it may become an optional step before the experts are removed.

## Results

[![A hand lifts a slice of pizza: 113 GB on the left, 87 GB on the right](assets/pizza.webp)](assets/pizza.mp4)

*Same prompt and seed. Left: MAGI-2 with QTIP compression, 113 GB. Right: the same with our cut on top, 87 GB.*

We tested on 24 random prompts it had never seen. **23 of 24 still look good to us.**

| Compared with the 113 GB version | Simple cut | **Our cut** |
| --- | ---: | ---: |
| Change in the model's output (lower is better) | 0.058 | **0.044 (25% less)** |
| Smaller change, out of 24 prompts | 0 | **24** |
| Picture closer to the 113 GB version, out of 24 | 9 | **15** |
| Same sound (CLAP, 1.00 is the same) | 0.96 | **0.97** |

**Speech gets slightly worse.** In 40 standard sentences, 21 of 321 words were wrong before our cut and 29 after it. Of the 40 clips, 24 are word-perfect, against 30 before. Our first cut got 59 words wrong, so we added spoken sentences to the prompts that choose the experts. For videos where people talk, the larger 113 GB version is better.

Both cuts remove 25% of the experts. The simple cut takes the same share from every layer. Ours comes from an automatic search: 144 tries, then 48 more with spoken sentences.

![On all 24 unseen prompts our cut changes the output less than the simple cut](blog/images/fair_test_2.svg)

[![Before and after: peacock, neon building, pizza, violin lesson](assets/before_after.webp)](assets/before_after.mp4)

*Four of the 24, before and after our cut. Same prompt and seed.*

**Here is every one, good and bad.** Left is before, right is with 25% of the experts off.

[![All 24 tests](assets/vbench_all_24.jpg)](assets/vbench_all_24.mp4)

[Play all 24](assets/vbench_all_24.mp4)

This is the one that went wrong. The charts on the screen turned into blocks of colour. The new cut did not fix it:

![Left: charts on the screen. Right: blocks of colour.](assets/vbench_worst.jpg)

<details>
<summary>How we tested</summary>

- The prompts are a random draw from [VBench](https://github.com/Vchitect/VBench), one try each. 56 other prompts picked the experts: 32 from VBench and 24 spoken sentences. It is not an official VBench score.
- We judged by eye, from five frames of each video. Small details often change.
- The search measured its tries on 24 of these prompts, 8 of them spoken, and on none of the 24 test prompts.
- "Change in the output" is how far the model's prediction moves when the experts are gone, averaged over two steps.
- The sound stays close too. CLAP, a model that compares sounds, gives 0.97 on average between before and after. Two different prompts get 0.58, and 1.00 is the same sound.

</details>

### 10-second scenes with movement

[![A dog catches a frisbee: 113 GB on the left, 87 GB on the right](assets/action.webp)](assets/action.mp4)

*A dog runs along the beach and catches a frisbee. Same prompt and seed, 10 seconds. Left: 113 GB, made on a 48 GB card. Right: our 87 GB, made on an 8 GB RTX 3070 in 16 minutes. We picked this one because it came out well: one of the bad ones is below.*

We made 84 more clips of 10 seconds with each version, 48 of them with movement, and scored them with [VBench](https://github.com/Vchitect/VBench)'s own code:

| VBench measure | Clips | 113 GB | **Ours, 87 GB** |
| --- | ---: | ---: | ---: |
| Picture quality | 84 | 65.1% | **64.9%** |
| Looks good | 84 | 64.1% | **64.4%** |
| Subject stays the same | 48 | 89.0% | **89.6%** |
| Smooth motion | 48 | 98.2% | **98.5%** |
| Shows the right action | 24 | 100% | **100%** |
| Clips that really move | 48 | 42 | **40** |

**These scores miss some mistakes.** We also looked at frames from all 84 pairs. In about 7, our cut makes a mistake that the 113 GB version does not: a second motorbike, an extra man in a handshake, a trumpet with two bells. The 113 GB version makes mistakes too, just fewer. Fast action is where you are most likely to see it. Another seed often helps.

![Top, 113 GB: one motorbike. Bottom, ours: two motorbikes that become one.](assets/action_worst.jpg)

*One of the bad ones. Top: 113 GB. Bottom: ours starts with two motorbikes.*

<details>
<summary>How we scored, and how it compares with H3</summary>

- One video per prompt, seed 1, 640×352, 8 steps. VBench asks for five videos per prompt, so this is **not an official VBench score**. It only compares these two versions.
- The prompts are a fixed random draw from VBench: `--prompts benchmark`. None of them picked the experts.
- Five more VBench measures had 4 clips each, too few to say anything. The other five need extra software, and we did not run them.
- We also made 12 of the action prompts with H3, a paid online service. H3 has the sharper picture (73.5% against 65.4%) and smoother motion (99.2% against 98.6%). Ours scores higher on looks (67.4% against 62.3%) and more of its clips really move (9 of 12 against 5). H3 made larger videos with more frames per second, and 12 prompts are few, so this is not a ranking.
- We found no published VBench score for the original MAGI-2. The [KwaiMuse report](https://arxiv.org/abs/2612.19171) (table 5) used six VBench measures on the older MAGI-2 Preview: picture quality 73.7%, looks 55.0%, smooth motion 98.2%, subject stays the same 84.7%. Those were product videos made from reference pictures, so **the numbers cannot be compared with ours**.

</details>

## Run it in ComfyUI

In your `ComfyUI/custom_nodes` folder:

```bash
git clone https://github.com/JonathanColetti/Video-Model-Compressor
python Video-Model-Compressor/setup_magi2_lite.py
```

**Installed it before 31 December 2026?** Get the version with better speech: run `git pull` in the `Video-Model-Compressor` folder, then the setup command again. It downloads the 87 GB model again and replaces the old one. If you made the small model from your own 113 GB copy, delete the folder `models/diffusion_models/magi2_lite25` first.

On Windows you can double-click `setup_magi2_lite.bat` instead of the second line. We tested the install on Linux, but not on Windows yet: if something goes wrong, please open an [issue](https://github.com/JonathanColetti/Video-Model-Compressor/issues).

Then restart ComfyUI, open `Workflow > Browse Templates > Video-Model-Compressor > magi2_lite25_t2v_8step` and press **Run**.

You need an NVIDIA card with 8 GB, 32 GB of RAM and 115 GB free on a fast SSD. The script downloads about 109 GB once, and asks first. If it stops, run it again: it goes on where it was. The model itself is on [Hugging Face](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo), for non-commercial use only.

| If | Then |
| --- | --- |
| ComfyUI is not found | Add `--comfy /path/to/ComfyUI` |
| The disk is too small | Add `--models /path/on/another/disk` |
| Nodes are red | Restart ComfyUI. Still red: run the command again and read its last lines |

## LingBot-Video: 60 GB made 8 GB

[![A frozen river: 60 GB on the left, 8 GB on the right](assets/river.webp)](assets/river.mp4)

*Same prompt and seed. Left: the full [LingBot-Video MoE DMD](https://huggingface.co/robbyant/lingbot-video-moe-dmd-30b-a3b), 60 GB. Right: ours, with 25% of the experts removed and the rest in 2 bits. Both made on a large card. The video changes, because every version draws its own take.*

It makes videos **without sound**, 5 seconds at 832×480, and the licence (Apache 2.0) allows commercial use. In your `ComfyUI/custom_nodes` folder:

```bash
git clone https://github.com/JonathanColetti/Video-Model-Compressor
python Video-Model-Compressor/setup_lingbot.py
```

Restart ComfyUI and open `Workflow > Browse Templates > Video-Model-Compressor > lingbot_small_t2v`. The download is 18 GB. You need an NVIDIA card and 32 GB of RAM. We recommend 8 GB of card memory; with 4 GB, choose 4 seconds or a smaller size.

| Card memory | Video | Time | Peak card memory |
| --- | --- | ---: | ---: |
| 8 GB (7.5 usable) | 832×480, 5 seconds | 7.6 minutes | 6.8 GB |
| 4 GB (3.7 usable) | 832×480, 4 seconds | 6.6 minutes | 3.2 GB |
| 2 GB (1.75 usable) | 480×272, 5 seconds | 5.1 minutes | 1.7 GB |

We measured this with one prompt each, on an RTX 5060 Ti that we limited to this much memory. Real small cards are slower, and we have not tried one yet. See 2 GB as an experiment: many of those cards are too old for today's PyTorch.

**Short prompts work too.** The model was trained on long descriptions and draws strange animals from a short sentence. So the node first writes the description, with the language model that is there anyway. Switch off `write_details` if you wrote a long one yourself.

**What goes wrong:** we looked at 8 videos next to the full model's. Cars were about as good. In one meeting room the screen showed up again on the ceiling, and in one café there were extra legs in the background. Nonsense subtitles sometimes appear, in the full model too.

## Compared with QTIP compression alone

This is what removing 25% of the experts adds on top of [Alissonerdx's QTIP version](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI). Speed and memory were measured with the simple cut, which is almost the same size (87.6 GB).

| RTX 3070, 8 GB, 5 seconds of video, 6 steps | QTIP compressed | QTIP + our cut | Change |
| --- | ---: | ---: | ---: |
| Model size | 113.1 GB | 87.3 GB | **−23%** |
| Read from the SSD | 633 GB | 482 GB | **−24%** |
| Time, 640×352 (two runs each) | 336 s | 290 s | **−14%** |
| Time, 896×512 (one run each) | 627 s | 600 s | **−4%** |
| Peak card memory, 640×352 | 6.8 GB | 7.2 GB | +7% |

<details>
<summary>How we made the fisherman at the top</summary>

- **Left:** WaveSpeed, a paid service, 1080p, made smaller here. We do not know which weights it runs.
- **Right:** our 87 GB model, with our first cut, on an RTX 5060 with 8 GB, 896×512, 8 steps, 17.5 minutes.
- We gave ours the first frame of the left video, so both start the same. From there our model makes the video by itself.
- The left prompt also says "and gulls". We left those words out on the right, because our model drew large birds across the sky.
- We picked this one from several tries, so it shows the model at its best. The 24 tests above are the fair ones.
- We have not run the 964 GB original ourselves.

</details>

## Compress a model yourself

**Prefer a window to a terminal?** [The app](app/README.md) for Windows and Linux does the same with buttons. It is new: on Windows it is built but not tried yet.

[![The app: a smaller model next to the full one](app/assets/compare.webp)](app/README.md)

```bash
pip install -e ".[search]"
```

```python
from vmcompressor import Project

project = Project.create("work", model="magi2", nodes_dir="MAGI-2-ComfyUI", models_dir="models")
project.record()                      # make 63 videos, record which experts they use
project.search("lite25", drop=0.25)   # find the 25% that is missed least
print(project.map("lite25"))          # what is at risk, for each type of video
project.preview("lite25")             # the test videos without those experts
project.export("lite25", "models/diffusion_models/lite25")   # write the smaller model
```

No time for a search? `project.cut("lite25", drop=0.25)` takes the least used quarter right away.

Every step is also a command: `vmcompressor record`, `cut`, `search`, `map`, `preview`, `score`, `export`.

[Full guide: your own prompts, benchmarks, automatic search, adding a model](vmcompressor/README.md) · [How we did it, and what went wrong](blog/pruning-magi2.md)

## Works with

| Model | Status |
| --- | --- |
| MAGI-2, QTIP 1.5-bit mix | works |
| MAGI-2, QTIP 2-bit | should work, not tested |
| [LingBot-Video MoE DMD](https://huggingface.co/robbyant/lingbot-video-moe-dmd-30b-a3b), 30B | works, [8 GB version for ComfyUI](#lingbot-video-60-gb-made-8-gb) |
| Other mixture-of-experts video models | one plug-in class each, see the guide |

## Roadmap

**We are not taking larger contributions until v1 is finished.** Small fixes, such as typos and bugs, are welcome. So are issues and ideas. After v1 we will open the bigger items below to everyone.

**Compression**
- [ ] QTIP compression as an optional step (in progress). Today the tool starts from a model that is already compressed
- [ ] A choice of bits: 1.5, 2, 3 and 4
- [ ] Mixed bits: more for the experts that work most, fewer for the rest
- [ ] Test the cut on the QTIP 2-bit version of MAGI-2
- [ ] Support other formats, such as W4A8 (4-bit)

**Better cuts**
- [x] A longer automatic search: 60 tries, [less change than the simple cut](#results)
- [ ] Find the cause of the rainbow and tile patterns. [First lead](blog/pruning-magi2.md#the-rainbow): the tiles need strong compression and the turbo LoRA together. Next: more seeds
- [x] Search with a free curve over the layers, more prompts and three algorithms (TPE, CMA-ES, random)
- [ ] Run it on MAGI-2 with hundreds of tries, and compare the algorithms
- [x] Better speech: spoken sentences help to choose the experts, and [half as many words are wrong](#results)
- [ ] Measure every layer by itself, then share out the cut

**Tests**
- [x] Speech on 40 random sentences instead of 10
- [x] Sound and speech checks inside the tool: `vmcompressor score --sound`
- [ ] Speech checks for languages without spaces between words, such as Chinese
- [ ] The Windows installer on a real PC

**Models**
- [x] [An app](app/README.md) for Windows and Linux, written in Rust
- [ ] A whole real model made with the app, and the app on a real Windows PC
- [x] LingBot-Video as the second MoE model: [60 GB made 8 GB](#lingbot-video-60-gb-made-8-gb)
- [ ] LingBot-Video from a first picture
- [ ] More models. [One class is enough to start](vmcompressor/README.md#add-a-model)

To run the tests you do not need a graphics card: `pip install -e ".[test]"`, then `pytest tests`.

## Common questions

| Question | Answer |
| --- | --- |
| I have more than 8 GB. Do I change something? | No. The loader sees your card and uses the extra memory. You can also choose a larger size in **Empty Latent** |
| Can it make longer or smoother videos? | Yes. In **Empty Latent**, set the seconds (up to 30) or 25 fps. Both take longer. On an RTX 3070 with 8 GB and 32 GB of RAM, 10 seconds took 16 minutes, and 34 minutes at 25 fps |
| Does it wear out the SSD? | Making a video mostly reads from the SSD, and reading hardly wears it. The download is written once |
| An animal or person looks wrong | Try another seed. Fast turns are the hardest |
| AMD card? | Not tested. The nodes are made for NVIDIA |

## Limits

- It does not make a 4 GB card work. Card memory stays about the same.
- Glass buildings with many small windows can turn into tiles or coloured shapes. The QTIP-compressed version has the tiles too, with all its experts. [In our test](blog/pruning-magi2.md#the-rainbow) they only appeared with the turbo LoRA.
- Sound: on 24 unseen prompts it stays close to the version before our cut (0.97 similarity with CLAP, where 1.00 is the same and unrelated prompts get 0.58). **Speech gets slightly worse**: a few more words are wrong or missing, see [Results](#results).

## Cite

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

## Thanks

MAGI-2 is by [Sand.ai](https://huggingface.co/sand-ai/MAGI-2). The QTIP-compressed version, the turbo LoRA and the ComfyUI nodes are by [Alissonerdx](https://github.com/alisson-anjos/MAGI-2-ComfyUI): most of the 91% is that compression. Removing 25% of the experts is our part.

[LingBot-Video](https://github.com/Robbyant/lingbot-video), the second model the tool supports, is by Robbyant.

## Licence

**The tool is [Apache 2.0](LICENSE).** Use it for anything, also commercially.

**Models keep their own licence.** What you make with the tool follows the licence of the model you put in. MAGI-2 and the smaller version of it follow the [MAGI Model Community License](licenses/MAGI-2-LICENSE): non-commercial use only without permission from Sand.ai. LingBot-Video is Apache 2.0.

A few files here come from MAGI-2 projects or were made with MAGI-2, and follow its licence too. [NOTICE](NOTICE) lists them.

The smaller MAGI-2 is an unofficial modification based on the MAGI model: 25% of the experts are removed, the other weights are unchanged. It is not made or approved by Sand.ai. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
