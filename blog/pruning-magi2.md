# MAGI-2, 91% smaller: 964 GB → 87 GB, on an 8 GB card

*Written on December 30, 2026, last changed on January 1, 2027.*

| | Before | Now | Change |
|---|---:|---:|---:|
| Size, against Sand.ai's original | 964 GB | 87.3 GB | **−91%** |
| Size, against the QTIP-compressed version we started from | 113.1 GB | 87.3 GB | **−23%** |
| Read from the SSD per video | 633 GB | 482 GB | **−24%** |
| Time, 640×352 | 336 s | 290 s | **−14%** |
| Time, 896×512 | 627 s | 600 s | **−4%** |
| Peak card memory, 640×352 | 6.8 GB | 7.2 GB | +7% |

![Size: 964 GB, then 113 GB with QTIP, then 87 GB with our cut](images/size.svg)

*Everything below the first row is against the QTIP-compressed version. RTX 3070 with 8 GB, 5 seconds of video, 6 steps. 640×352 is the average of two runs, 896×512 is one run, so take the times as a guide. The changes were calculated before rounding. Speed and memory were measured with the simple cut, which is almost the same size (87.6 GB).*

**Built on:** [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) by Sand.ai, and the QTIP-compressed version, turbo LoRA and low-memory code by [Alissonerdx](https://github.com/alisson-anjos/MAGI-2-ComfyUI). Most of the 91% is that compression. Our part is removing 25% of the experts.

MAGI-2 is a 482-billion-parameter model that makes video with sound. Even strongly compressed with QTIP it is 113 GB. Someone with an 8 GB card and 32 GB of RAM asked for a version that fits their PC.

So we tried the blunt question: what if we just remove parts of it?

## It already runs on 8 GB

Before cutting anything, we ran the QTIP-compressed version, with all its experts, on a rented RTX 3070 with 8 GB and 32 GB of RAM. This works because of [Alissonerdx's](https://github.com/alisson-anjos/MAGI-2-ComfyUI) low-memory code, not because of us.

| 5 seconds of video, 6 steps | Time | Peak card memory | Picture |
| --- | ---: | ---: | --- |
| 640×352 | 6.7 min | 6.8 GB | good |
| 896×512 | 10.4 min | 7.3 GB | good |
| 1280×720 | 32 min | 7.1 GB | a ghost of the face |

One prompt, one seed, a Linux server with nothing else on the card. This was our first measurement. In the later comparison at the top, the same model took 336 seconds (5.6 minutes) at 640×352.

Every video read 633 GB from the SSD, because the model does not fit in memory and is loaded again at every step. That is the number we want to bring down.

## Try it

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/JonathanColetti/Video-Model-Compressor
python Video-Model-Compressor/setup_magi2_lite.py
```

Restart ComfyUI, open the template `magi2_lite25_t2v_8step` and press Run.

## The idea

MAGI-2 is a mixture of experts. Each layer has 16 groups of 256 small experts, and every token uses only 8 per group. If some do very little, maybe nobody misses them.

![In one real group, 193 of 256 experts stay. The 63 least used are removed.](images/expert_group.svg)

This is one real group, and the model has 576 of them. If all experts were equally busy, a quarter of them would do 25% of the work. The quarter we remove does only about **9%** of the picture work.

That 9% is not cut out of the video. The router still picks 8 experts for every small piece, it just takes the next best ones that are left. So nothing goes missing, but some pieces get their second choice. That is why details change, and why a few videos get worse.

### How the tool works

![Record how much each expert is used, rank them, remove 25%, check on new prompts, and export the smaller model](images/architecture.svg)

**QTIP is not part of this tool yet.** We are working on it, and it may become an optional step before the experts are removed. For now we start from Alissonerdx's compressed model.

The prompts that check the result are never the ones that picked the experts. We learned that the hard way, see mistake 1.

We counted how often each expert was used, and hid the least used quarter:

```python
project.record()                    # make videos, count the experts
project.cut("lite25", drop=0.25)    # hide the least used quarter
project.preview("lite25")           # make the videos again
```

Most videos still looked good. Galloping horses, a wet stone street, a neon crossing: other details, similar quality.

## Mistake 1: we tested on the training clip

Our first numbers said that a cut made for one kind of video loses only 2–3% of the routing. Exciting, and wrong: we had measured each cut on the same clip that we made it with.

On new videos, a "people" cut lost 15.2%. A cut made from *animals and places* lost 15.1% on the same people video. So there is no simple "people only" version of the model hiding inside.

**What we changed:** the tool now keeps two lists of prompts. One picks the experts, the other only measures. They never mix.

## Mistake 2: three frames are not a video

We called a neon street with 40% removed "clean" after looking at three frames. Watching it in motion showed a person who fades away in the middle of the street.

**What we changed:** we aim for 25% and not 40%, and the tool says in its own guide that no number replaces looking.

## The rainbow

Then this happened: a man in an office, 25% of the experts removed, and rainbow stripes all over the windows behind him.

![Left: with rainbow stripes. Right: the same prompt, seed, steps and removed experts on another graphics card.](images/rainbow_two_cards.jpg)

What we found, in order:

1. **It is not one missing expert.** The 40% cut removes everything that the 25% cut removes, and more. It was clean.
2. **We used fewer steps than recommended.** The guide for this compressed model says 8 steps with the fast LoRA. We used 6.
3. **The same cut can be clean.** We ran exactly the same prompt, seed, steps and removed experts on another graphics card. No rainbow.

4. **The later layers may matter more.** We removed the same quarter, but only in one half of the model. Only in layers 2–19: clean. Only in layers 20–37: the windows turn into coloured shapes again, a bit different from the first time.

![Left: experts removed only in layers 20–37. Right: only in layers 2–19.](images/rainbow_layers.jpg)

The third one surprised us. So we repeated the run two more times on the second card. All three files are identical, down to the last byte. So it was not random on that card, and the difference came with the change of machine. Our best guess is that tiny rounding differences between cards are enough to tip a video that is already on the edge.

Then we looked at the QTIP-compressed version again, with nothing removed. In 2 of 6 new videos the buildings behind the window turn into a mosaic of flat tiles. One was made with 6 steps and one with 8.

![The QTIP-compressed version, nothing removed. Left: 6 steps. Right: 8 steps. The buildings turn into tiles.](images/mosaic_full_model.jpg)

So removing experts may not be the root cause. Our best explanation now: a glass building with hundreds of small windows is a weak spot of this compressed model, and removing experts sometimes turns it into a rainbow.

So we made the same office video again with nothing removed, in three ways and with six seeds each, on the same type of card:

| Version | Steps | Buildings turned into tiles |
| --- | --- | --- |
| QTIP 1.5-bit with the turbo LoRA | 8 | 2 of 6 |
| 4-bit with the turbo LoRA | 8 | 0 of 6 |
| QTIP 1.5-bit without the turbo LoRA | 16 | 0 of 6 |

![Two seeds, three ways, nothing removed. Only the QTIP version with the turbo LoRA has tiles.](images/tiles_three_ways.jpg)

The tiles only showed up when strong compression and the turbo LoRA came together. And they were there with all experts in place, so our cut did not cause them.

**Not proven yet:** six seeds is a small test, and 2 of 6 against 0 of 6 can be luck. The three versions also draw different buildings, and some have fewer small windows. We judged by eye, from one frame per video.

**Still open:** the rainbow itself did not come back in this test. Our new cut (below) takes fewer experts from the later layers. With it we made the same six seeds again: no rainbow, and tiles in 2 of 6. They are the same two seeds that had tiles with nothing removed. In 9 more videos with 25% removed over all layers, the rainbow did not come back.

To find such videos without watching everything, we measure fine colour patterns. The broken video scored 0.73. The original scored 0.40, and the clean run on the other card 0.40. It has a blind spot: it missed both mosaics, because they have little colour. We found them by looking.

## The search: 27% less change, same size

At first we took 25% from every layer. Then we let the tool try 60 ways to spread the same cut, inspired by [Heretic](https://github.com/p-e-w/heretic). It measures how far the model's output moves and keeps the cut that moves it least.

![60 search tries: the simple cut scores 0.077, the best 0.062](images/search_tries.svg)

This is where the best try takes its experts from:

![59% of the experts go in the first layer, 13% to 22% in the later ones](images/cut_per_layer.svg)

It takes many experts from the early layers and few from the later ones. That fits the rainbow test above, where cutting only the later layers gave coloured shapes and cutting only the early ones did not.

The search only saw 4 prompts, so its own score could be too good. The fair test is 24 prompts it never saw:

| Compared with the 113 GB version | Simple cut | New cut |
| --- | ---: | ---: |
| Change in the output, lower is better | 0.058 | **0.042** |
| Smaller change | 0 of 24 | **24 of 24** |
| Picture closer (PSNR) | 8 of 24 | **16 of 24** |
| Same sound (CLAP) | 0.96 | **0.98** |

![On all 24 unseen prompts the new cut changes the output less](images/fair_test.svg)

**Why not 1,000 tries?** This search had only two settings for the layers, and it saw 4 prompts. With many more tries it would mostly learn those 4 prompts by heart. So the tool now has a freer curve over the layers, prompts from every kind of video, and a last round on prompts the search did not see. That version made the cut that we publish now, see [mistake 4](#mistake-4-we-never-asked-about-speech).

## Mistake 3: use is not the same as damage

Our risk map counts how much work the removed experts did. By that number the new cut is *worse*: 9.3% of the picture work on new prompts, against 7.8%. But the output changes less.

The reason is where the work is. In the first of these layers the new cut removes experts that did about a third of the picture work, and the video hardly minds.

**What we changed:** the guide now says to compare two cuts by how far the output moves, and to use the map only to see which kinds of video are at risk.

## Mistake 4: we never asked about speech

The search only saw videos without speech. When we tested 24 spoken sentences, the new cut had 42 of 190 words wrong, against 14 before.

**What we changed:** 24 spoken sentences now help to choose the experts, next to the 32 VBench prompts, and the tool scores talking clips by their sound. Then we tested on 40 other sentences. Whisper wrote down what it heard:

| Wrong words | All experts | First cut | With spoken sentences |
| --- | ---: | ---: | ---: |
| 24 sentences, 190 words | 14 | 42 | **18** |
| 16 more, 131 words | 7 | 17 | **11** |
| All 40, 321 words | 21 | 59 | **29** |

So speech is still slightly worse than with all experts. In the 16 extra sentences, most of the gain comes from one clip that the first cut turned into gibberish.

It is not free either. On the 24 prompts without speech the output now changes by 0.044, against 0.043 with the first cut measured in the same run, and the new cut is worse on 17 of 24. By eye we saw no new damage. We think the trade is worth it, and this is the version that we publish.

![From 7% to 43% of the experts go, depending on the layer](images/cut_per_layer_2.svg)

## Cuts for one kind of video

If you only make videos of people, can we remove the experts for everything else? We expected a big win. There is almost none.

We removed 25% in different ways and measured, on new prompts, how much of the router's picture weight falls on removed experts. Lower is better. This is an average over the 8 VBench categories, with 3 new prompts each.

| Experts chosen with | Picture weight lost |
| --- | --- |
| All kinds of video | 7.8% |
| Only 4 prompts of that kind | 8.1% |
| All kinds, with that kind counted 7 times | 7.4% |
| All kinds except that one | 8.2% |

Even a cut that never saw a category does almost as well on it. So in MAGI-2 the experts do not seem to split up by subject such as people, food or cars. With 50% removed the picture is the same: 26.3% against 25.3%.

What the experts do split by is picture, sound and prompt. But that does not buy much either: if we ignore the sound when choosing, the loss for the picture goes from 7.8% to 7.0%, and for the sound from 1% to 21%.

These are router numbers, not finished videos, and they all use the simple cut. 4 prompts to choose with is few. For now we recommend one general cut.

## Not cherry-picked

It is easy to choose prompts that make you look good. So the main test uses 56 prompts drawn at random from [VBench](https://github.com/Vchitect/VBench), a common benchmark for video models. The script that draws them is in the repo. It is a sample and not an official VBench score.

32 of them picked the experts and the other 24 were the test. By eye, 23 of the 24 hold up with 25% of the experts off. In the other one, the charts on a meeting room screen became blocks of colour. The searched cuts did not fix that one. [All 24 are here](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/vbench_all_24.mp4).

## Ten seconds, with movement

People on Reddit said that our demos barely move, and they were right. So we made 84 clips of 10 seconds with each version, 48 of them with movement, and scored them with VBench's own code.

The scores hardly change. Picture quality goes from 65.1% to 64.9%, and a steady subject from 89.0% to 89.6%. Clips that really move go from 42 of 48 to 40.

Our eyes were stricter. In about 7 of the 84, our cut makes a mistake that the 113 GB version does not, such as a second motorbike or an extra man in a handshake. A score that averages over a whole video does not notice that. [The table and one of the bad ones are here](../docs/results.md#10-second-scenes-with-movement).

## What this does not show yet

- **The small file is real, but young.** The whole model without a quarter of its experts is 87 GB. It runs in ComfyUI: 5 seconds at 640×352 with 8 steps took 6.5 minutes on the 8 GB card, from start to finished file.
- **It will not make a 4 GB card work.** Each token still uses 8 experts, so card memory stays about the same. The gain should be in the download, the SSD and the RAM.
- **Speech is slightly worse.** 29 of 321 words are wrong, against 21 with all experts. See [mistake 4](#mistake-4-we-never-asked-about-speech). Other sound: on 24 unseen prompts, CLAP gives 0.97 similarity between before and after our cut. 1.00 is the same sound, and unrelated prompts get 0.57.

We have not timed the 964 GB original, so all speeds are against the QTIP-compressed version.

## Credit

MAGI-2 is by Sand.ai. The compressed models, the fast LoRA and the low-memory code are by Alissonerdx. Pruning experts by use is known from text models, for example REAP by Cerebras. LLM Compressor already offers it for text models. What we add is video: which kinds of video suffer, and by how much. The automatic search in our tool is inspired by Heretic.
