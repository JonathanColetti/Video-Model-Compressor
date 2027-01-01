# MAGI-2: all results

[Back to the front page](../README.md)

The **964 GB original is not in these tests.** It needs 8 cards with about 240 GB each, and we have not run it. "Before" is always the 113 GB version, which is already compressed. So the numbers show what our cut changes, not what is lost on the way from 964 GB to 113 GB.

## 24 new prompts

[![A hand lifts a slice of pizza: 113 GB on the left, 87 GB on the right](../assets/pizza.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/pizza.mp4)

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

![On all 24 unseen prompts our cut changes the output less than the simple cut](../blog/images/fair_test_2.svg)

[![Before and after: peacock, neon building, pizza, violin lesson](../assets/before_after.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/before_after.mp4)

*Four of the 24, before and after our cut. Same prompt and seed.*

**Here is every one, good and bad.** Left is before, right is with 25% of the experts off.

[![All 24 tests](../assets/vbench_all_24.jpg)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/vbench_all_24.mp4)

[Play all 24](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/vbench_all_24.mp4)

This is the one that went wrong. The charts on the screen turned into blocks of colour. The new cut did not fix it:

![Left: charts on the screen. Right: blocks of colour.](../assets/vbench_worst.jpg)

<details>
<summary>How we tested</summary>

- The prompts are a random draw from [VBench](https://github.com/Vchitect/VBench), one try each. 56 other prompts picked the experts: 32 from VBench and 24 spoken sentences. It is not an official VBench score.
- We judged by eye, from five frames of each video. Small details often change.
- The search measured its tries on 24 of these prompts, 8 of them spoken, and on none of the 24 test prompts.
- "Change in the output" is how far the model's prediction moves when the experts are gone, averaged over two steps.
- The sound stays close too. CLAP, a model that compares sounds, gives 0.97 on average between before and after. Two different prompts get 0.57, and 1.00 is the same sound.

</details>

## 10-second scenes with movement

[![A dog catches a frisbee: 113 GB on the left, 87 GB on the right](../assets/action.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/action.mp4)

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

![Top, 113 GB: one motorbike. Bottom, ours: two motorbikes that become one.](../assets/action_worst.jpg)

*One of the bad ones. Top: 113 GB. Bottom: ours starts with two motorbikes.*

<details>
<summary>How we scored, and how it compares with H3</summary>

- One video per prompt, seed 1, 640×352, 8 steps. VBench asks for five videos per prompt, so this is **not an official VBench score**. It only compares these two versions.
- The prompts are a fixed random draw from VBench: `--prompts benchmark`. None of them picked the experts.
- Five more VBench measures had 4 clips each, too few to say anything. The other five need extra software, and we did not run them.
- We also made 12 of the action prompts with [H3](https://wavespeed.ai/models/wavespeed-ai/minimax-h3/text-to-video), a video model by MiniMax that we used through a paid service. H3 has the sharper picture (73.5% against 65.4%) and smoother motion (99.2% against 98.6%). Ours scores higher on looks (67.4% against 62.3%) and more of its clips really move (9 of 12 against 5). H3 made larger videos with more frames per second, and 12 prompts are few, so this is not a ranking.
- We found no published VBench score for the original MAGI-2. The [KwaiMuse report](https://arxiv.org/abs/2612.19171) (table 5) used six VBench measures on the older MAGI-2 Preview: picture quality 73.7%, looks 55.0%, smooth motion 98.2%, subject stays the same 84.7%. Those were product videos made from reference pictures, so **the numbers cannot be compared with ours**.

</details>

## Compared with QTIP compression alone

These are one or two runs each, so take the times as a guide and not as exact numbers.

This is what removing 25% of the experts adds on top of [Alissonerdx's QTIP version](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI). Speed and memory were measured with the simple cut, which is almost the same size (87.6 GB). The changes were calculated before rounding.

| RTX 3070, 8 GB, 5 seconds of video, 6 steps | QTIP compressed | QTIP + our cut | Change |
| --- | ---: | ---: | ---: |
| Model size | 113.1 GB | 87.3 GB | **−23%** |
| Read from the SSD | 633 GB | 482 GB | **−24%** |
| Time, 640×352 (two runs each) | 336 s | 290 s | **−14%** |
| Time, 896×512 (one run each) | 627 s | 600 s | **−4%** |
| Peak card memory, 640×352 | 6.8 GB | 7.2 GB | +7% |

### The fisherman

[![A fisherman at sunrise](../assets/fisherman.webp)](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/blob/main/samples/8gb/fisherman.mp4)

<details>
<summary>How we made it</summary>

- **Left:** WaveSpeed, a paid service, 1080p, made smaller here. We do not know which weights it runs.
- **Right:** our 87 GB model, with our first cut, on an RTX 5060 with 8 GB, 896×512, 8 steps, 17.5 minutes.
- We gave ours the first frame of the left video, so both start the same. From there our model makes the video by itself.
- The left prompt also says "and gulls". We left those words out on the right, because our model drew large birds across the sky.
- We picked this one from several tries, so it shows the model at its best. The [24 tests](#24-new-prompts) are the fair ones.
- We have not run the 964 GB original ourselves.

</details>
