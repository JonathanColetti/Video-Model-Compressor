# How it works

[Back to the front page](../README.md)

MAGI-2 has 147,456 experts, in groups of 256. For each small piece of the video, 8 per group do the work. They are not used equally. We remove 25% of the experts, but they do only about 9% of the picture work. That work is not lost, because the experts that stay take it over.

![Record how much each expert is used, rank them, remove 25%, check on new prompts, and export the smaller model](../blog/images/architecture.svg)

1. **Record.** The model makes videos from standard [VBench](https://github.com/Vchitect/VBench) prompts: people, animals, food, cities and more, plus street cars, fast movement and spoken sentences. The tool records how much every expert is used.
2. **Rank.** Every expert gets a score for how much it is used. Video, sound and text are measured separately and the highest one counts, so an expert that matters for sound is not thrown out because the picture hardly needs it.
3. **Remove.** 25% of the experts go: 36,880. An automatic search decides how many to take from each layer.
4. **Check.** It makes videos from new prompts, before and after, and lists which kinds of video are most at risk.

The automatic search is inspired by [Heretic](https://github.com/p-e-w/heretic). It tries many ways to spread the cut and keeps the one that changes the model's output least. For MAGI-2 it takes most from the middle and the last layers, and least from the layers in between:

![From 7% to 43% of the experts go, depending on the layer](../blog/images/cut_per_layer_2.svg)

Removing experts by how much they are used is a known idea for text models, for example [REAP](https://arxiv.org/abs/2510.13999). This tool brings it to video with sound, and shows what breaks.

This is one real group, from our first cut. The brighter an expert, the more it is used:

![193 of 256 experts stay. The 63 least used are removed.](../blog/images/expert_group.svg)

## Where the saving comes from

| | Original MAGI-2 | This version |
| --- | ---: | ---: |
| Size | 964 GB | **87 GB (91% smaller)** |
| What it needs | 8 cards with about 240 GB each, says Sand.ai | **one 8 GB card** |

Most of that saving comes from QTIP, a compression method that stores each number of the model in about 2 bits instead of 16. [Alissonerdx's QTIP version](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) is 113 GB. We then removed 25% of the experts. That makes the file smaller and the video a bit faster. It does not lower the card memory: fitting on 8 GB comes from Alissonerdx's low-memory code.

**QTIP is not part of this tool yet.** We are working on it, and it may become an optional step before the experts are removed.

## Choose what it protects

**You pick the prompts, and the tool protects the experts they need.** Start from the built-in mix and add the kinds of video you care about.

An example: our first MAGI-2 cut made speech worse. We added spoken sentences to the search, and wrong words fell from 59 to 29 out of 321, at the same size. With all experts it is 21.

Keep the general mix and add yours to it. A cut chosen with only one kind of video [did not do better](../blog/pruning-magi2.md#cuts-for-one-kind-of-video). How to do it: [your own prompts](../vmcompressor/README.md#your-own-prompts).
