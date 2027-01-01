# LingBot-Video: 60 GB made 8 GB

[Back to the front page](../README.md)

[![A frozen river: 60 GB on the left, 8 GB on the right](../assets/river.webp)](https://huggingface.co/JonathanColetti/LingBot-Video-MoE-DMD-Small/blob/main/samples/river.mp4)

*Same prompt and seed. Left: the full [LingBot-Video MoE DMD](https://huggingface.co/robbyant/lingbot-video-moe-dmd-30b-a3b), 60 GB. Right: ours, with 25% of the experts removed and the rest in 2 bits. Both made on a large card. The video changes, because every version draws its own take.*

It makes videos **without sound**, 5 seconds at 832×480, and the licence (Apache 2.0) allows commercial use. In your `ComfyUI/custom_nodes` folder:

```bash
git clone --depth 1 https://github.com/JonathanColetti/Video-Model-Compressor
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
