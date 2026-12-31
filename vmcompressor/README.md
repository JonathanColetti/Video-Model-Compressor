# Video Model Compressor

Find out which experts of a mixture-of-experts video model can go, and **what breaks without them**.

> **Early version.** It writes a smaller MAGI-2: 113 GB (QTIP compressed) → 87 GB with `drop=0.25`, 14% faster at 640×352 and 4% faster at 896×512 on an 8 GB RTX 3070. On 24 unseen prompts, 23 still look good to us.

## Install

```bash
pip install -e ".[search]"      # from the root of this repo; ffmpeg has to be installed
```

## Python

```python
from vmcompressor import Project

project = Project.create("work", model="magi2", nodes_dir="MAGI-2-ComfyUI", models_dir="models")
project.record()                      # make 63 videos, record which experts they use
project.cut("lite25", drop=0.25)      # remove the least used quarter

print(project.map("lite25"))          # the risk for each type of video
project.preview("lite25")             # the test videos without those experts
print(project.score("lite25"))        # benchmark: full model against the cut
project.export("lite25", "models/diffusion_models/lite25")   # write the smaller model
```

## Command line

```bash
vmcompressor record  work --model magi2 --set nodes_dir=MAGI-2-ComfyUI --set models_dir=models
vmcompressor cut     work --name lite25 --drop 0.25
vmcompressor map     work --name lite25
vmcompressor preview work --name lite25
vmcompressor score   work --name lite25
vmcompressor export  work --name lite25 --out models/diffusion_models/lite25
```

Stopped halfway? Run the same command again.

## The smaller model

`export` copies the checkpoint and leaves out the removed experts. The other weights are copied byte for byte, nothing is quantized again, and the original is only read. For MAGI-2 it needs a QTIP checkpoint and room for the new one: about 88 GB for `drop=0.25` with QTIP-1.5-Mix. An export that was stopped goes on where it was.

Use the result like the original:

```python
Project.create("work_lite", model="magi2", checkpoint="models/diffusion_models/lite25", nodes_dir="MAGI-2-ComfyUI", models_dir="models")
```

### In ComfyUI

```bash
python setup_magi2_lite.py
```

This installs everything for the ready-made 25% version, see the [main guide](../README.md). It adds the node **MAGI-2 · Load Smaller Model**, which also loads the full models and your own exports.

### Is it the same?

On the first 4 layers of the real model, the smaller file gives exactly the same output as hiding the same experts.

## Search for a better cut

```python
project.search("best25", drop=0.25)
```

It tries how the cut is spread over the layers (a free curve through 6 points) and how much sound and text count, and keeps what changes the model's output least. The full model and every candidate get the same input, so a candidate costs a few steps and not a whole video. For MAGI-2, 60 trials of an earlier, simpler version of this search changed the output 27% less than the plain cut on 24 unseen prompts. The plain cut is always trial 0 and every trial is saved. The automatic search is inspired by [Heretic](https://github.com/p-e-w/heretic); no code is taken from it.

| Option | Default | What it does |
| --- | --- | --- |
| `trials` | 100 | How many cuts to try. If it stops, run the same command again and it goes on. A higher number adds trials |
| `prompts` | one of every type | Prompts that every trial is measured on. With fewer, the search cannot see damage to the types it leaves out, and it says which |
| `final_prompts` | one of every type | Other prompts. The 7 best trials and the plain cut are measured again on these, and that decides. With many trials, some win by luck |
| `algorithm` | `tpe` | `tpe` learns from every trial, `cmaes` moves a whole group of trials (for hundreds of trials), `random` is the baseline to beat |

Twice the prompts take twice the time, unless you have more cards.

## Several graphics cards

```bash
vmcompressor record work --model magi2 ... --gpus 4
vmcompressor search work --name best25 --drop 0.25 --gpus 4
```

`record`, `preview` and `search` give every card its own video or prompt. This makes them faster, and does not make one model fit on two cards. Each card has its own copy of the model, so `ram_cache_gb` counts once per card. More cards than `--prompts` do not help `search`.

## Your own prompts

```python
Project.create("work", model="magi2", prompts="my_prompts.json", ...)
```

```json
{"prompts": [
  {"name": "cat_1", "type": "animals", "use": "choose", "text": "A tabby cat jumps onto a sofa."},
  {"name": "cat_2", "type": "animals", "use": "test",   "text": "A black cat sleeps in the sun."}
]}
```

`choose` prompts pick the experts. **Add the kinds of video you care about, each with its own `type`:** the tool removes what your prompts do not use, and the search measures one prompt of every type. `test` prompts only measure the damage, so it is never measured on a prompt that was used to pick.

| Built in | What it is |
| --- | --- |
| `standard` (default) | `vbench`, `cars`, `motion` and 12 spoken sentences together: 86 prompts, calm and moving scenes |
| `vbench` | 56 prompts drawn at random from [VBench](https://github.com/Vchitect/VBench) (Apache 2.0), 7 from each of 8 categories. `prompts/make_vbench.py` repeats the draw |
| `cars` | 7 prompts with street cars that we wrote, 4 to choose and 3 to test. The random draw from VBench has few cars, and a cut chosen without any broke them |
| `motion` | 11 prompts with fast movement that we wrote, 8 to choose and 3 to test: sport, animals, dance, crowds, a fast camera. VBench's categories are mostly calm scenes |
| `benchmark` | 84 of the 946 VBench prompts, a fixed random draw. 48 have movement, the others cover VBench's other types. Only to test |
| `vbench_full` | All 946 VBench prompts. Only to test, and it takes days on one card |
| `stress` | 56 hard cases that we wrote: speech, singing, hands, crowds, signs. Report them apart from VBench |
| `speech` | 72 random sentences, 40 of them to test, from the 720 [Harvard sentences](https://www.cs.columbia.edu/~hgs/audio/harvard.html), the standard list for speech tests. Said by 10 different people. For `score --sound` |

This is a sample of VBench prompts, **not a VBench score**.

## Benchmarks

| Number | In the tool |
| --- | --- |
| Time, card memory, disk reads | yes |
| Lost router weight per type of video | yes, `map` |
| Brightness, detail, motion, colour patterns | yes, `score` |
| CLIP: matches the prompt, steady scene | `score --clip` |
| Sound: same as before, loudness, wrong words | `score --sound` |
| VBench's own scores, before and after the cut | `score --vbench`, see below |
| FVD | no: unreliable with a few dozen videos |

```bash
pip install -e ".[sound]"
vmcompressor score work --name lite25 --sound
```

`--sound` compares the sound before and after the cut (CLAP, 1.00 is the same) and its loudness. If the prompt asks someone to say something in quotes, Whisper writes down what it hears and the tool counts the wrong words. VBench prompts have no speech, so use `--prompts speech` for that.

### VBench scores

`--vbench` runs [VBench](https://github.com/Vchitect/VBench)'s own code on your videos, before and after the cut. It makes one video per prompt, not VBench's five. That is enough to compare the two, but it is **not an official VBench score**.

```bash
vmcompressor record bench --model magi2 --set nodes_dir=MAGI-2-ComfyUI --set models_dir=models --prompts benchmark
vmcompressor preview bench --name lite25
vmcompressor score bench --name lite25 --vbench
```

- Use the same `--set` values as in your other project. Copy your cut from its `cuts` folder into `bench/cuts` first.
- `benchmark` is 84 prompts. `vbench_full` is all 946 and takes days on one card.
- VBench needs old packages, so give the last command its own environment: Python 3.10, `torch==2.7.1`, `numpy<2`, `transformers==4.44.2`, `timm==1.0.12`, `setuptools<70`, and VBench's folder on the Python path.
- Five of its measures (objects, colours, positions, places) also need `detectron2` or `fairscale`. They are skipped without them. We have not run those five.

Use `map` to see which kinds of video are at risk, not to choose between two cuts. Our best MAGI-2 cut looks worse in `map`, but changes the output less on all 24 test prompts.

No number replaces looking and listening. None of these finds a person who vanishes.

## Add a model

Write one class and list it in `models/__init__.py`. `models/magi2.py` is a real one, and `tests/toy.py` is the shortest one that works. For a ComfyUI node, do the same in `comfyui/`: `base.py` has the shared part.

```python
from vmcompressor.models.base import Model

class MyModel(Model):
    kinds = ("video",)                 # kinds of token that are counted apart
    active = 8                         # experts per token
    options = {"model_dir": None}      # None: the user has to give it

    def generate(self, prompt, seed, steps, path, keep):
        """Make a video with only the experts in `keep`. Return (measurements, usage)."""

    def drift(self, prompt, seed, steps, at, keeps):
        """Only for `search`: how far the output moves for each cut."""
```

`usage` and `keep` have the shape `[layer, kind, head, expert]` and `[layer, head, expert]`.

## Credit

MAGI-2 is by Sand.ai. The compressed models, the low-memory code and the ComfyUI nodes that the `magi2` plug-in uses are by [Alissonerdx](https://github.com/alisson-anjos/MAGI-2-ComfyUI). Pruning experts by use is a known idea for text models, see REAP by Cerebras.
