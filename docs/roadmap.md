# Roadmap

[Back to the front page](../README.md)

**We are not taking larger contributions until v1 is finished.** Small fixes, such as typos and bugs, are welcome. So are issues and ideas. After v1 we will open the bigger items below to everyone.

**Compression**
- [ ] QTIP compression as an optional step (in progress). Today the tool starts from a model that is already compressed
- [ ] A choice of bits: 1.5, 2, 3 and 4
- [ ] Mixed bits: more for the experts that work most, fewer for the rest
- [ ] Test the cut on the QTIP 2-bit version of MAGI-2
- [ ] Support other formats, such as W4A8 (4-bit)

**Better cuts**
- [x] A longer automatic search: 192 tries, [less change than the simple cut](results.md)
- [ ] Find the cause of the rainbow and tile patterns. [First lead](../blog/pruning-magi2.md#the-rainbow): the tiles need strong compression and the turbo LoRA together. Next: more seeds
- [x] Search with a free curve over the layers, more prompts and three algorithms (TPE, CMA-ES, random)
- [ ] Run it on MAGI-2 with hundreds of tries, and compare the algorithms
- [x] Better speech: spoken sentences help to choose the experts, and [half as many words are wrong](results.md)
- [ ] Measure every layer by itself, then share out the cut

**Tests**
- [x] Speech on 40 random sentences instead of 10
- [x] Sound and speech checks inside the tool: `vmcompressor score --sound`
- [ ] Speech checks for languages without spaces between words, such as Chinese
- [ ] The Windows installer on a real PC

**Models**
- [x] [An app](../app/README.md) for Windows and Linux, written in Rust
- [ ] A whole real model made with the app, and the app on a real Windows PC
- [x] LingBot-Video as the second MoE model: [60 GB made 8 GB](lingbot.md)
- [ ] LingBot-Video from a first picture
- [ ] More models. [One class is enough to start](../vmcompressor/README.md#add-a-model)

To run the tests you do not need a graphics card: `pip install -e ".[test]"`, then `pytest tests`.
