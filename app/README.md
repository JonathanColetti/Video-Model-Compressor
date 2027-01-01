# The app

A window for Video Model Compressor, for Windows and Linux. It installs the tool, asks what should stay good, makes the model smaller and shows the videos before and after.

![The Compare page: where the smaller model could get worse, and a video before and after](assets/compare.webp)

**Status: new.** We tested every button on Linux, with the real tool and a small pretend model. We have not yet made a whole real model with it, and the Windows version is built but not tried on a Windows PC. Please tell us what goes wrong.

## Start

Download it from the newest successful [App run](https://github.com/JonathanColetti/Video-Model-Compressor/actions/workflows/app.yml) (you need to be logged in to GitHub), or build it with [Rust](https://rustup.rs):

```bash
cd app
cargo run --release
```

You also need an NVIDIA card, [Python 3.10 or newer](https://www.python.org/downloads/) and FFmpeg. The app tells you if something is missing. "Install the tool" puts its own Python environment in your user folder and changes nothing else.

For the model you choose one folder, for example your ComfyUI folder. The app shows what is there and downloads the rest: up to 135 GB for MAGI-2, 70 GB for LingBot-Video.

## Good to know

- Everything is in the project folder that you choose, in the same form as the command line uses. You can switch between the two.
- You can stop at any time, close the app, and go on later.
- It works with the keyboard alone and with screen readers, has a light and a dark look, and can make its text twice as large.

## For developers

The app starts the Python tool and reads what it prints and writes, so there is no second version of the method here. `src/python.rs` holds all commands, `src/store.rs` reads the project folder, `src/pages.rs` draws the five pages.

```bash
cargo test
VMC_PICTURES=/tmp cargo test --test window pictures   # draws every page to PNG files
```

The font is [Inter](https://rsms.me/inter/) ([license](assets/Inter-LICENSE.txt)).
