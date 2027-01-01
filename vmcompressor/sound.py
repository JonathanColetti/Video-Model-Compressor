"""Does the sound survive the cut? CLAP compares the sound before and after, and Whisper checks the words that people say.
Needs `pip install "transformers>=4.56"`. CLAP is a 600 MB download, Whisper 1.6 GB and only for prompts with speech."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

CLAP, WHISPER = "laion/clap-htsat-unfused", "openai/whisper-large-v3-turbo"
SAYS = re.compile(r"\b(?:says?|said|asks?|answers?|replies|tells?|speaks?|calls?|shouts?|yells?|screams?|whispers?|sings?)\b[^\"“.]{0,40}[\"“](.+?)[\"”]", re.I | re.S)


def load(path: Path, rate: int) -> np.ndarray:
    """The sound as one channel. Empty if the video has none."""
    has = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)])
    if not has.strip():
        return np.zeros(0, np.float32)
    raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"])
    return np.frombuffer(raw, np.float32)


def loudness(x: np.ndarray) -> float:
    """In dB, 0 is the loudest possible. Silence is -100."""
    return max(-100.0, float(20 * np.log10(np.sqrt((x.astype(np.float64) ** 2).mean()) + 1e-12)))


def spoken(prompt: str) -> str:
    """The words that the prompt asks someone to say: text in quotes after says, asks, sings, ..."""
    return " ".join(SAYS.findall(prompt))


def wrong_words(wanted: list[str], heard: list[str]) -> int:
    """How many words are missing, extra or different."""
    row = list(range(len(heard) + 1))
    for i, w in enumerate(wanted, 1):
        last, row[0] = row[0], i
        for j, h in enumerate(heard, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (w != h))
    return row[-1]


class Sound:
    def __init__(self) -> None:
        import torch
        from transformers import AutoProcessor, ClapModel

        self.torch, self.device, self.whisper = torch, "cuda" if torch.cuda.is_available() else "cpu", None
        self.clap, self.listen = ClapModel.from_pretrained(CLAP).to(self.device).eval(), AutoProcessor.from_pretrained(CLAP).feature_extractor

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Of two sounds with 48000 samples per second."""
        inputs = self.listen([a, b], sampling_rate=48000, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.clap.get_audio_features(**inputs)
        x, y = self.torch.nn.functional.normalize(getattr(out, "pooler_output", out).float(), dim=-1)
        return float(x @ y)

    def errors(self, heard: np.ndarray, wanted: str) -> tuple[int, int]:
        """(wrong words, words that were asked for) in a sound with 16000 samples per second."""
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        if self.whisper is None:
            self.whisper = WhisperForConditionalGeneration.from_pretrained(WHISPER, dtype=self.torch.float16 if self.device == "cuda" else self.torch.float32).to(self.device).eval(), AutoProcessor.from_pretrained(WHISPER)
        model, processor = self.whisper
        inputs = processor(heard, sampling_rate=16000, return_tensors="pt").to(self.device, model.dtype)
        with self.torch.inference_mode():
            ids = model.generate(**inputs, task="transcribe")
        text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        want, got = (processor.tokenizer.normalize(t).split() for t in (wanted, text))  # "fifty-six" and "56" are the same
        return wrong_words(want, got), len(want)

    def __call__(self, full: Path, cut: Path, prompt: str) -> tuple[dict[str, str], list[str]]:
        """Columns for the table, and what to listen to."""
        a, b = load(full, 16000), load(cut, 16000)
        if not a.size or not b.size:
            return {"Same sound (CLAP)": "no sound"}, ["sound is missing"] if a.size else []
        same, la, lb, words = self.similarity(load(full, 48000), load(cut, 48000)), loudness(a), loudness(b), spoken(prompt)
        # 24 good MAGI-2 pairs had 0.90 or more, and sounds of different prompts 0.57 on average
        notes = ["other sound"] * (same < 0.85) + ["loudness"] * (abs(la - lb) > 6)
        columns = {"Same sound (CLAP)": f"{same:.2f}", "Loudness": f"{la:.0f} → {lb:.0f} dB", "Wrong words": "-"}
        if words:
            (ea, n), (eb, _) = self.errors(a, words), self.errors(b, words)
            columns["Wrong words"] = f"{ea} → {eb} of {n}"
            notes += ["speech"] * (eb > ea)
        return columns, notes
