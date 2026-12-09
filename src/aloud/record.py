"""Record a reading from the microphone and store it as a labelled take.

Each take is a folder under recordings/:

    recordings/20261209-213000_p01/
        audio.wav      16 kHz mono
        passage.txt    the text that was read
        meta.json      device, duration, level, date
        labels.json    your hand labels (edit this; set "labelled": true when done)
        report.json    the model's analysis at recording time
"""

from __future__ import annotations

import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE

VIRTUAL_HINTS = ("blackhole", "background music", "aggregate", "loopback", "soundflower", "zoom", "teams")


def input_devices() -> list[tuple[int, str]]:
    import sounddevice as sd

    return [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


def pick_device(spec: str | None = None) -> tuple[int, str]:
    """Device by index or name substring; by default the system input unless it
    is a virtual/loopback device, in which case the first real microphone."""
    import sounddevice as sd

    devices = input_devices()
    if spec is not None:
        if spec.isdigit():
            return next((i, n) for i, n in devices if i == int(spec))
        match = [(i, n) for i, n in devices if spec.lower() in n.lower()]
        if not match:
            raise ValueError(f"no input device matching {spec!r}; have: {[n for _, n in devices]}")
        return match[0]
    default = sd.query_devices(kind="input")
    name = default["name"]
    if not any(h in name.lower() for h in VIRTUAL_HINTS):
        return next(i for i, n in devices if n == name), name
    mics = [(i, n) for i, n in devices if "microphone" in n.lower() or "mic" in n.lower()]
    real = mics or [(i, n) for i, n in devices if not any(h in n.lower() for h in VIRTUAL_HINTS)]
    if not real:
        raise RuntimeError(f"default input {name!r} looks virtual and no microphone was found; use --device")
    return real[0]


def record(device: int, seconds: float | None = None, on_start=None) -> np.ndarray:
    """Record until Enter is pressed (or for `seconds`). Returns 16 kHz mono float32."""
    import librosa
    import sounddevice as sd

    sr = int(sd.query_devices(device)["default_samplerate"])
    chunks: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, t, status):  # noqa: ARG001
        chunks.put(indata[:, 0].copy())

    with sd.InputStream(device=device, channels=1, samplerate=sr, dtype="float32", callback=callback):
        if on_start:
            on_start()
        if seconds is None:
            stop = threading.Event()
            threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
            stop.wait()
        else:
            time.sleep(seconds)
    data = []
    while not chunks.empty():
        data.append(chunks.get())
    audio = np.concatenate(data) if data else np.zeros(0, dtype=np.float32)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def level_check(audio: np.ndarray) -> str | None:
    """A warning if the take looks unusable."""
    if len(audio) < SAMPLE_RATE // 2:
        return "recording is shorter than 0.5 s"
    peak = float(np.abs(audio).max())
    if peak < 1e-4:
        return ("recording is silent: on macOS, allow microphone access for your terminal/editor in "
                "System Settings → Privacy & Security → Microphone, or pick another --device")
    if peak < 0.02:
        return f"recording is very quiet (peak {peak:.3f}); move closer to the mic"
    if peak > 0.99:
        return "recording clipped; move back from the mic"
    return None


def save_take(root: Path, passage_path: Path, passage: str, audio: np.ndarray, device_name: str) -> Path:
    import soundfile as sf

    take = root / f"{datetime.now():%Y%m%d-%H%M%S}_{passage_path.stem}"
    take.mkdir(parents=True)
    sf.write(take / "audio.wav", audio, SAMPLE_RATE)
    (take / "passage.txt").write_text(passage, encoding="utf-8")
    (take / "meta.json").write_text(json.dumps({
        "passage_file": str(passage_path), "device": device_name, "duration": round(len(audio) / SAMPLE_RATE, 2),
        "peak": round(float(np.abs(audio).max()), 4), "recorded": datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    return take


def label_template(words, passage: str) -> dict:
    """One entry per spoken word. Mark what you actually heard yourself do."""
    return {
        "labelled": False,
        "how_to": "For each word: add sound error categories you made to sound_errors "
                  "(soft_hard_c, soft_hard_g, gli, gn, sc, geminate, z_voicing, vowel, other), "
                  "set stress_wrong to true if you stressed the wrong syllable, skip to true if "
                  "the word is unusable (cough, restart). Then set labelled to true.",
        "passage": passage,
        "words": [
            {"i": i, "token": w.token.text, "word": w.wp.text, "sound_errors": [], "stress_wrong": False, "skip": False}
            for i, w in enumerate(words)
        ],
        "notes": "",
    }
