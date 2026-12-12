"""Local speech synthesis: Piper voices, with espeak-ng as a fallback/extra voice.

Voices: "paola" (Piper it_IT-paola-medium, default), "riccardo" (Piper
it_IT-riccardo-x_low), "espeak" (espeak-ng's own Italian voice).
Piper accepts raw IPA phonemes embedded as ``[[ ... ]]``; espeak-ng does not
(it has its own phoneme notation), so phoneme-level input is Piper-only.
"""

from __future__ import annotations

import logging
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

from .config import PIPER_DIR, PIPER_VOICE

log = logging.getLogger(__name__)

PIPER_VOICES = {"paola": PIPER_VOICE, "riccardo": "it_IT-riccardo-x_low"}
VOICES = (*PIPER_VOICES, "espeak")


def ensure_voice(name: str = PIPER_VOICE) -> Path:
    model = PIPER_DIR / f"{name}.onnx"
    if not model.exists():
        from piper_tts.download_voices import download_voice

        PIPER_DIR.mkdir(parents=True, exist_ok=True)
        download_voice(name, PIPER_DIR)
    return model


@lru_cache(maxsize=4)
def _piper(name: str):
    from piper_tts import PiperVoice

    return PiperVoice.load(str(ensure_voice(name)))


def _espeak(text: str, out: Path, speed: int = 150) -> None:
    if "[[" in text:
        raise ValueError("raw phoneme input is Piper-only")
    subprocess.run(["espeak-ng", "-v", "it", "-s", str(speed), "-w", str(out), text], check=True)


@lru_cache(maxsize=4)
def piper_aligned(name: str = PIPER_VOICE):
    """The Piper voice patched to also output per-phoneme durations (made once, cached).

    Returns None if the patch can't be made (then callers fall back to plain synthesis).
    """
    from piper_tts import PiperVoice

    out = PIPER_DIR / "aligned" / f"{name}.onnx"
    if not out.exists():
        try:
            import shutil

            import onnx
            from piper_tts.patch_voice_with_alignment import add_alignment_output

            src = ensure_voice(name)
            model = onnx.load(str(src))
            add_alignment_output(model)
            out.parent.mkdir(parents=True, exist_ok=True)
            onnx.save(model, str(out))
            shutil.copy(src.with_suffix(".onnx.json"), out.with_suffix(".onnx.json"))
        except Exception as e:  # noqa: BLE001
            log.warning("Could not add alignment output to %s: %s", name, e)
            return None
    return PiperVoice.load(str(out))


def synthesize_array(text: str, voice: str = "paola", length_scale: float = 1.0, deterministic: bool = False):
    """Synthesize in memory with a Piper voice: (float32 samples, sample rate).

    `deterministic` turns off Piper's sampling noise, so the same text always gives the same audio.
    """
    import numpy as np
    from piper_tts import SynthesisConfig

    v = _piper(PIPER_VOICES[voice])
    cfg = SynthesisConfig(length_scale=length_scale)
    if deterministic:
        cfg = SynthesisConfig(length_scale=length_scale, noise_scale=0.0, noise_w_scale=0.0)
    chunks = [c.audio_float_array for c in v.synthesize(text, syn_config=cfg)]
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return audio, v.config.sample_rate


def synthesize(text: str, out: str | Path, voice: str = "paola", length_scale: float = 1.0) -> Path:
    """Write a wav of `text`. Raw phonemes may be embedded as [[ ... ]] (Piper voices)."""
    out = Path(out)
    if voice == "espeak":
        _espeak(text, out, int(150 / length_scale))
        return out
    try:
        from piper_tts import SynthesisConfig

        with wave.open(str(out), "wb") as wf:
            _piper(PIPER_VOICES[voice]).synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=length_scale))
    except Exception as e:  # noqa: BLE001 - any Piper failure: fall back
        if "[[" in text:
            raise
        log.warning("Piper failed (%s); using espeak-ng", e)
        _espeak(text, out)
    return out
