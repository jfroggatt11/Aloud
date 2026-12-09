"""Local reference speech with Piper (falls back to espeak-ng)."""

from __future__ import annotations

import logging
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

from .config import PIPER_DIR, PIPER_VOICE

log = logging.getLogger(__name__)


def ensure_voice(name: str = PIPER_VOICE) -> Path:
    model = PIPER_DIR / f"{name}.onnx"
    if not model.exists():
        from piper_tts.download_voices import download_voice

        PIPER_DIR.mkdir(parents=True, exist_ok=True)
        download_voice(name, PIPER_DIR)
    return model


@lru_cache(maxsize=2)
def _voice(name: str = PIPER_VOICE):
    from piper_tts import PiperVoice

    return PiperVoice.load(str(ensure_voice(name)))


def synthesize(text: str, out: str | Path, length_scale: float = 1.0) -> Path:
    """Write a wav of `text`. Raw phonemes may be embedded as [[ ... ]]."""
    out = Path(out)
    try:
        from piper_tts import SynthesisConfig

        with wave.open(str(out), "wb") as wf:
            _voice().synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=length_scale))
    except Exception as e:  # noqa: BLE001 - any Piper failure: fall back
        log.warning("Piper failed (%s); using espeak-ng", e)
        subprocess.run(["espeak-ng", "-v", "it", "-w", str(out), text], check=True)
    return out
