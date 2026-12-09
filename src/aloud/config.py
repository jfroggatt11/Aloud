"""Paths and environment setup shared by all modules."""

from __future__ import annotations

import os
import platform
from pathlib import Path

CACHE_DIR = Path(os.environ.get("ALOUD_CACHE", Path.home() / ".cache" / "aloud"))
PIPER_DIR = CACHE_DIR / "piper"
KAIKKI_PATH = CACHE_DIR / "kaikki" / "it.jsonl.gz"
KAIKKI_URL = "https://kaikki.org/dictionary/Italian/kaikki.org-dictionary-Italian.jsonl.gz"
LEXICON_PATH = CACHE_DIR / "lexicon_it.json.gz"

ACOUSTIC_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
PIPER_VOICE = "it_IT-paola-medium"
SAMPLE_RATE = 16_000


def setup_espeak() -> None:
    """phonemizer cannot find Homebrew's libespeak-ng on macOS without help."""
    if "PHONEMIZER_ESPEAK_LIBRARY" in os.environ:
        return
    if platform.system() == "Darwin":
        for cand in ("/opt/homebrew/lib/libespeak-ng.dylib", "/usr/local/lib/libespeak-ng.dylib"):
            if Path(cand).exists():
                os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = cand
                return
