"""Acoustic model layer: audio in, per-frame phoneme log-probabilities out.

Everything downstream (alignment, scoring) only sees ``PhonemeRecognizer``:
a vocabulary, a blank id, a frame rate and an ``emissions`` method. A
quantised PyTorch or ONNX / Core ML export can be dropped in by implementing
the same four members.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import ACOUSTIC_MODEL, SAMPLE_RATE, setup_espeak


class PhonemeRecognizer(Protocol):
    vocab: dict[str, int]  # token -> id
    blank_id: int
    frame_rate: float  # emission frames per second

    def emissions(self, audio: np.ndarray) -> np.ndarray:
        """16 kHz mono float32 audio -> (frames, vocab) log-probabilities."""
        ...


class Wav2Vec2Espeak:
    """facebook/wav2vec2-xlsr-53-espeak-cv-ft on CPU via transformers."""

    def __init__(self, name: str = ACOUSTIC_MODEL):
        import os

        # The checkpoint is pytorch_model.bin only; without this, transformers asks the Hub
        # for a safetensors conversion in a background thread on every load.
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2PhonemeCTCTokenizer

        setup_espeak()  # the tokenizer initialises phonemizer
        self._torch = torch

        def load(cls):
            try:  # no network round-trips once the model is cached
                return cls.from_pretrained(name, local_files_only=True)
            except OSError:
                return cls.from_pretrained(name)

        self.features = load(Wav2Vec2FeatureExtractor)
        tok = load(Wav2Vec2PhonemeCTCTokenizer)
        self.model = load(Wav2Vec2ForCTC).eval()
        self.vocab = dict(tok.get_vocab())
        self.blank_id = tok.pad_token_id
        self.frame_rate = SAMPLE_RATE / 320  # conv stride of wav2vec2

    def emissions(self, audio: np.ndarray) -> np.ndarray:
        torch = self._torch
        x = self.features(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
        with torch.inference_mode():
            logits = self.model(x).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).numpy()


@lru_cache(maxsize=1)
def default_recognizer() -> PhonemeRecognizer:
    return Wav2Vec2Espeak()


def load_audio(path: str | Path) -> np.ndarray:
    """Any format librosa/ffmpeg can read -> 16 kHz mono float32."""
    import librosa

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)
