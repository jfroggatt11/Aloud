"""Reference reading of a passage: Piper, with Aloud's expected pronunciation.

The passage is read clause by clause, with Piper's own punctuation phonemes
(so a sentence falls at a full stop and a question rises) and real pauses
between clauses and sentences. Every word is passed as Aloud's expected
phonemes, so the stress is the one Aloud checks for, not Piper's guess.

A Piper voice patched to output per-phoneme durations gives exact word
boundaries in the reference, so a word can be played *in context* (cut from
the sentence) as well as on its own.

For a flagged word, Piper also says the word *as Aloud heard it* (the wrong
sound swapped in, the stress where you put it), so you can compare the two.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace

import numpy as np

from .phones import Pron, espeak_string, parse_ipa

log = logging.getLogger(__name__)

SENTENCE_END = re.compile(r"[.!?;:]")
PAUSE_CLAUSE = 0.18  # s of silence after a comma
PAUSE_SENTENCE = 0.5  # after a full stop


@dataclass
class Reference:
    sr: int
    audio: np.ndarray  # the whole passage
    word_spans: list[tuple[float, float] | None]  # per Analysis word, seconds in `audio`
    sentences: list[list[int]]  # Analysis word indices per sentence
    sentence_spans: list[tuple[float, float]] = field(default_factory=list)
    isolated: dict[str, np.ndarray] = field(default_factory=dict)  # espeak string -> the word said on its own
    heard: dict[int, str] = field(default_factory=dict)  # word index -> key in `isolated` of the word as heard
    voice: str = "paola"
    length_scale: float = 1.1


def clauses(res) -> list[tuple[list[int], str]]:
    """Analysis words grouped into clauses, each with the punctuation that ends it."""
    by_token: dict[int, list[int]] = {}
    for i, w in enumerate(res.words):
        by_token.setdefault(w.token.index, []).append(i)
    out: list[tuple[list[int], str]] = []
    cur: list[int] = []
    toks = res.tokens
    for n, t in enumerate(toks):
        cur += by_token.get(t.index, [])
        gap = res.text[t.end : toks[n + 1].start] if n + 1 < len(toks) else res.text[t.end :]
        m = re.search(r"[.!?;:,]", gap)
        if (m or n + 1 == len(toks)) and cur:
            p = m.group(0) if m else "."
            out.append((cur, p))
            cur = []
    return out


def sentences(res) -> list[list[int]]:
    """Analysis word indices per sentence (split at . ! ? ; :)."""
    out: list[list[int]] = [[]]
    for ids, p in clauses(res):
        out[-1] += ids
        if SENTENCE_END.match(p):
            out.append([])
    return [s for s in out if s]


def _say(voice, phonemes: str, length_scale: float):
    from piper_tts import SynthesisConfig

    # No sampling noise: the reference (and the stress cross-check on it) is the same every run.
    cfg = SynthesisConfig(length_scale=length_scale, noise_scale=0.0, noise_w_scale=0.0)
    chunks = list(voice.synthesize(f"[[ {phonemes} ]]", syn_config=cfg, include_alignments=True))
    audio = np.concatenate([c.audio_float_array for c in chunks]) if chunks else np.zeros(0, np.float32)
    align = [(a.phoneme, int(a.num_samples)) for c in chunks for a in (c.phoneme_alignments or [])]
    return audio, chunks[0].sample_rate if chunks else 22050, align


def _word_spans(align: list[tuple[str, int]], n_words: int, sr: int) -> list[tuple[float, float]] | None:
    """Word boundaries from per-phoneme sample counts; words are separated by ' '."""
    spans: list[tuple[float, float]] = []
    pos = 0
    cur: list[int] | None = None
    for ph, n in align:
        if ph in ("^", "$") or ph in ".,?!;:":
            if cur:
                spans.append((cur[0] / sr, cur[1] / sr))
                cur = None
        elif ph == " ":
            if cur:
                spans.append((cur[0] / sr, cur[1] / sr))
                cur = None
        else:
            cur = [pos, pos + n] if cur is None else [cur[0], pos + n]
        pos += n
    if cur:
        spans.append((cur[0] / sr, cur[1] / sr))
    return spans if len(spans) == n_words else None


def build_reference(res, voice_name: str = "paola", length_scale: float = 1.1, isolated: bool = True) -> Reference | None:
    from .tts import PIPER_VOICES, piper_aligned, synthesize_array

    name = PIPER_VOICES.get(voice_name)
    voice = piper_aligned(name) if name else None
    if voice is None:
        return None
    parts: list[np.ndarray] = []
    word_spans: list[tuple[float, float] | None] = [None] * len(res.words)
    t = 0.0
    sr = voice.config.sample_rate
    for ids, p in clauses(res):
        phon = " ".join(espeak_string(res.words[i].wp.pron) for i in ids)
        punct = p if p in ".,?!" else ("." if SENTENCE_END.match(p) else ",")
        try:
            audio, sr, align = _say(voice, f"{phon} {punct}", length_scale)
        except Exception as e:  # noqa: BLE001
            log.warning("Reference failed for a clause: %s", e)
            continue
        spans = _word_spans(align, len(ids), sr)
        if spans:
            for i, (a, b) in zip(ids, spans):
                word_spans[i] = (t + a, t + b)
        pause = PAUSE_SENTENCE if SENTENCE_END.match(p) else PAUSE_CLAUSE
        parts += [audio, np.zeros(int(pause * sr), np.float32)]
        t += len(audio) / sr + pause
    full = np.concatenate(parts) if parts else np.zeros(0, np.float32)

    sents = sentences(res)
    sent_spans = []
    for ids in sents:
        got = [word_spans[i] for i in ids if word_spans[i]]
        sent_spans.append((max(0.0, got[0][0] - 0.1), got[-1][1] + 0.15) if got else (0.0, 0.0))

    words_alone: dict[str, np.ndarray] = {}
    for w in res.words if isolated else []:
        key = espeak_string(w.wp.pron)
        if key not in words_alone:
            try:  # a final "." gives the word a natural ending instead of a clipped one
                audio, _sr = synthesize_array(f"[[ {key} . ]]", voice=voice_name, length_scale=length_scale,
                                             deterministic=True)
                words_alone[key] = audio
            except Exception as e:  # noqa: BLE001
                log.warning("No isolated reference for %s: %s", w.wp.text, e)
    return Reference(sr, full, word_spans, sents, sent_spans, words_alone, voice=voice_name, length_scale=length_scale)


def heard_pron(pron: Pron, phone_scores, stress=None) -> Pron | None:
    """The word as Aloud heard it: each sound flagged as an error replaced by what was heard, and the
    stress moved to the syllable that stood out if the stress was flagged. None if nothing changes."""
    phones, changed = [], False
    for ph, ps in zip(pron.phones, phone_scores):
        h = ps.heard_as
        if ps.severity != "error" or not h:
            phones.append(ph)
            continue
        if h == "∅":  # left out
            changed = True
            continue
        if ps.category == "geminate":  # held too short: a single consonant
            phones.append(replace(ph, long=False, long_style=""))
            changed = True
            continue
        try:
            new = parse_ipa(h).phones
        except Exception:  # noqa: BLE001 - a label Aloud can't spell for Piper: leave the sound as it was
            new = []
        if not new:
            phones.append(ph)
            continue
        new = [replace(p, stress=0, long=False, long_style="") for p in new]
        keep_long = ph.long and len(new) == 1 and new[0].is_vowel == ph.is_vowel  # "tt" heard as "s": "ss"
        new[0] = replace(new[0], stress=ph.stress, long=keep_long, long_style=ph.long_style if keep_long else "")
        phones += new
        changed = True
    out = Pron([replace(p) for p in phones])  # copies: the stress move below must not touch `pron`
    if (stress is not None and stress.verdict in ("wrong", "listen") and stress.heard is not None
            and stress.heard not in stress.expected and stress.heard <= len(out.nuclei())):
        out.set_stress_from_end(stress.heard)
        changed = True
    return out if changed and out.phones else None


def add_heard(res, scores, ref: Reference) -> None:
    """Synthesize every flagged word as Aloud heard it, into `ref.isolated` / `ref.heard`."""
    from .tts import synthesize_array

    for wi, (w, ws) in enumerate(zip(res.words, scores)):
        hp = heard_pron(w.wp.pron, ws.phones, ws.stress)
        if hp is None:
            continue
        key = espeak_string(hp)
        if key == espeak_string(w.wp.pron):
            continue
        if key not in ref.isolated:
            try:
                audio, _sr = synthesize_array(f"[[ {key} . ]]", voice=ref.voice, length_scale=ref.length_scale,
                                             deterministic=True)
            except Exception as e:  # noqa: BLE001
                log.warning("Can't say %s as heard (%s): %s", w.wp.text, key, e)
                continue
            ref.isolated[key] = audio
        ref.heard[wi] = key


def reference_stress(res, ref: Reference):
    """Run the stress check on the reference reading, word for word like `res`."""
    import librosa

    from .acoustic import default_recognizer
    from .pipeline import analyse
    from .score_stress import score_stress

    audio = librosa.resample(ref.audio, orig_sr=ref.sr, target_sr=16000)
    rres = analyse(res.text, audio, default_recognizer(), variants=res.variant_choice)
    if [w.wp.text for w in rres.words] != [w.wp.text for w in res.words]:
        log.warning("Reference words don't match the reading; stress not cross-checked")
        return None
    return score_stress(rres)
