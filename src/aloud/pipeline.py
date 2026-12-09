"""Glue: text + audio -> aligned words with expected and recognised phonemes."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np

from .config import SAMPLE_RATE
from .acoustic import PhonemeRecognizer, default_recognizer, load_audio
from .align import Alignment, Decoded, TokenMap, build_token_map, forced_align, greedy_decode
from .g2p import WordPhon, g2p
from .normalize import Token, normalize

log = logging.getLogger(__name__)


@dataclass
class WordResult:
    wp: WordPhon
    token: Token
    start: float  # seconds
    end: float
    expected_tokens: list[str]
    recognized: list[Decoded]
    phone_spans: list[tuple[int, float, float]]  # (phone index, start s, end s)


@dataclass
class Analysis:
    tokens: list[Token]
    words: list[WordResult]
    substitutions: dict[str, str]
    variant_choice: dict[int, int] = field(default_factory=dict)  # token index -> variant used
    duration: float = 0.0
    # Kept for scoring:
    logp: np.ndarray | None = None
    token_map: TokenMap | None = None
    alignment: Alignment | None = None
    decoded: list[Decoded] = field(default_factory=list)
    audio: np.ndarray | None = None
    text: str = ""


def _sentences(text: str, tokens: list[Token]) -> list[list[Token]]:
    groups: list[list[Token]] = [[]]
    for i, t in enumerate(tokens):
        if i and re.search(r"[.!?;:]", text[tokens[i - 1].end : t.start]) and groups[-1]:
            groups.append([])
        groups[-1].append(t)
    return [g for g in groups if g]


def _flatten(by_token: dict[int, list[WordPhon]]) -> list[WordPhon]:
    return [w for ti in sorted(by_token) for w in by_token[ti]]


def _align(words: list[WordPhon], logp: np.ndarray, rec: PhonemeRecognizer) -> tuple[TokenMap, Alignment]:
    tm = build_token_map([w.pron for w in words], rec.vocab)
    return tm, forced_align(logp, tm.ids, rec.blank_id)


def analyse(text: str, audio: np.ndarray | str, rec: PhonemeRecognizer | None = None) -> Analysis:
    rec = rec or default_recognizer()
    if not isinstance(audio, np.ndarray):
        audio = load_audio(audio)
    tokens = normalize(text)
    if not tokens:
        raise ValueError("no words found in the passage")

    sentences = [[(w, t.index, t.kind) for t in s for w in t.words] for s in _sentences(text, tokens)]
    by_token: dict[int, list[WordPhon]] = {}
    for wp in g2p(sentences):
        by_token.setdefault(wp.token_index, []).append(wp)

    logp = rec.emissions(audio)
    fps = rec.frame_rate

    # Numbers: keep whichever accepted reading fits the audio best.
    choice: dict[int, int] = {}
    for t in tokens:
        if len(t.variants) < 2:
            continue
        best_k, best_score, best_words = 0, _align(_flatten(by_token), logp, rec)[1].score, by_token[t.index]
        for k, variant in enumerate(t.variants[1:], start=1):
            alt = g2p([[(w, t.index, t.kind) for w in variant]])
            trial = {**by_token, t.index: alt}
            try:
                score = _align(_flatten(trial), logp, rec)[1].score
            except ValueError:
                continue
            if score > best_score:
                best_k, best_score, best_words = k, score, alt
        by_token[t.index] = best_words
        choice[t.index] = best_k

    words = _flatten(by_token)
    tm, al = _align(words, logp, rec)
    decoded = greedy_decode(logp, rec.vocab, rec.blank_id)

    # Group target tokens by word.
    word_tok: dict[int, list[int]] = {}
    for k, (wi, _) in enumerate(tm.owner):
        word_tok.setdefault(wi, []).append(k)

    T = logp.shape[0]
    starts = [al.spans[word_tok[wi][0]][0] if wi in word_tok else 0 for wi in range(len(words))]
    results: list[WordResult] = []
    for wi, wp in enumerate(words):
        ks = word_tok.get(wi, [])
        first = starts[wi]
        last = al.spans[ks[-1]][1] if ks else first
        nxt = starts[wi + 1] if wi + 1 < len(words) else T
        # CTC emissions are spikes: let a word run until the next word starts,
        # but not more than 0.2 s past its last emission (pauses are not speech).
        end = min(nxt, last + 1 + int(0.2 * fps))
        lo = 0 if wi == 0 else first
        heard = [d for d in decoded if lo <= d.frame < nxt]
        phone_spans = []
        for k in ks:
            a, b = al.spans[k]
            pi = tm.owner[k][1]
            if phone_spans and phone_spans[-1][0] == pi:  # second token of a long phone
                phone_spans[-1] = (pi, phone_spans[-1][1], (b + 1) / fps)
            else:
                phone_spans.append((pi, a / fps, (b + 1) / fps))
        results.append(
            WordResult(
                wp, tokens[wp.token_index], first / fps, end / fps,
                [tm.tokens[k] for k in ks], heard, phone_spans,
            )
        )
    return Analysis(tokens, results, tm.substitutions, choice, len(audio) / SAMPLE_RATE, logp, tm, al, decoded, audio, text)
