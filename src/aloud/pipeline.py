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
class Attempt:
    """An earlier, restarted try at a word (the scored try is the last one)."""

    start: float
    end: float
    heard: list[Decoded]
    complete: bool  # reached the word's last phone before restarting


@dataclass
class WordResult:
    wp: WordPhon
    token: Token
    start: float  # seconds
    end: float
    expected_tokens: list[str]
    recognized: list[Decoded]
    phone_spans: list[tuple[int, float, float]]  # (phone index, start s, end s)
    attempts: list[Attempt] = field(default_factory=list)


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

    @property
    def abandoned(self) -> np.ndarray:
        """Per acoustic frame: belongs to a restarted attempt (excluded from scoring)."""
        if self.alignment is not None and self.alignment.abandoned is not None:
            return self.alignment.abandoned
        return np.zeros(0 if self.logp is None else self.logp.shape[0], dtype=bool)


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
    starts: list[int] = []
    seen: set[int] = set()
    for k, (wi, _) in enumerate(tm.owner):
        if wi not in seen:
            seen.add(wi)
            starts.append(k)
    return tm, forced_align(logp, tm.ids, rec.blank_id, word_starts=starts)


# ---------------------------------------------------------------- word boundaries

HOP = 80  # energy frames of 5 ms at 16 kHz


def _energy_db(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // HOP
    frames = audio[: n * HOP].reshape(n, HOP)
    return 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)


def _refine_bounds(db: np.ndarray, spikes: list[tuple[float, float]], blocked: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Word (start, end) in seconds from each word's (first, last) CTC spike time.

    CTC spikes mark *that* a phone happened, not where it starts or ends. A
    word starts at the speech onset before its first spike (after a pause)
    or at the energy valley between it and the previous word; it ends at the
    next silence or valley. `blocked` are spans (restarted attempts) that no
    word may extend into.
    """
    hop_s = HOP / 16000
    silent = db < max(np.percentile(db, 10) + 15, np.percentile(db, 95) - 35)
    n = len(db)

    def fr(t: float) -> int:
        return int(min(max(t / hop_s, 0), n))

    def clip(lo: float, hi: float) -> tuple[float, float]:
        for a, b in blocked:  # stay out of restarted attempts
            if a < hi and b > lo:
                if a >= lo:
                    hi = min(hi, a)
                if b <= hi:
                    lo = max(lo, b)
        return lo, hi

    out: list[list[float]] = [[f, l] for f, l in spikes]
    # Before the first word and after the last one: look for silence.
    lo, hi = clip(max(0.0, spikes[0][0] - 0.3), spikes[0][0] + 0.02)
    sil = np.flatnonzero(silent[fr(lo) : fr(hi)])
    out[0][0] = lo + (sil[-1] + 1) * hop_s if len(sil) else lo
    lo, hi = clip(spikes[-1][1] + 0.04, spikes[-1][1] + 0.5)
    sil = np.flatnonzero(silent[fr(lo) : fr(hi)])
    out[-1][1] = lo + sil[0] * hop_s if len(sil) else hi
    # Between neighbouring words.
    for i in range(len(spikes) - 1):
        last, nxt = spikes[i][1], spikes[i + 1][0]
        tries = [(a, b) for a, b in blocked if a < nxt and b > last]
        if tries:  # a restart in between: stop before the first try, start after the last one
            hi, lo = max(last, min(a for a, _ in tries)), min(nxt, max(b for _, b in tries))
            sil = np.flatnonzero(silent[fr(last + 0.04) : fr(hi)])
            out[i][1] = last + 0.04 + sil[0] * hop_s if len(sil) else hi
            on_lo = max(lo, nxt - 0.3)
            ons = np.flatnonzero(silent[fr(on_lo) : fr(nxt)])
            out[i + 1][0] = on_lo + (ons[-1] + 1) * hop_s if len(ons) else on_lo
            continue
        lo, hi = clip(last + 0.04, nxt)
        if hi - lo < 2 * hop_s:
            mid = (last + nxt) / 2 if nxt > last else last
            out[i][1], out[i + 1][0] = max(mid, out[i][0] + 0.05), mid
            continue
        seg = silent[fr(lo) : fr(hi)]
        sil = np.flatnonzero(seg)
        if len(sil):  # a pause: end at its start, next word starts where speech resumes
            out[i][1] = lo + sil[0] * hop_s
            on_lo = max(lo, nxt - 0.3)
            ons = np.flatnonzero(silent[fr(on_lo) : fr(nxt)])
            out[i + 1][0] = on_lo + (ons[-1] + 1) * hop_s if len(ons) else on_lo
        else:  # connected speech: cut at the energy valley
            k = int(np.argmin(db[fr(lo) : fr(hi)])) if fr(hi) > fr(lo) else 0
            out[i][1] = out[i + 1][0] = lo + k * hop_s
    return [(max(0.0, a), max(a + 0.04, b)) for a, b in out]


def analyse(
    text: str,
    audio: np.ndarray | str,
    rec: PhonemeRecognizer | None = None,
    variants: dict[int, int] | None = None,
) -> Analysis:
    """Align `audio` to `text`. `variants` (token index -> reading) fixes how numbers are
    read instead of picking the reading that fits the audio best."""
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

    # Numbers: keep whichever accepted reading fits the audio best.
    choice: dict[int, int] = {}
    for t in tokens:
        if len(t.variants) < 2:
            continue
        if variants is not None:
            k = variants.get(t.index, 0)
            if k:
                by_token[t.index] = g2p([[(w, t.index, t.kind) for w in t.variants[k]]])
            choice[t.index] = k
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

    return _assemble(text, audio, tokens, _flatten(by_token), logp, rec, choice)


def with_words(analysis: Analysis, words: list[WordPhon], rec: PhonemeRecognizer) -> Analysis:
    """The same recording aligned to other expected pronunciations (the acoustic model isn't run again)."""
    return _assemble(analysis.text, analysis.audio, analysis.tokens, words, analysis.logp, rec, analysis.variant_choice)


def _assemble(text: str, audio: np.ndarray, tokens: list[Token], words: list[WordPhon], logp: np.ndarray,
              rec: PhonemeRecognizer, choice: dict[int, int]) -> Analysis:
    fps = rec.frame_rate
    tm, al = _align(words, logp, rec)
    decoded = greedy_decode(logp, rec.vocab, rec.blank_id)

    # Group target tokens by word.
    word_tok: dict[int, list[int]] = {}
    for k, (wi, _) in enumerate(tm.owner):
        word_tok.setdefault(wi, []).append(k)

    T = logp.shape[0]
    aband = al.abandoned if al.abandoned is not None else np.zeros(T, dtype=bool)
    tok_word = np.full(len(tm.ids) + 1, -1, dtype=np.int64)
    for k, (wi, _) in enumerate(tm.owner):
        tok_word[k] = wi

    # Earlier (restarted) attempts: each contiguous run of abandoned frames is
    # one try that was given up on; split it among the words it covered.
    attempts: dict[int, list[list[int]]] = {}
    t = 0
    while t < T:
        if not aband[t]:
            t += 1
            continue
        u = t
        while u + 1 < T and aband[u + 1]:
            u += 1
        toks = [(f, int(al.path[f])) for f in range(t, u + 1) if al.path[f] >= 0]
        per_word: dict[int, list[int]] = {}
        for f, k in toks:
            wi = int(tok_word[k])
            r = per_word.setdefault(wi, [f, f, k])
            r[1], r[2] = f, max(r[2], k)
        order = sorted(per_word.items(), key=lambda x: x[1][0])
        for n, (wi, r) in enumerate(order):  # a word's try runs until the next word's try starts
            r[1] = order[n + 1][1][0] - 1 if n + 1 < len(order) else u
            attempts.setdefault(wi, []).append(r)
        t = u + 1
    blocked = [(a / fps, (b + 1) / fps) for runs in attempts.values() for a, b, _ in runs]

    spikes = []
    for wi in range(len(words)):
        ks = word_tok.get(wi, [])
        if ks and al.spans[ks[0]][0] >= 0:
            spikes.append((al.spans[ks[0]][0] / fps, (al.spans[ks[-1]][1] + 1) / fps))
        else:
            spikes.append(spikes[-1] if spikes else (0.0, 0.0))
    bounds = _refine_bounds(_energy_db(audio), spikes, blocked)

    results: list[WordResult] = []
    for wi, wp in enumerate(words):
        ks = word_tok.get(wi, [])
        start, end = bounds[wi]
        f_lo = int(start * fps) if wi else 0
        f_hi = int(np.ceil(bounds[wi + 1][0] * fps)) if wi + 1 < len(words) else T
        heard = [d for d in decoded if f_lo <= d.frame < f_hi and not aband[min(d.frame, T - 1)]]
        phone_spans = []
        for k in ks:
            a, b = al.spans[k]
            pi = tm.owner[k][1]
            if phone_spans and phone_spans[-1][0] == pi:  # second token of a long phone
                phone_spans[-1] = (pi, phone_spans[-1][1], (b + 1) / fps)
            else:
                phone_spans.append((pi, a / fps, (b + 1) / fps))
        tries = [
            Attempt(a / fps, (b + 1) / fps, [d for d in decoded if a - 2 <= d.frame <= b + 2], top >= ks[-1])
            for a, b, top in attempts.get(wi, [])
        ] if ks else []
        results.append(
            WordResult(
                wp, tokens[wp.token_index], start, end,
                [tm.tokens[k] for k in ks], heard, phone_spans, tries,
            )
        )
    return Analysis(tokens, results, tm.substitutions, choice, len(audio) / SAMPLE_RATE, logp, tm, al, decoded, audio, text)
