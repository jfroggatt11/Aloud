"""Which syllable did the speaker stress?

For each word with 2+ syllables whose stress is known (and which is not a
function word), every vowel nucleus gets three acoustic cues, each relative
to the mean of the word's vowels:

* ``dur`` – log duration of the vowel: from its CTC spike to the next
  phone's spike, cut where the signal falls 15 dB below the vowel's peak
  (a pause);
* ``f0``  – median pitch in semitones (Praat, via parselmouth);
* ``db``  – peak RMS energy in dB.

Prominence is a weighted sum of these cues plus corrections for the word's
last syllable, which phrase-final lengthening and falling intonation distort:

    prominence = Σ weight[f] · feature[f]
    features   = dur, syl (syllable length between energy dips), f0, f0_slope,
                 db, last, last·dur, last·syl, last·f0, phrase_final·last·dur

The weights are fitted on correct speech (`aloud eval-stress --fit`) as a
conditional logit (softmax over the syllables of each word) and stored in
stress_config.json. Edit them there to tune by hand.

Decision: the most prominent syllable is "heard". If it is not an accepted
stress position, the margin = prominence(heard) − prominence(best accepted
syllable). Only a margin above `threshold` is reported as wrong stress;
smaller ones are "unsure" and not shown as errors.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .g2p import split_number_word
from .score_sounds import FUNCTION_WORDS, energy_db

CONFIG_PATH = Path(__file__).with_name("stress_config.json")
FEATURES = ("dur", "syl", "f0", "f0_slope", "db", "last", "last_dur", "last_syl", "last_f0", "final_last_dur")
DEFAULTS = {
    "weights": {"dur": 1.0, "syl": 1.0, "f0": 0.0, "f0_slope": 0.0, "db": 0.3, "last": 0.0, "last_dur": 0.0,
                "last_syl": 0.0, "last_f0": 0.0, "final_last_dur": -1.0},
    "threshold": 1.0,
    "max_vowel_s": 0.4,
    "pause_drop_db": 15.0,
}


@lru_cache(maxsize=1)
def config() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if CONFIG_PATH.exists():
        user = json.loads(CONFIG_PATH.read_text())["config"]
        cfg["weights"].update(user.get("weights", {}))
        cfg.update({k: v for k, v in user.items() if k != "weights"})
    return cfg


@dataclass
class Syllable:
    phone_index: int
    start: float
    end: float
    duration: float
    f0_st: float | None  # semitones re 100 Hz
    intensity_db: float
    features: dict[str, float] = field(default_factory=dict)
    prominence: float = 0.0


@dataclass
class StressResult:
    word_index: int
    checked: bool
    expected: list[int] = field(default_factory=list)  # accepted positions, counted from the end
    heard: int | None = None  # most prominent syllable, from the end
    margin: float = 0.0  # >0: a non-accepted syllable won by this much
    confidence: float = 0.0  # 0..1 that the stress really is wrong
    verdict: str = "unchecked"  # ok | wrong | listen | unsure | unclear | unchecked
    reference_heard: int | None = None  # the same measurement on the reference reading (from the end)
    reason: str = ""
    syllables: list[Syllable] = field(default_factory=list)


class _Acoustics:
    def __init__(self, audio: np.ndarray, sr: int = 16000):
        import parselmouth

        self.db = energy_db(audio)  # 5 ms hop
        snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch(time_step=0.005, pitch_floor=70, pitch_ceiling=450)
        self.f0_t = pitch.xs()
        f0 = pitch.selected_array["frequency"]
        self.f0 = np.where(f0 > 0, 12 * np.log2(np.maximum(f0, 1) / 100.0), np.nan)

    def vowel(self, t_on: float, t_next: float, drop_db: float) -> tuple[float, float, float | None, float]:
        hop = 0.005
        a = int(t_on / hop)
        b = max(int(t_next / hop), a + 2)
        seg = self.db[a:b]
        if len(seg) == 0:
            return t_on, t_on + hop, None, float(self.db[min(a, len(self.db) - 1)])
        k = int(seg.argmax())
        peak = float(seg[k])
        hi = k
        while hi < len(seg) - 1 and seg[hi + 1] >= peak - drop_db:
            hi += 1
        start, end = a * hop, (a + hi + 1) * hop
        sel = (self.f0_t >= start) & (self.f0_t < end)
        f0 = self.f0[sel]
        f0 = f0[~np.isnan(f0)]
        return start, end, (float(np.median(f0)) if len(f0) else None), peak


def _dip(db: np.ndarray, t0: float, t1: float, hop: float = 0.005) -> float:
    """Time of the energy minimum between two vowel spikes (a syllable boundary)."""
    a, b = int(t0 / hop), int(t1 / hop)
    if b <= a + 1:
        return (t0 + t1) / 2
    return (a + int(np.argmin(db[a:b]))) * hop


def _slope(ac, start: float, end: float) -> float:
    """F0 change across the syllable (semitones, last third minus first third)."""
    sel = (ac.f0_t >= start) & (ac.f0_t < end)
    f0 = ac.f0[sel]
    if np.isnan(f0).all() or len(f0) < 3:
        return 0.0
    k = max(len(f0) // 3, 1)
    a, b = np.nanmean(f0[:k]) if not np.isnan(f0[:k]).all() else np.nan, np.nanmean(f0[-k:]) if not np.isnan(f0[-k:]).all() else np.nan
    return 0.0 if np.isnan(a) or np.isnan(b) else float(b - a)


def _phrase_final(text: str, end: int) -> bool:
    return bool(re.match(r"\s*([.!?;:,]|$)", text[end:]))


def _eligible(w) -> str | None:
    """None if the word's stress can be checked, else the reason it can't."""
    if len(w.wp.pron.nuclei()) < 2:
        return "one syllable"
    if not w.wp.stress_options:
        return "stress unknown"
    if w.wp.text.lower().split("'")[-1] in FUNCTION_WORDS:
        return "function word"
    if w.token.kind == "number" and split_number_word(w.wp.text.lower()):
        return "compound number (has secondary stresses)"
    spans = {pi for pi, _, _ in w.phone_spans}
    if any(pi not in spans for pi in w.wp.pron.nuclei()):
        return "alignment incomplete"
    return None


def syllable_features(analysis, cfg: dict | None = None) -> list[StressResult]:
    """Measure every checkable word's syllables (no decision yet)."""
    cfg = cfg or config()
    ac = _Acoustics(analysis.audio)
    words = analysis.words
    out: list[StressResult] = []
    for wi, w in enumerate(words):
        res = StressResult(wi, False, list(w.wp.stress_options))
        out.append(res)
        reason = _eligible(w)
        if reason:
            res.reason = reason
            continue
        nuc = w.wp.pron.nuclei()
        spans = {pi: (a, b) for pi, a, b in w.phone_spans}
        nxt_word = words[wi + 1] if wi + 1 < len(words) else None
        for pi in nuc:
            later = [spans[q][0] for q in sorted(spans) if q > pi]
            if later:
                t_next = later[0]
            elif nxt_word is not None and nxt_word.phone_spans:
                t_next = nxt_word.phone_spans[0][1]
            else:
                t_next = spans[pi][0] + cfg["max_vowel_s"]
            t_next = min(t_next, spans[pi][0] + cfg["max_vowel_s"])
            s, e, f0, db = ac.vowel(spans[pi][0], t_next, cfg["pause_drop_db"])
            res.syllables.append(Syllable(pi, s, e, max(e - s, 0.02), f0, db))

        # Syllable spans: boundaries at the energy minimum between neighbouring
        # vowel spikes; the word's first phone spike starts it, and the last
        # syllable ends where its vowel's loud region ends.
        spikes = [spans[pi][0] for pi in nuc]
        bounds = [_dip(ac.db, spikes[i], spikes[i + 1]) for i in range(len(nuc) - 1)]
        first = min(a for a, _ in spans.values())
        edges = [first] + bounds + [res.syllables[-1].end]
        syl_dur = [max(edges[i + 1] - edges[i], 0.03) for i in range(len(nuc))]
        slopes = [_slope(ac, edges[i], edges[i + 1]) for i in range(len(nuc))]

        last_of_token = wi == len(words) - 1 or words[wi + 1].token.index != w.token.index
        final = wi == len(words) - 1 or (last_of_token and _phrase_final(analysis.text, w.token.end))
        dur = np.log([s.duration for s in res.syllables])
        dur -= dur.mean()
        f0 = np.array([np.nan if s.f0_st is None else s.f0_st for s in res.syllables])
        f0 = np.zeros_like(f0) if np.isnan(f0).all() else np.nan_to_num(f0 - np.nanmean(f0))
        db = np.array([s.intensity_db for s in res.syllables])
        db -= db.mean()
        syl = np.log(syl_dur)
        syl -= syl.mean()
        n = len(res.syllables)
        for i, s in enumerate(res.syllables):
            last = float(i == n - 1)
            s.features = {
                "dur": float(dur[i]), "syl": float(syl[i]), "f0": float(f0[i]), "f0_slope": slopes[i],
                "db": float(db[i]), "last": last, "last_dur": last * float(dur[i]), "last_syl": last * float(syl[i]),
                "last_f0": last * float(f0[i]), "final_last_dur": last * float(final) * float(dur[i]),
            }
        res.checked = True
    return out


def decide(results: list[StressResult], cfg: dict | None = None) -> list[StressResult]:
    cfg = cfg or config()
    w = cfg["weights"]
    for res in results:
        if not res.checked:
            continue
        prom = np.array([sum(w.get(f, 0.0) * s.features[f] for f in FEATURES) for s in res.syllables])
        for s, p in zip(res.syllables, prom):
            s.prominence = round(float(p), 3)
        n = len(prom)
        top = int(np.argmax(prom))
        res.heard = n - top
        accepted = [n - pos for pos in res.expected if 1 <= pos <= n]
        res.margin = round(float(prom[top] - max(prom[i] for i in accepted)), 3)
        x = max(min((res.margin - cfg["threshold"]) * 3, 50.0), -50.0)
        res.confidence = round(1 / (1 + math.exp(-x)), 3)
        if res.heard in res.expected:
            res.verdict, res.reason = "ok", ""
        elif res.margin > cfg["threshold"]:
            res.verdict, res.reason = "wrong", ""
        elif res.margin > cfg.get("listen_threshold", cfg["threshold"]):
            res.verdict, res.reason = "listen", "another syllable stood out; compare with the reference"
        else:
            res.verdict, res.reason = "unsure", "another syllable was slightly more prominent; not enough to flag"
    return results


def score_stress(analysis, cfg: dict | None = None) -> list[StressResult]:
    return decide(syllable_features(analysis, cfg), cfg)


def check_with_reference(results: list[StressResult], references: list[list[StressResult]]) -> int:
    """Withhold verdicts where the measurement fails on every reference reading.

    `references` are the same check run on synthetic readings whose stress is
    known to be right (one list per voice). Where it picks a wrong syllable on
    all of them, the measurement can't be trusted for that word, so the
    learner's verdict becomes "unclear" (compare by ear). One voice failing
    alone usually means that voice stresses the word weakly, so it doesn't
    count. Returns how many words were withheld.
    """
    refs = [r for r in references if r is not None and len(r) == len(results)]
    if not refs:
        return 0
    n = 0
    for i, st in enumerate(results):
        checked = [r[i] for r in refs if r[i].checked]
        if not st.checked or len(checked) < len(refs):
            continue
        st.reference_heard = checked[0].heard
        if all(r.heard not in r.expected for r in checked):
            st.verdict = "unclear"
            st.reason = "Aloud's measurement misjudges the reference readings of this word too"
            n += 1
    return n


def fit_weights(words: list[list[dict[str, float]]], targets: list[int], l2: float = 0.05, steps: int = 2000) -> dict[str, float]:
    """Conditional logit: P(syllable j is stressed) = softmax_j(w·x_j) within each word.

    words: per word, the syllables' feature dicts; targets: index of the stressed syllable.
    """
    N, M, F = len(words), max(len(w) for w in words), len(FEATURES)
    X = np.zeros((N, M, F))
    mask = np.zeros((N, M), dtype=bool)
    for n, word in enumerate(words):
        for j, syl in enumerate(word):
            X[n, j] = [syl[f] for f in FEATURES]
            mask[n, j] = True
    Xt = X[np.arange(N), targets]
    wv = np.zeros(F)
    for _ in range(steps):
        z = np.where(mask, X @ wv, -np.inf)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        grad = ((p[:, :, None] * X).sum(1) - Xt).mean(0) + l2 * wv
        wv -= 0.5 * grad
    return {f: round(float(v), 3) for f, v in zip(FEATURES, wv)}
