"""Per-phoneme pronunciation scores and error labels.

Two measurements:

1. **CTC goodness of pronunciation (GOP)** for sound substitutions. For each
   expected phone we build competing pronunciations from a short list of
   learner errors (``cena`` with /k/, ``figlio`` with /lj/, ``pesce`` with
   /sk/, ...) and compare total CTC log-likelihoods in a window of ±2 words:

       margin = log P(expected | audio) - max log P(competitor in category | audio)

   "Expected" also includes a few renderings the model produces for correct
   speech (it writes /ʎ/ as /j/ and /tʃ/ as /ʃ/), so those don't count against
   you. A category fires when its margin < -threshold[category].

2. **Closure duration** for double consonants. CTC cannot hear length (it
   prefers a single /t/ even for correct /tː/), so for stops and affricates
   between vowels we measure the energy dip between the vowels, normalised by
   speaking rate. A missing double is flagged when it is too short.

Free (unconstrained) decoding is aligned to the expected phones with
Needleman–Wunsch and reported as supporting evidence only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .align import ctc_loglik, phone_tokens
from .phones import CANONICAL, LENGTH, VOWELS, Phone

CATEGORIES = ("soft_hard_c", "soft_hard_g", "gli", "gn", "sc", "geminate", "z_voicing", "vowel", "other")
THRESHOLDS_PATH = Path(__file__).with_name("thresholds.json")

FRONT = {"e", "ɛ", "i"}
STOPS = {"p", "t", "k", "b", "d", "ɡ", "tʃ", "dʒ"}  # closure duration is measurable
INHERENTLY_LONG = {"ts", "dz", "ʃ", "ɲ", "ʎ"}  # always long between vowels in Italian
OPEN_CLOSED = [{"e", "ɛ"}, {"o", "ɔ"}]
RS_TRIGGERS = {
    "a", "e", "è", "da", "tra", "fra", "che", "chi", "ma", "o", "se", "tre", "più", "già", "può",
    "qui", "qua", "là", "lì", "sì", "né", "come", "dove", "qualche", "sopra", "so", "fa", "va",
    "sta", "ho", "ha", "do", "dà", "fu", "su", "blu", "re", "tu",
}
# Unstressed clitics/articles/prepositions: their vowels are reduced in normal
# speech, so vowel quality is not judged on them.
FUNCTION_WORDS = {
    "il", "lo", "la", "i", "gli", "le", "l", "un", "uno", "una", "di", "a", "da", "in", "con", "su",
    "per", "tra", "fra", "e", "o", "ma", "che", "non", "mi", "ti", "si", "ci", "vi", "ne", "del",
    "della", "dello", "dei", "degli", "delle", "al", "alla", "allo", "ai", "agli", "alle", "dal",
    "dalla", "dai", "nel", "nella", "nei", "nelle", "sul", "sulla", "col", "se", "è",
}
CONTEXT_WORDS = 2
# Renderings the model gives *correct* speech: count as "as expected".
ACCEPTED: dict[str, list[list[str]]] = {"ʎ": [["j"], ["ʎ", "j"]], "tʃ": [["ʃ"]], "dʒ": [["ʒ"]]}


@lru_cache(maxsize=1)
def thresholds() -> dict[str, float]:
    """Margins per category. Tuned by `aloud eval-synthetic --write-thresholds`."""
    thr = {c: 0.0 for c in CATEGORIES}
    if THRESHOLDS_PATH.exists():
        thr.update(json.loads(THRESHOLDS_PATH.read_text())["thresholds"])
    return thr


@dataclass
class Competitor:
    label: str  # IPA shown to the user, e.g. "k" or "∅"
    phones: list[Phone]  # replacement for `span` expected phones
    span: int
    category: str
    info: bool = False  # acceptable variation: report, never count as an error


@dataclass
class PhoneScore:
    index: int
    ipa: str
    by_category: dict[str, float] = field(default_factory=dict)  # margin per category (<0: competitor wins)
    heard_as: str | None = None  # label of the winning competitor, if it fires
    category: str | None = None
    severity: str = "ok"  # ok | error | info
    start: float = 0.0
    end: float = 0.0
    closure: float | None = None  # stop between vowels: closure duration × speaking rate
    _labels: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def gop(self) -> float:
        cats = [v for c, v in self.by_category.items() if not c.startswith("info") and c != "geminate"]
        return min(cats) if cats else math.inf


@dataclass
class WordScore:
    word_index: int
    phones: list[PhoneScore]
    ops: list[tuple[str, str, str]] = field(default_factory=list)  # (op, expected, recognised)
    verdict: str = "ok"  # ok | error | info
    errors: list[str] = field(default_factory=list)
    infos: list[str] = field(default_factory=list)
    score: float = 100.0
    stress: object = None  # StressResult, attached by the caller


# ---------------------------------------------------------------- competitors


def _vowel(p: Phone | None) -> bool:
    return p is not None and p.is_vowel


def _front(p: Phone | None) -> bool:
    return p is not None and (p.sym in FRONT or p.sym == "j")


def _P(sym: str, long: bool = False) -> Phone:
    return Phone(sym, long=long, long_style="mark" if long else "")


def accepted(p: Phone) -> list[Competitor]:
    out = [Competitor("=" + "".join(a), [_P(x, p.long and len(a) == 1) for x in a], 1, "accept") for a in ACCEPTED.get(p.sym, [])]
    if p.is_vowel:  # vowel length is not something we judge
        out.append(Competitor("=" + p.sym, [_P(p.sym, not p.long)], 1, "accept"))
    return out


def competitors(phones: list[Phone], i: int, word: str) -> list[Competitor]:
    p = phones[i]
    s = p.sym
    prev = phones[i - 1] if i > 0 else None
    nxt = phones[i + 1] if i + 1 < len(phones) else None
    nxt2 = phones[i + 2] if i + 2 < len(phones) else None
    out: list[Competitor] = []

    if p.is_vowel:
        judge_quality = word.lower().split("'")[-1] not in FUNCTION_WORDS
        for v in ("a", "e", "ɛ", "i", "o", "ɔ", "u"):
            if v == s:
                continue
            if any({s, v} == pair for pair in OPEN_CLOSED):
                out.append(Competitor(v, [_P(v, p.long)], 1, "info_open_closed", True))
            elif judge_quality:
                out.append(Competitor(v, [_P(v, p.long)], 1, "vowel"))
        return out
    if p.glide:
        return out

    if s == "tʃ":
        out.append(Competitor("k", [_P("k", p.long)], 1, "soft_hard_c"))
    if s == "k" and _front(nxt):
        out.append(Competitor("tʃ", [_P("tʃ", p.long)], 1, "soft_hard_c"))
    if s == "dʒ":
        out.append(Competitor("ɡ", [_P("ɡ", p.long)], 1, "soft_hard_g"))
    if s == "ɡ" and _front(nxt):
        out.append(Competitor("dʒ", [_P("dʒ", p.long)], 1, "soft_hard_g"))
    if s == "ʎ":
        out += [Competitor(lab, [_P(x) for x in seq], 1, "gli") for lab, seq in (("l", "l"), ("lj", "lj"), ("ɡl", ["ɡ", "l"]))]
    if s == "ɲ":
        out += [Competitor(lab, [_P(x) for x in seq], 1, "gn") for lab, seq in (("n", "n"), ("nj", "nj"), ("ɡn", ["ɡ", "n"]))]
    if s == "ʃ":
        out += [Competitor(lab, [_P(x) for x in seq], 1, "sc") for lab, seq in (("sk", "sk"), ("s", "s"), ("stʃ", ["s", "tʃ"]))]
    if s == "s" and nxt is not None and nxt.sym == "k" and _front(nxt2):
        out.append(Competitor("ʃ", [_P("ʃ")], 2, "sc"))  # schiena read as sciena
    if s == "ts":
        out.append(Competitor("dz", [_P("dz", p.long)], 1, "z_voicing"))
    if s == "dz":
        out.append(Competitor("ts", [_P("ts", p.long)], 1, "z_voicing"))
    if s in ("s", "z") and _vowel(prev) and _vowel(nxt):  # north/south variation
        alt = "z" if s == "s" else "s"
        out.append(Competitor(alt, [_P(alt)], 1, "info_s_voicing", True))
    out.append(Competitor("∅", [], 1, {"ʎ": "gli", "ɲ": "gn", "ʃ": "sc"}.get(s, "other")))
    return out


# ---------------------------------------------------------------- closure duration


def energy_db(audio: np.ndarray, hop: int = 80) -> np.ndarray:
    """RMS energy in dB, 5 ms hop at 16 kHz."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, (160, 160)), 320)[::hop]
    return 20 * np.log10(np.sqrt((frames.astype(np.float64) ** 2).mean(1)) + 1e-5)


def closure_duration(db: np.ndarray, t0: float, t1: float, hop_s: float = 0.005) -> float | None:
    """Length (s) of the energy dip between two vowels: the region below the
    midpoint between the dip floor and the quieter vowel's peak."""
    a, b = int(t0 / hop_s), int(t1 / hop_s) + 1
    seg = db[a:b]
    if len(seg) < 3:
        return None
    i = int(seg.argmin())
    lo = seg[i]
    thr = lo + 0.5 * (min(seg[: i + 1].max(), seg[i:].max()) - lo)
    left = i
    while left > 0 and seg[left - 1] < thr:
        left -= 1
    right = i
    while right < len(seg) - 1 and seg[right + 1] < thr:
        right += 1
    return (right - left + 1) * hop_s


# ---------------------------------------------------------------- free decoding


def _canon_tokens(tokens: list[str]) -> list[str]:
    out: list[str] = []
    for t in tokens:
        long = t.endswith(LENGTH)
        base = CANONICAL.get(t.rstrip(LENGTH), t.rstrip(LENGTH))
        if out and out[-1] == base and base[0] not in VOWELS:
            out[-1] = base + LENGTH
            continue
        out.append(base + (LENGTH if long and base[0] not in VOWELS else ""))
    return out


def needleman_wunsch(exp: list[str], rec: list[str]) -> list[tuple[str, str, str]]:
    """Global alignment → [(op, expected, recognised)], op in match/sub/del/ins."""

    def cost(a: str, b: str) -> float:
        if a == b:
            return 0.0
        if a.rstrip(LENGTH) == b.rstrip(LENGTH):
            return 0.5  # length only
        return 1.0 if (a[0] in VOWELS) == (b[0] in VOWELS) else 1.6

    n, m = len(exp), len(rec)
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + cost(exp[i - 1], rec[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    ops = []
    i, j = n, m
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + cost(exp[i - 1], rec[j - 1]):
            ops.append(("match" if exp[i - 1] == rec[j - 1] else "sub", exp[i - 1], rec[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            ops.append(("del", exp[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", rec[j - 1]))
            j -= 1
    return ops[::-1]


# ---------------------------------------------------------------- scoring


# A stressed vowel is flagged below the vowel threshold when the free recogniser heard exactly the
# vowel that beat it, by at least this margin. On the correct reference readings of the passages
# this fires on 2 of 682 words; it catches e.g. "comprò" said "compra".
AGREE_VOWEL_MARGIN = 3.0


def _agreeing_stressed_vowels(ps: list[PhoneScore], phones: list[Phone], ops: list[tuple[str, str, str]]) -> None:
    k = 0
    for op, _e, r in ops:
        if op == "ins":
            continue
        p, ph = ps[k], phones[k]
        k += 1
        m = p.by_category.get("vowel")
        if (op == "sub" and p.severity != "error" and ph.is_vowel and ph.stress == 1 and m is not None
                and m <= -AGREE_VOWEL_MARGIN and p._labels.get("vowel", "").replace(LENGTH, "") == r.replace(LENGTH, "")):
            p.category, p.heard_as, p.severity = "vowel", r, "error"


def _name_substitutions(ps: list[PhoneScore], ops: list[tuple[str, str, str]]) -> None:
    """An error that only says "too short" or "missing" when the recogniser plainly heard a different
    consonant (e.g. "settanta" read as "sessanta": [tː] heard as [s]) is reported as that substitution.
    The decision to flag is unchanged; only its explanation is."""
    k = 0
    for op, e, r in ops:
        if op == "ins":
            continue
        if k < len(ps) and op == "sub" and ps[k].severity == "error" and ps[k].category in ("geminate", "other"):
            if r.replace(LENGTH, "") != e.replace(LENGTH, "") and r:
                ps[k].category, ps[k].heard_as = "other", r
        k += 1


def score_sounds(analysis, vocab: dict[str, int], blank: int, thr: dict[str, float] | None = None,
                 only: set[int] | None = None) -> list[WordScore]:
    """Score every word, or just the word indices in `only` (the others come back empty)."""
    thr = thr or thresholds()
    tm, al, logp = analysis.token_map, analysis.alignment, analysis.logp
    words = analysis.words
    T = logp.shape[0]
    db = energy_db(analysis.audio)
    spoken = [s for s in al.spans if s[0] >= 0]
    fps = T / analysis.duration
    f_first, f_last = spoken[0][0], spoken[-1][1] + 1
    n_read = f_last - f_first - int(analysis.abandoned[f_first:f_last].sum())  # restarted tries aren't in tm.ids
    rate = len(tm.ids) / max(n_read / fps, 1e-3)  # phone tokens per second

    pos: dict[tuple[int, int], list[int]] = {}
    word_tok: dict[int, list[int]] = {}
    for k, (wi, pi) in enumerate(tm.owner):
        pos.setdefault((wi, pi), []).append(k)
        word_tok.setdefault(wi, []).append(k)

    results: list[WordScore] = []
    for wi, w in enumerate(words):
        phones = w.wp.pron.phones
        if wi not in word_tok or (only is not None and wi not in only):
            results.append(WordScore(wi, []))
            continue
        # Context window ±CONTEXT_WORDS words, cut in the blank frames between spikes.
        ctx = [j for j in range(wi - CONTEXT_WORDS, wi + CONTEXT_WORDS + 1) if j in word_tok]
        k0, k1 = word_tok[ctx[0]][0], word_tok[ctx[-1]][-1]
        f0 = al.spans[k0 - 1][1] + 1 if k0 > 0 else 0
        f1 = al.spans[k1 + 1][0] if k1 + 1 < len(tm.ids) else T
        base = tm.ids[k0 : k1 + 1]

        seqs: list[list[int]] = [base]
        owners: list[tuple[int, Competitor]] = []
        for pi in range(len(phones)):
            for c in accepted(phones[pi]) + competitors(phones, pi, w.wp.text):
                ks = [k for q in range(pi, min(pi + c.span, len(phones))) for k in pos.get((wi, q), [])]
                if not ks:
                    continue
                repl = [vocab[t] for ph in c.phones for t in phone_tokens(ph, vocab, {})]
                seq = base[: ks[0] - k0] + repl + base[ks[-1] - k0 + 1 :]
                if seq and seq != base:
                    seqs.append(seq)
                    owners.append((pi, c))
        keep = ~analysis.abandoned[f0:f1]  # restarted attempts are not part of this reading
        ll = ctc_loglik(logp[f0:f1][keep], seqs, blank)

        ref = {pi: ll[0] for pi in range(len(phones))}  # best of expected / accepted
        for (pi, c), l in zip(owners, ll[1:]):
            if c.category == "accept":
                ref[pi] = max(ref[pi], l)

        spans = {pi: (a, b) for pi, a, b in w.phone_spans}
        ps = [PhoneScore(pi, ph.ipa(with_stress=False)) for pi, ph in enumerate(phones)]
        for pi, ph in enumerate(phones):
            ps[pi].start, ps[pi].end = spans.get(pi, (w.start, w.start))
        for (pi, c), l in zip(owners, ll[1:]):
            if c.category == "accept":
                continue
            m = float(ref[pi] - l)
            if m < ps[pi].by_category.get(c.category, math.inf):
                ps[pi].by_category[c.category] = m
                ps[pi]._labels[c.category] = c.label

        # Double consonants by closure duration (stops/affricates between vowels).
        prev_w = words[wi - 1] if wi > 0 else None
        for pi, ph in enumerate(phones):
            if ph.sym not in STOPS:
                continue
            before = phones[pi - 1] if pi > 0 else (prev_w.wp.pron.phones[-1] if prev_w and prev_w.wp.pron.phones else None)
            after = phones[pi + 1] if pi + 1 < len(phones) else None
            if not (_vowel(before) and _vowel(after)):
                continue
            t0 = spans[pi - 1][0] if pi > 0 and pi - 1 in spans else (prev_w.phone_spans[-1][1] if prev_w and prev_w.phone_spans else None)
            if t0 is None or pi + 1 not in spans:
                continue
            d = closure_duration(db, t0, spans[pi + 1][1])
            if d is None:
                continue
            ps[pi].closure = round(d * rate, 3)
            if ph.long:
                ps[pi].by_category["geminate"] = ps[pi].closure - 1.0  # <0: shorter than a typical double
                ps[pi]._labels["geminate"] = ph.sym
            elif pi == 0 and prev_w and (prev_w.wp.text.lower() in RS_TRIGGERS or prev_w.wp.pron.stress_from_end() == 1):
                # raddoppiamento sintattico ("a casa" → [akˈkaːza]) is standard: info only
                ps[pi].by_category["info_raddoppiamento"] = 1.0 - ps[pi].closure
                ps[pi]._labels["info_raddoppiamento"] = ph.sym + ph.sym

        for p in ps:
            worst, worst_by = None, 0.0
            for cat, m in p.by_category.items():
                t = 0.0 if cat.startswith("info") else thr.get(cat, 0.0)
                if m < -t and (m + t) < worst_by:
                    worst, worst_by = cat, m + t
            # an error outranks an info label
            errs = {c: m for c, m in p.by_category.items() if not c.startswith("info") and m < -thr.get(c, 0.0)}
            if errs:
                worst = min(errs, key=lambda c: errs[c] + thr.get(c, 0.0))
            if worst:
                p.category, p.heard_as = worst, p._labels.get(worst)
                p.severity = "info" if worst.startswith("info") else "error"

        exp = [p.ipa(with_stress=False) for p in phones]
        exp = [e[0] + LENGTH if len(e) == 2 and e[0] == e[1] else e for e in exp]
        ws = WordScore(wi, ps, needleman_wunsch(exp, _canon_tokens([d.token for d in w.recognized])))
        _agreeing_stressed_vowels(ps, phones, ws.ops)
        _name_substitutions(ps, ws.ops)
        ws.errors = sorted({p.category for p in ps if p.severity == "error"})
        ws.infos = sorted({p.category for p in ps if p.severity == "info"})
        ws.verdict = "error" if ws.errors else "info" if ws.infos else "ok"
        # 0-100: mean over phones of sigmoid(worst margin relative to its threshold).
        rel = [
            min(m + thr.get(c, 0.0) for c, m in p.by_category.items() if not c.startswith("info"))
            for p in ps if any(not c.startswith("info") for c in p.by_category)
        ]
        ws.score = round(100 * float(np.mean([1 / (1 + math.exp(-max(min(r, 30), -30))) for r in rel])), 1) if rel else 100.0
        results.append(ws)
    return results
