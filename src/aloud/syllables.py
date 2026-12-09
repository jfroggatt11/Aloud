"""Spelling split into syllables with the stressed vowel marked: ``cà-pi-to``.

The split is driven by the expected pronunciation, so it always agrees with
the stress Aloud expects (and with its syllable count, which uses the same
glide rule as the stress check):

1. Letters are grouped into vowel runs and consonant runs. Each vowel run is
   matched to the pronunciation's vowels in order; a letter that is a
   syllable nucleus in the pronunciation starts a syllable, other vowel
   letters (glides like the *i* in *piano*, silent letters like the *i* in
   *ciao*) attach to a neighbour.
2. Consonants between syllables split the Italian way: a single consonant
   (or digraph *ch gh gn gl sc*) opens the next syllable, doubles split
   (*bel-lo*), *s* + consonant and stop/f/v + l/r stay together
   (*pa-sta*, *ca-pra*), other clusters split after the first (*par-te*).
3. The stressed nucleus gets a grave accent, or an acute one for closed
   e/o (*pé-sca* 'fishing' vs *pè-sca* 'peach').
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from .phones import Pron

VOWEL_LETTERS = set("aeiouàèéìíòóùúîy")
BASE = {"à": "a", "è": "e", "é": "e", "ì": "i", "í": "i", "î": "i", "ò": "o", "ó": "o", "ù": "u", "ú": "u", "y": "i"}
GRAVE = {"a": "à", "e": "è", "i": "ì", "o": "ò", "u": "ù"}
ACUTE = {"e": "é", "o": "ó"}
ONSET_PAIRS = {"ch", "gh", "gn", "gl", "sc", "qu", "gu"}
MUTA = set("bcdfgptv")
SYMBOL_LETTER = {"ɛ": "e", "ɔ": "o", "ɪ": "i", "ʊ": "u", "ə": "e", "ɐ": "a"}


@dataclass
class Syllabified:
    syllables: list[str]  # the spelling, split; the stressed vowel accented
    stressed: int | None  # index into syllables

    @property
    def text(self) -> str:
        return "-".join(self.syllables)


def _base(ch: str) -> str:
    return BASE.get(ch, ch)


def _accent(ch: str, vowel_sym: str) -> str:
    """Accent letter `ch` for a stressed vowel pronounced `vowel_sym`."""
    if ch in BASE:  # already written with an accent
        return ch
    if ch in ("e", "o") and vowel_sym in ("e", "o"):
        return ACUTE[ch]
    return GRAVE.get(ch, ch)


def _onset_ok(cl: str) -> bool:
    """Can consonant cluster `cl` (lowercase letters, maybe ') start a syllable?"""
    c = cl.replace("'", "")
    if len(c) <= 1 or c in ONSET_PAIRS or c == "gli" or c == "sci":
        return True
    if c[0] == "s":
        return _onset_ok(c[1:]) or c[1:] in ONSET_PAIRS
    if len(c) == 2 and c[0] in MUTA and c[1] in "lr":
        return True
    if len(c) == 3 and c[:2] in ("ch", "gh") and c[2] in "lr":
        return True
    return False


def _split_consonants(cl: str) -> int:
    """Index where consonant run `cl` between two vowels splits (coda | onset)."""
    letters = cl.replace("'", "")
    if not letters:
        return len(cl)
    # Doubles split down the middle (bel-lo, ac-qua).
    for i in range(len(cl) - 1):
        a, b = cl[i], cl[i + 1 : i + 2]
        if a != "'" and (a == b or (a == "c" and b == "q")):
            return i + 1
    for i in range(len(cl)):
        if _onset_ok(cl[i:]):
            return i
    return len(cl) - 1


def syllabify(word: str, pron: Pron) -> Syllabified | None:
    """Split `word` into syllables matching `pron`. None if spelling and sound can't be matched."""
    text = unicodedata.normalize("NFC", word)
    low = text.lower()
    nuc_idx = pron.nuclei()
    if not nuc_idx:
        return None
    vowels = [SYMBOL_LETTER.get(pron.phones[i].sym, pron.phones[i].sym) for i in nuc_idx]
    stress = next((k for k, i in enumerate(nuc_idx) if pron.phones[i].stress == 1), None)

    # Which letters are syllable nuclei: match the pronunciation's vowels to
    # vowel letters left to right, never skipping a/e/o letters.
    nucleus_at: list[int] = []
    pos = 0
    for v in vowels:
        found = None
        j = pos
        while j < len(low):
            ch = low[j]
            if ch in VOWEL_LETTERS:
                if _base(ch) == v or (v == "i" and ch == "y"):
                    found = j
                    break
                if _base(ch) in "aeo" and _base(ch) != v:
                    return None  # a full vowel letter we couldn't place
            j += 1
        if found is None:
            return None
        nucleus_at.append(found)
        pos = found + 1
    if any(ch in VOWEL_LETTERS and _base(ch) in "aeo" and i not in nucleus_at for i, ch in enumerate(low)):
        return None

    # Boundaries between consecutive nuclei.
    cuts: list[int] = []
    for a, b in zip(nucleus_at, nucleus_at[1:]):
        between = low[a + 1 : b]
        if between and all(c in VOWEL_LETTERS for c in between):
            cuts.append(a + 1)  # glide letters go with the next nucleus: no-io-so, a-iuo-la
            continue
        # Trailing glide/silent vowel letters stay with the first nucleus (lau-re-a), leading ones
        # with the second (ci-liè-gia), the consonants split by the usual rules.
        k0 = 0
        while k0 < len(between) and between[k0] in VOWEL_LETTERS:
            k0 += 1
        k1 = len(between)
        while k1 > k0 and between[k1 - 1] in VOWEL_LETTERS:
            k1 -= 1
        cons = between[k0:k1]
        # "gli"/"sci" + vowel: the i belongs to the onset.
        cut = _split_consonants(cons)
        cuts.append(a + 1 + k0 + cut)

    pieces: list[str] = []
    start = 0
    for c in cuts + [len(text)]:
        pieces.append(text[start:c])
        start = c
    if stress is not None:
        s = pieces[stress]
        off = nucleus_at[stress] - sum(len(p) for p in pieces[:stress])
        sym = pron.phones[nuc_idx[stress]].sym
        accented = _accent(s[off].lower(), sym)
        if s[off].isupper():
            accented = accented.upper()
        pieces[stress] = s[:off] + accented + s[off + 1 :]
        # A monosyllable written without an accent doesn't need one.
        if len(pieces) == 1 and s[off].lower() not in BASE:
            pieces[0] = s
    return Syllabified(pieces, stress)


def display(word: str, pron: Pron) -> str:
    """``cà-pi-to`` for display; falls back to the plain word."""
    s = syllabify(word, pron)
    return s.text if s else word
