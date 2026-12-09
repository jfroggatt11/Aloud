"""Expected pronunciation: espeak-ng phonemes + Wiktionary stress override."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from .config import setup_espeak
from .lexicon import stress_positions
from .phones import Pron, parse_ipa

log = logging.getLogger(__name__)

_INNER_ACCENT = re.compile(r"[àèéìíòóùú](?=.*[aeiouàèéìíòóùú])", re.IGNORECASE)


@dataclass
class WordPhon:
    text: str  # the word as spoken, e.g. "settantacinque" or "l'amico"
    token_index: int  # index of the original Token it came from
    kind: str  # "word" | "number"
    espeak: str  # raw espeak-ng IPA
    pron: Pron
    stress_options: list[int] = field(default_factory=list)  # accepted positions (from end)
    stress_source: str = "none"  # espeak | lexicon | accent | none
    notes: list[str] = field(default_factory=list)

    @property
    def lookup_form(self) -> str:
        """'dell'anno' -> 'anno': the elided article does not change stress from the end."""
        return self.text.split("'")[-1].lower()


@lru_cache(maxsize=1)
def _backend():
    setup_espeak()
    from phonemizer.backend import EspeakBackend

    return EspeakBackend("it", with_stress=True, preserve_punctuation=False, language_switch="remove-flags")


def espeak_ipa(chunks: list[str]) -> list[str]:
    return _backend().phonemize(chunks, strip=True, njobs=1)


def phonemize_words(sentences: list[list[str]]) -> list[list[str]]:
    """Phonemize sentence by sentence (espeak de-stresses function words only in
    context), falling back to word-by-word when the output can't be split back."""
    out_s = espeak_ipa([" ".join(s) for s in sentences])
    result = []
    for words, ipa in zip(sentences, out_s):
        parts = ipa.split()
        if len(parts) != len(words):
            log.info("espeak split mismatch, phonemizing word by word: %s", " ".join(words))
            parts = espeak_ipa(words)
        result.append(parts)
    return result


# Pieces num2words glues together. espeak mis-reads the glued forms (it voices
# the s of "settanta" inside "millenovecentosettantacinque"), so long number
# words are phonemized piece by piece and joined with only the last piece
# keeping primary stress.
_NUM_PIECES = sorted(
    """mille mila milione milioni miliardo miliardi cento uno un una due tre tré quattro
    cinque sei sette otto nove dieci undici dodici tredici quattordici quindici sedici
    diciassette diciotto diciannove venti vent trenta trent quaranta quarant cinquanta
    cinquant sessanta sessant settanta settant ottanta ottant novanta novant""".split(),
    key=len,
    reverse=True,
)
_NUM_SPLIT = re.compile("|".join(_NUM_PIECES))


def split_number_word(word: str) -> list[str] | None:
    pieces, i = [], 0
    while i < len(word):
        m = _NUM_SPLIT.match(word, i)
        if not m:
            return None
        pieces.append(m.group())
        i = m.end()
    return pieces if len(pieces) > 1 else None


def _fix_number_compounds(words: list[WordPhon]) -> None:
    todo = [(w, p) for w in words if w.kind == "number" and (p := split_number_word(w.text.lower()))]
    if not todo:
        return
    ipas = espeak_ipa([" ".join(p) for _, p in todo])
    for (w, _), ipa in zip(todo, ipas):
        parts = ipa.split()
        joined = "".join(x.replace("ˈ", "ˌ") for x in parts[:-1]) + parts[-1]
        w.espeak, w.pron = joined, parse_ipa(joined)


def _decide_stress(w: WordPhon) -> None:
    nuclei = len(w.pron.nuclei())
    if nuclei < 2:
        return
    e = w.pron.stress_from_end()
    if _INNER_ACCENT.search(unicodedata.normalize("NFC", w.text)):
        w.stress_options, w.stress_source = [e] if e else [], "accent"
        return
    lex = [p for p in stress_positions(w.lookup_form) if p <= nuclei]
    if not lex:
        if e:
            w.stress_options, w.stress_source = [e], "espeak"
        return
    w.stress_options, w.stress_source = lex, "lexicon"
    if e in lex:
        if len(lex) > 1:
            w.notes.append(f"stress ambiguous in writing: positions {lex} from end all accepted")
        return
    w.pron.set_stress_from_end(lex[0])
    if e is not None:
        msg = f"stress: espeak={e} lexicon={lex} → using lexicon ({w.pron.ipa()})"
        w.notes.append(msg)
        log.info("%s: %s", w.text, msg)


def g2p(sentences: list[list[tuple[str, int, str]]]) -> list[WordPhon]:
    """sentences: lists of (word, token_index, kind)."""
    ipas = phonemize_words([[w for w, _, _ in s] for s in sentences])
    out: list[WordPhon] = []
    for sent, parts in zip(sentences, ipas):
        for (word, ti, kind), ipa in zip(sent, parts):
            out.append(WordPhon(word, ti, kind, ipa, parse_ipa(ipa)))
    _fix_number_compounds(out)
    for wp in out:
        _decide_stress(wp)
    return out
