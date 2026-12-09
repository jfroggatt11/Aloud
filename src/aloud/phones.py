"""Phone inventory and IPA parsing shared by g2p, alignment and scoring.

Two spellings of each phone are kept:

* ``esym`` – the symbol exactly as espeak-ng wrote it. The recognition model was
  trained on espeak-ng output, so this is what we align against.
* ``sym``  – a cleaned-up Italian phone used for display and comparison
  (espeak's unstressed final ``ɪ``/``ʊ`` become ``i``/``u``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

PRIMARY, SECONDARY, LENGTH = "ˈ", "ˌ", "ː"
NONSYLLABIC = "̯"  # combining inverted breve: i̯
TIE = "͡"  # t͡ʃ

VOWELS = set("aeiouɛɔɪʊəɐ")
AFFRICATES = ("tʃ", "dʒ", "ts", "dz")
# espeak-only variants folded to the Italian phone they stand for.
CANONICAL = {"ɪ": "i", "ʊ": "u", "g": "ɡ", "ɾ": "r"}


@dataclass
class Phone:
    esym: str
    long: bool = False  # geminate consonant / long vowel
    stress: int = 0  # 0 none, 1 primary, 2 secondary
    glide: bool = False  # vowel letter that is not a syllable nucleus
    long_style: str = ""  # "double" (ll) or "mark" (tː), as espeak wrote it

    @property
    def sym(self) -> str:
        return CANONICAL.get(self.esym, self.esym)

    @property
    def is_vowel(self) -> bool:
        return self.esym[0] in VOWELS and not self.glide

    def ipa(self, with_stress: bool = True) -> str:
        s = self.sym
        if self.long:
            s = s + s if not self.is_vowel and len(s) == 1 else s + LENGTH
        if with_stress and self.stress == 1:
            s = PRIMARY + s
        return s


@dataclass
class Pron:
    phones: list[Phone] = field(default_factory=list)

    def ipa(self, with_stress: bool = True) -> str:
        return "".join(p.ipa(with_stress) for p in self.phones)

    def nuclei(self) -> list[int]:
        return [i for i, p in enumerate(self.phones) if p.is_vowel]

    def stress_from_end(self) -> int | None:
        """1 = last syllable stressed, 2 = penultimate, ... None if unstressed."""
        nuc = self.nuclei()
        for k, i in enumerate(nuc):
            if self.phones[i].stress == 1:
                return len(nuc) - k
        return None

    def set_stress_from_end(self, pos: int) -> None:
        nuc = self.nuclei()
        if not 1 <= pos <= len(nuc):
            raise ValueError(f"stress position {pos} out of range for {self.ipa()}")
        for p in self.phones:
            if p.stress == 1:
                p.stress = 0
        self.phones[nuc[len(nuc) - pos]].stress = 1


def parse_ipa(text: str) -> Pron:
    """Parse espeak-ng or Wiktionary IPA for one word into phones.

    Handles stress marks, length marks, doubled consonants (merged into one
    long phone), affricates with or without tie bars, Wiktionary syllable dots
    and the non-syllabic diacritic.
    """
    s = text.strip().strip("/[]").replace(TIE, "").replace("‿", "")
    phones: list[Phone] = []
    boundary_after: set[int] = set()  # syllable dot after phone index
    stress = 0
    i = 0
    while i < len(s):
        c = s[i]
        if c == PRIMARY:
            stress = 1
        elif c == SECONDARY:
            stress = max(stress, 2) if stress != 1 else 1
        elif c == ".":
            if phones:
                boundary_after.add(len(phones) - 1)
        elif c == LENGTH:
            if phones:
                phones[-1].long = True
                phones[-1].long_style = "mark"
        elif c == NONSYLLABIC:
            if phones:
                phones[-1].glide = True
        elif c in " -'ʼ" or ord(c) in (0x0329, 0x0303, 0x031E, 0x031D, 0x0320):
            pass  # word joins / rare diacritics we do not model
        else:
            sym = c
            if s[i : i + 2] in AFFRICATES:
                sym = s[i : i + 2]
                i += 1
            ph = Phone(sym)
            if sym[0] in VOWELS:
                # Wiktionary puts the stress mark at syllable start, espeak just
                # before the vowel: either way it belongs to the next vowel.
                ph.stress, stress = stress, 0
            prev = phones[-1] if phones else None
            # "ll" in espeak, "l.l" in Wiktionary: one long consonant.
            if prev is not None and prev.esym == sym and sym[0] not in VOWELS:
                prev.long = True
                prev.long_style = "double"
                boundary_after.discard(len(phones) - 1)
            elif prev is not None and sym in AFFRICATES and prev.esym == sym[0] and not prev.long:
                # Wiktionary "t.t͡ʃ" = long tʃ
                prev.esym, prev.long, prev.long_style = sym, True, "double"
                boundary_after.discard(len(phones) - 1)
            else:
                phones.append(ph)
        i += 1
    _mark_glides(phones, boundary_after)
    return Pron(phones)


def _mark_glides(phones: list[Phone], boundary_after: set[int]) -> None:
    """Unstressed i/u next to another vowel counts as a glide.

    Applied identically to espeak and Wiktionary IPA (ignoring Wiktionary's
    syllable dots, which write "mai" as /ˈma.i/), so that stress positions
    counted from the end of the word are comparable between the two.
    """
    def vowelish(j: int) -> bool:
        return 0 <= j < len(phones) and phones[j].esym[0] in VOWELS

    for j, p in enumerate(phones):
        if p.glide or p.stress or p.sym not in ("i", "u"):
            continue
        left = vowelish(j - 1)
        right = vowelish(j + 1)
        if left or right:
            p.glide = True
    # Two glides in a row (e.g. espeak "kontˈinʊi"): keep the first as a nucleus.
    for j in range(1, len(phones)):
        if phones[j].glide and phones[j - 1].glide and phones[j - 1].esym[0] in VOWELS:
            phones[j - 1].glide = False


def espeak_string(pron: Pron) -> str:
    """Render phones back to espeak-style IPA (for Piper's [[ ]] input)."""
    out = []
    for p in pron.phones:
        s = p.esym
        if p.long:
            s = s + s if p.long_style == "double" else s + LENGTH
        out.append((PRIMARY if p.stress == 1 else "") + s)
    return "".join(out)


def move_stress(ipa: str, pos_from_end: int) -> str:
    pron = parse_ipa(ipa)
    pron.set_stress_from_end(pos_from_end)
    return espeak_string(pron)
