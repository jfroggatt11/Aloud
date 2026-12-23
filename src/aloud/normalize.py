"""Split a passage into tokens and expand numbers into Italian words.

Every token keeps its character span in the original text, so scores computed
on expanded words ("mille", "novecento", ...) can be reported back on "1975".
Numbers often have more than one correct reading (``14:30`` → "quattordici e
trenta" / "quattordici e mezza"), so a number token carries a list of
variants; the pipeline later picks the one that best matches the audio.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from num2words import num2words

MONTHS = [
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
]
TIME_CUES = {"ore", "alle", "dalle", "le", "entro", "verso", "fino", "tra", "fra", "per"}

_NUM = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?"
_MASTER = re.compile(
    rf"""
    (?P<date>\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b)
  | (?P<time>\b(?:[01]?\d|2[0-3])[:.][0-5]\d\b(?![.,]\d))
  | (?P<cur_pre>€\s?(?:{_NUM}))
  | (?P<cur_post>(?:{_NUM})\s?(?:€|euro\b))
  | (?P<pct>(?:{_NUM})\s?%)
  | (?P<deg>\d+(?:,\d+)?\s?°\s?C\b)
  | (?P<ord>\b\d+[º°ª])
  | (?P<apos_year>['’]\d{{2,3}}\b)
  | (?P<num>(?:{_NUM}))
  | (?P<word>[^\W\d_]+(?:['’][^\W\d_]+)*['’]?)
    """,
    re.VERBOSE,
)
ELIDED = re.compile(r"[cdlmnstv]'", re.IGNORECASE)  # an article or clitic cut off before a number
_ROMAN = re.compile(r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")


@dataclass
class Token:
    index: int
    text: str
    start: int
    end: int
    kind: str  # "word" | "number"
    variants: list[list[str]]  # each variant is a list of words to say

    @property
    def words(self) -> list[str]:
        return self.variants[0]


# ---------------------------------------------------------------- readings


def _w(s: str) -> list[str]:
    return s.split()


def cardinal(n: int) -> str:
    return num2words(n, lang="it")


def cardinal_variants(n: int) -> list[list[str]]:
    """'ventuno' / 'ventun' / 'ventuna' – all fine before a noun."""
    base = cardinal(n)
    out = [_w(base)]
    if base.endswith("uno"):
        out.append(_w(base[:-3] + "un"))
        out.append(_w(base[:-3] + "una"))
    return out


def ordinal(n: int, feminine: bool = False) -> str:
    s = num2words(n, lang="it", to="ordinal")
    return s[:-1] + "a" if feminine and s.endswith("o") else s


def _parse_num(s: str) -> tuple[int, str | None]:
    """'1.500,25' -> (1500, '25'); '3' -> (3, None)."""
    s = s.replace(".", "")
    if "," in s:
        i, f = s.split(",", 1)
        return int(i or 0), f
    return int(s), None


def _fraction_words(frac: str) -> list[str]:
    """Italians read '3,05' as 'tre virgola zero cinque'."""
    lead = len(frac) - len(frac.lstrip("0"))
    rest = frac.lstrip("0")
    return ["zero"] * lead + (_w(cardinal(int(rest))) if rest else [])


def number_variants(s: str) -> list[list[str]]:
    n, frac = _parse_num(s)
    if frac is None:
        return cardinal_variants(n)
    return [_w(cardinal(n)) + ["virgola"] + _fraction_words(frac)]


def euro_variants(amount: str) -> list[list[str]]:
    n, frac = _parse_num(amount)
    cents = int((frac or "0").ljust(2, "0")[:2])
    euros = ["un", "euro"] if n == 1 else _w(cardinal(n)) + ["euro"]
    if not cents:
        out = [euros]
        if cardinal(n).endswith("uno") and n != 1:
            out.append(_w(cardinal(n)[:-3] + "un") + ["euro"])
        return out
    c = _w(cardinal(cents))
    if n == 0:
        return [c + ["centesimi"], ["zero", "euro", "e"] + c]
    return [
        euros + ["e"] + c,
        euros + ["e"] + c + ["centesimi"],
        euros + c,
        _w(cardinal(n)) + ["e"] + c,
        _w(cardinal(n)) + ["virgola"] + _fraction_words(frac or "0") + ["euro"],
    ]


def time_variants(h: int, m: int) -> list[list[str]]:
    hours = [_w(cardinal(h))] + ([["una"]] if h == 1 else [])
    out: list[list[str]] = []
    for hw in hours:
        if m == 0:
            out += [hw, hw + ["in", "punto"]]
            continue
        out.append(hw + ["e"] + _w(cardinal(m)))
        if m == 30:
            out += [hw + ["e", "mezza"], hw + ["e", "mezzo"]]
        elif m == 15:
            out.append(hw + ["e", "un", "quarto"])
        elif m == 45:
            out.append(hw + ["e", "tre", "quarti"])
    return out


def roman_value(s: str) -> int | None:
    if not s or not _ROMAN.match(s):
        return None
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = vals[a]
        total += -v if b != " " and vals.get(b, 0) > v else v
    return total or None


# ---------------------------------------------------------------- tokenize


def _prev_word(text: str, start: int) -> tuple[str, bool]:
    """Previous word and whether sentence punctuation separates it from us."""
    m = re.search(r"([^\W\d_]+)([^\w]*)$", text[:start])
    if not m:
        return "", True
    return m.group(1), bool(re.search(r"[.!?;:]", m.group(2)))


def _next_word(text: str, end: int) -> str:
    m = re.match(r"\W*([^\W\d_]+\.?)", text[end:])
    return m.group(1) if m else ""


def normalize(text: str) -> list[Token]:
    text = text.replace("’", "'")
    tokens: list[Token] = []
    for m in _MASTER.finditer(text):
        kind = m.lastgroup
        s = m.group()
        variants: list[list[str]] | None = None
        if kind == "word":
            val = roman_value(s) if s.isupper() else None
            prev, sep = _prev_word(text, m.start())
            nxt = _next_word(text, m.end()).lower()
            if val and (nxt.startswith("secol") or nxt == "sec." or (prev[:1].isupper() and not sep and (len(s) > 1 or s in "VX"))):
                variants = [_w(ordinal(val))]
            else:
                # "l'8": keep the apostrophe on a lone consonant, or it reads as the letter's name ("elle")
                said = s if ELIDED.fullmatch(s) else s.rstrip("'") or s
                tokens.append(Token(len(tokens), s, m.start(), m.end(), "word", [[said]]))
                continue
        elif kind == "date":
            d, mo, y = (int(x) for x in s.split("/"))
            if not (1 <= mo <= 12):
                variants = [sum((number_variants(p)[0] for p in s.split("/")), [])]
            else:
                if y < 100:
                    y += 2000 if y < 50 else 1900
                days = [["primo"], ["uno"]] if d == 1 else [_w(cardinal(d))]
                variants = [dw + [MONTHS[mo - 1]] + _w(cardinal(y)) for dw in days]
        elif kind == "time":
            h, mi = (int(x) for x in re.split(r"[:.]", s))
            if ":" not in s and _prev_word(text, m.start())[0].lower() not in TIME_CUES:
                variants = number_variants(s.replace(".", ","))  # "14.30" not after "ore": decimal
            else:
                variants = time_variants(h, mi)
        elif kind == "cur_pre":
            variants = euro_variants(s.lstrip("€").strip())
        elif kind == "cur_post":
            variants = euro_variants(re.sub(r"\s?(€|euro)$", "", s))
        elif kind == "pct":
            variants = [v + ["per", "cento"] for v in number_variants(s.rstrip("%").strip())[:1]]
        elif kind == "deg":
            variants = [v + ["gradi"] for v in number_variants(re.sub(r"\s?°\s?C$", "", s))[:1]]
        elif kind == "ord":
            n = int(s[:-1])
            variants = [_w(ordinal(n, feminine=s.endswith("ª")))]
        elif kind == "apos_year":
            variants = [_w(cardinal(int(s[1:])))]
        elif kind == "num":
            variants = number_variants(s)
        assert variants, (kind, s)
        tokens.append(Token(len(tokens), s, m.start(), m.end(), "number", variants))
    return tokens


def spoken_text(text: str) -> str:
    """The passage with every number replaced by its first reading (for TTS)."""
    out, pos = [], 0
    text = text.replace("’", "'")
    for t in normalize(text):
        out.append(text[pos : t.start])
        out.append(" ".join(t.words) if t.kind == "number" else text[t.start : t.end])
        pos = t.end
    out.append(text[pos:])
    return "".join(out)
