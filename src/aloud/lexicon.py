"""Italian stress lexicon built from English Wiktionary (kaikki.org extract).

WikiPron's published Italian data has stress marks stripped, so we read
Wiktionary's IPA directly from the kaikki.org dump instead. For every word we
store the set of attested stress positions (counted in syllables from the end
of the word), e.g. ``capito -> {1, 2, 3}`` for capitò / capìto / càpito.
"""

from __future__ import annotations

import gzip
import json
import logging
import urllib.request
from functools import lru_cache

from .config import KAIKKI_PATH, KAIKKI_URL, LEXICON_PATH
from .phones import parse_ipa

log = logging.getLogger(__name__)


def download_kaikki() -> None:
    if KAIKKI_PATH.exists():
        return
    KAIKKI_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.warning("Downloading Wiktionary extract (~77 MB) to %s", KAIKKI_PATH)
    tmp = KAIKKI_PATH.with_suffix(".part")
    urllib.request.urlretrieve(KAIKKI_URL, tmp)
    tmp.rename(KAIKKI_PATH)


def build_lexicon() -> dict[str, list[int]]:
    download_kaikki()
    stress: dict[str, set[int]] = {}
    with gzip.open(KAIKKI_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            word = entry.get("word", "")
            if not word or " " in word or entry.get("lang_code") != "it":
                continue
            for snd in entry.get("sounds", []):
                ipa = snd.get("ipa")
                if not ipa or not ipa.startswith("/"):
                    continue  # skip [phonetic] and regional transcriptions
                pos = parse_ipa(ipa).stress_from_end()
                if pos is not None:
                    stress.setdefault(word.lower(), set()).add(pos)
    lex = {w: sorted(p) for w, p in stress.items()}
    LEXICON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(LEXICON_PATH, "wt", encoding="utf-8") as f:
        json.dump(lex, f, ensure_ascii=False)
    return lex


@lru_cache(maxsize=1)
def load_lexicon() -> dict[str, list[int]]:
    if not LEXICON_PATH.exists():
        return build_lexicon()
    with gzip.open(LEXICON_PATH, "rt", encoding="utf-8") as f:
        return json.load(f)


def stress_positions(word: str) -> list[int]:
    return load_lexicon().get(word.lower(), [])
