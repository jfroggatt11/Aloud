"""Offline Italian→English dictionary from the kaikki.org Wiktionary extract.

Built once into a small SQLite file in the cache (``dictionary_it.sqlite``) so
lookups don't need to load the 77 MB extract. Each row is one Wiktionary entry
(word + part of speech): IPA, hyphenation (with the stressed vowel accented,
e.g. ``cà‧pi‧to``), English glosses, and the lemma for inflected forms
(``capito`` → *capire*). :func:`lookup` follows that lemma link one level, so
an inflected form also shows the base word's meaning.
"""

from __future__ import annotations

import gzip
import json
import logging
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache

from .config import CACHE_DIR, KAIKKI_PATH
from .lexicon import download_kaikki

log = logging.getLogger(__name__)

DICT_PATH = CACHE_DIR / "dictionary_it.sqlite"
MAX_SENSES = 6


@dataclass
class Entry:
    word: str
    pos: str
    ipa: list[str] = field(default_factory=list)
    hyphenation: list[str] = field(default_factory=list)
    glosses: list[str] = field(default_factory=list)
    form_of: list[str] = field(default_factory=list)  # lemmas this word is an inflection of
    lemma_glosses: dict[str, list[str]] = field(default_factory=dict)  # filled by lookup()

    def to_json(self) -> dict:
        return {
            "word": self.word, "pos": self.pos, "ipa": self.ipa, "hyphenation": self.hyphenation,
            "glosses": self.glosses, "form_of": self.form_of, "lemma_glosses": self.lemma_glosses,
        }


def _row(entry: dict) -> tuple | None:
    word = entry.get("word", "")
    if not word or entry.get("lang_code") != "it":
        return None
    glosses: list[str] = []
    form_of: list[str] = []
    for s in entry.get("senses", []):
        g = s.get("raw_glosses") or s.get("glosses") or []
        if g:
            text = " ".join(g).replace(": ", ": ", 1)
            if text not in glosses:
                glosses.append(text)
        for f in s.get("form_of", []) or []:
            if f.get("word") and f["word"] not in form_of:
                form_of.append(f["word"])
    if not glosses:
        return None
    ipa = [s["ipa"] for s in entry.get("sounds", []) if s.get("ipa", "").startswith("/")]
    hyph = ["‧".join(h["parts"]) if len(h.get("parts", [])) > 1 else "".join(h.get("parts", []))
            for h in entry.get("hyphenations", []) or []]
    hyph = [h for h in hyph if h] or list(entry.get("hyphenation", []) or [])
    return (word, word.lower(), entry.get("pos", ""), json.dumps(sorted(set(ipa)), ensure_ascii=False),
            json.dumps(hyph, ensure_ascii=False), json.dumps(glosses[:MAX_SENSES], ensure_ascii=False),
            json.dumps(form_of, ensure_ascii=False))


def build_dictionary() -> int:
    """(Re)build the SQLite dictionary from the kaikki extract. Returns the number of entries."""
    download_kaikki()
    DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = DICT_PATH.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.execute("CREATE TABLE entries (word TEXT, lower TEXT, pos TEXT, ipa TEXT, hyph TEXT, glosses TEXT, form_of TEXT)")
    n = 0
    batch: list[tuple] = []
    with gzip.open(KAIKKI_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            row = _row(json.loads(line))
            if row:
                batch.append(row)
            if len(batch) >= 5000:
                con.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?)", batch)
                n += len(batch)
                batch = []
    con.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?)", batch)
    n += len(batch)
    con.execute("CREATE INDEX idx_lower ON entries(lower)")
    con.commit()
    con.close()
    tmp.rename(DICT_PATH)
    _connect.cache_clear()
    return n


@lru_cache(maxsize=1)
def _connect() -> sqlite3.Connection:
    if not DICT_PATH.exists():
        log.warning("Building offline dictionary (one-off, about a minute) at %s", DICT_PATH)
        build_dictionary()
    return sqlite3.connect(DICT_PATH, check_same_thread=False)


def _query(word: str) -> list[Entry]:
    rows = _connect().execute(
        "SELECT word, pos, ipa, hyph, glosses, form_of FROM entries WHERE lower = ?", (word.lower(),)
    ).fetchall()
    # Exact-case matches first (so "Roma" before "roma"), then the rest.
    rows.sort(key=lambda r: r[0] != word)
    return [Entry(r[0], r[1], json.loads(r[2]), json.loads(r[3]), json.loads(r[4]), json.loads(r[5])) for r in rows]


def lookup(word: str) -> list[Entry]:
    """All entries for `word` (case-insensitive), with lemma meanings for inflected forms.

    A contracted form (``l'amico``, ``dell'anno``) is looked up by the part
    after the apostrophe.
    """
    for apo in ("'", "’"):
        if apo in word:
            word = word.rsplit(apo, 1)[1]
    entries = _query(word)
    for e in entries:
        for lemma in e.form_of[:2]:
            glosses = [g for le in _query(lemma) if not le.form_of for g in le.glosses]
            if glosses:
                e.lemma_glosses[lemma] = glosses[:MAX_SENSES]
    return entries


def hyphenations(word: str) -> list[str]:
    """Wiktionary hyphenations of `word`, e.g. ``['cà‧pi‧to', 'ca‧pì‧to']``."""
    out: list[str] = []
    for e in _query(word):
        for h in e.hyphenation:
            if h not in out:
                out.append(h)
    return out
