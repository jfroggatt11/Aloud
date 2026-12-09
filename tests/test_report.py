"""Syllabified display, finding explanations, offline dictionary."""

import pytest

from aloud.phones import parse_ipa
from aloud.score_sounds import PhoneScore
from aloud.syllables import syllabify


@pytest.mark.parametrize(
    "word, ipa, expected",
    [
        ("capito", "/ˈka.pi.to/", "cà-pi-to"),
        ("capito", "/kaˈpi.to/", "ca-pì-to"),
        ("pesca", "/ˈpes.ka/", "pé-sca"),  # closed e: acute
        ("pesca", "/ˈpɛs.ka/", "pè-sca"),  # open e: grave
        ("bello", "/ˈbɛl.lo/", "bèl-lo"),  # doubles split
        ("acqua", "/ˈak.kwa/", "àc-qua"),
        ("pasta", "/ˈpas.ta/", "pà-sta"),  # s + consonant opens the syllable
        ("capra", "/ˈka.pra/", "cà-pra"),  # stop + r stays together
        ("parte", "/ˈpar.te/", "pàr-te"),
        ("ciliegia", "/t͡ʃiˈljɛ.d͡ʒa/", "ci-liè-gia"),  # silent i in "gia"
        ("figlio", "/ˈfiʎ.ʎo/", "fì-glio"),
        ("sogno", "/ˈsoɲ.ɲo/", "só-gno"),
        ("paura", "/paˈu.ra/", "pa-ù-ra"),  # stressed u: hiatus
        ("aiuola", "/aˈjwɔ.la/", "a-iuò-la"),
        ("città", "/t͡ʃitˈta/", "cit-tà"),  # written accent kept
        ("Roma", "/ˈro.ma/", "Ró-ma"),
    ],
)
def test_syllabify(word, ipa, expected):
    assert syllabify(word, parse_ipa(ipa)).text == expected


def test_syllabify_monosyllable_has_no_added_accent():
    assert syllabify("tre", parse_ipa("/ˈtre/")).text == "tre"
    assert syllabify("più", parse_ipa("/ˈpju/")).text == "più"


def test_syllabify_contraction():
    assert syllabify("l'amico", parse_ipa("/laˈmi.ko/")).text == "l'a-mì-co"


def test_syllabify_gives_up_on_mismatch():
    assert syllabify("casa", parse_ipa("/ˈpi.no/")) is None


def test_explanations():
    from aloud.report_html import explain

    p = PhoneScore(0, "tʃ", heard_as="k", category="soft_hard_c", severity="error")
    assert "[tʃ]" in explain(p) and "[k]" in explain(p)
    p = PhoneScore(0, "ʎ", heard_as="ɡl", category="gli", severity="error")
    assert "hard [ɡ]" in explain(p)
    p = PhoneScore(0, "k", heard_as="kk", category="info_raddoppiamento", severity="info")
    assert "“a”" in explain(p, prev_word="a") and "not a mistake" in explain(p)


def _dictionary_available() -> bool:
    from aloud.dictionary import DICT_PATH

    return DICT_PATH.exists()


@pytest.mark.skipif(not _dictionary_available(), reason="offline dictionary not built (aloud build-lexicon)")
def test_dictionary_lookup():
    from aloud.dictionary import hyphenations, lookup

    entries = lookup("capito")
    assert {"capire", "capitare"} <= {lemma for e in entries for lemma in e.lemma_glosses}
    assert "cà‧pi‧to" in hyphenations("capito")
    assert any("friend" in g for e in lookup("l'amico") for g in e.glosses)
    assert lookup("xqzzy") == []
