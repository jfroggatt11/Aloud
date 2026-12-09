import pytest

from aloud.g2p import g2p, split_number_word
from aloud.lexicon import stress_positions
from aloud.phones import parse_ipa


@pytest.mark.parametrize(
    "ipa, pos",
    [
        ("/kaˈpi.to/", 2),
        ("/ˈka.pi.to/", 3),
        ("/t͡ʃitˈta/", 1),
        ("/ˈma.i/", 1),  # Wiktionary hiatus; espeak writes a diphthong
        ("mˈaj", 1),
        ("pˈɔi", 1),
        ("/ˈma.rjo/", 2),
        ("mˈario", 2),
        ("farmatʃˈiːa", 2),
        ("/aˈɛ.re.o/", 3),
    ],
)
def test_stress_position_from_ipa(ipa, pos):
    assert parse_ipa(ipa).stress_from_end() == pos


def test_geminates_parse_to_one_long_phone():
    for ipa in ("pˈalla", "/ˈpal.la/", "tʃitːˈa", "/ˈɡjat.t͡ʃo/"):
        p = parse_ipa(ipa)
        assert any(ph.long for ph in p.phones), ipa
    assert [ph.sym for ph in parse_ipa("/ˈɡjat.t͡ʃo/").phones] == ["ɡ", "j", "a", "tʃ", "o"]


def test_lexicon_lookup():
    assert stress_positions("città") == [1]
    assert stress_positions("telefono") == [3]
    assert set(stress_positions("capito")) == {2, 3}  # capìto / càpito
    assert set(stress_positions("perdono")) >= {2, 3}  # perdóno / pèrdono
    assert stress_positions("Casa") == [2]


def _one(word):
    return g2p([[(word, 0, "word")]])[0]


def test_ambiguous_word_accepts_all_stresses():
    w = _one("capito")
    assert set(w.stress_options) == {2, 3}


def test_written_accent_forces_stress():
    w = _one("càpito")
    assert w.stress_source == "accent" and w.stress_options == [3]


def test_elided_article_uses_noun_stress():
    w = _one("dell'anno")
    assert w.stress_options == [2] and w.stress_source == "lexicon"


def test_monosyllables_have_no_stress_check():
    assert _one("tre").stress_options == []


def test_number_compounds_are_phonemized_in_pieces():
    assert split_number_word("millenovecentosettantacinque") == ["mille", "nove", "cento", "settanta", "cinque"]
    assert split_number_word("ventuno") == ["vent", "uno"]
    assert split_number_word("casa") is None
    w = g2p([[("millenovecentosettantacinque", 0, "number")]])[0]
    assert "z" not in w.pron.ipa()  # espeak voices the s when the word is glued
    assert w.pron.stress_from_end() == 2  # primary stress on "cinque"
