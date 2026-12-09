import numpy as np

from aloud.g2p import _regroup
from aloud.phones import parse_ipa
from aloud.score_sounds import closure_duration, competitors, needleman_wunsch


def cats(ipa: str, i: int, word: str = "x") -> dict[str, str]:
    return {c.label: c.category for c in competitors(parse_ipa(ipa).phones, i, word)}


def test_soft_hard_competitors():
    assert cats("tʃˈena", 0)["k"] == "soft_hard_c"
    assert cats("kjˈɛza", 0)["tʃ"] == "soft_hard_c"  # chiesa: k before j
    assert "tʃ" not in cats("kˈaza", 0)  # casa: k before a is never soft
    assert cats("dʒelˈato", 0)["ɡ"] == "soft_hard_g"


def test_gli_gn_sc_competitors():
    assert cats("fˈiʎo", 2)["lj"] == "gli"
    assert cats("sˈoɲɲo", 2)["n"] == "gn"
    assert cats("pˈeʃe", 2)["sk"] == "sc"
    assert cats("skjˈɛna", 0)["ʃ"] == "sc"  # schiena read as sciena


def test_regional_variation_is_info_only():
    c = competitors(parse_ipa("kˈɔsta").phones, 1, "costa")
    oc = [x for x in c if x.label == "o"][0]
    assert oc.info and oc.category == "info_open_closed"
    s = [x for x in competitors(parse_ipa("kˈaza").phones, 2, "casa") if x.label == "s"][0]
    assert s.info


def test_function_words_skip_vowel_quality():
    assert not [c for c in competitors(parse_ipa("di").phones, 1, "di") if c.category == "vowel"]
    assert [c for c in competitors(parse_ipa("vˈino").phones, 1, "vino") if c.category == "vowel"]


def test_needleman_wunsch():
    ops = needleman_wunsch(["tʃ", "i", "tː", "a"], ["ʃ", "i", "t", "a"])
    assert [o[0] for o in ops] == ["sub", "match", "sub", "match"]
    ops = needleman_wunsch(["a", "v", "e", "v", "a"], ["v", "e", "v", "a"])
    assert ops[0] == ("del", "a", "")


def test_closure_duration_measures_the_dip():
    db = np.full(200, -10.0)  # 1 s at 5 ms hop
    db[80:120] = -50.0  # 200 ms silence between two vowels
    assert abs(closure_duration(db, 0.3, 0.7) - 0.2) < 0.011
    db[80:120] = -10.0
    db[95:105] = -50.0  # 50 ms
    assert abs(closure_duration(db, 0.3, 0.7) - 0.05) < 0.011


def test_regroup_espeak_compound_split():
    parts = ["stˌa", "sˈera", "la", "tʃˈena"]
    iso = ["stˌasˈera", "lˈa", "tʃˈena"]
    assert _regroup(parts, iso) == ["stˌasˈera", "la", "tʃˈena"]
