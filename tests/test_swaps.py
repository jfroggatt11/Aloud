from types import SimpleNamespace as NS

from aloud.phones import Pron, espeak_string, parse_ipa
from aloud.swaps import sound_swaps, stress_rows, suggest


def swaps(ipa, word):
    return {(s.category, espeak_string(Pron(s.phones))) for s in sound_swaps(parse_ipa(ipa).phones, word)}


def test_swaps_are_mistakes_aloud_has_a_category_for():
    assert ("soft_hard_c", "kˈena") in swaps("tʃˈena", "cena")
    assert ("gn", "tʃˈeɲɲa") in swaps("tʃˈena", "cena")
    assert ("gli", "pˈaʎa") in swaps("pˈala", "pala")
    assert ("geminate", "fˈatːo") in swaps("fˈato", "fato")
    assert ("sc", "pˈeske") in swaps("pˈeʃe", "pesce")
    assert ("z_voicing", "tsˈɛro") in swaps("dzˈɛro", "zero")
    # hard c read where [tʃ] is expected; but "chasa" said for "casa" is not something Aloud looks for
    assert ("soft_hard_c", "tʃˈaza") in swaps("kˈaza", "casa")
    assert not any(c == "soft_hard_c" for c, _ in swaps("tʃˈao", "ciao"))


def test_swaps_leave_the_word_untouched():
    phones = parse_ipa("tʃˈena").phones
    sound_swaps(phones, "cena")
    assert espeak_string(Pron(phones)) == "tʃˈena"


def test_no_vowel_swaps_in_function_words():
    assert not any(c == "vowel" for c, _ in swaps("dˈella", "della"))


def test_stress_swaps_skip_suspects_and_keep_unclear():
    from aloud.score_stress import FEATURES, StressResult, Syllable

    def word(i, verdict, expected=(2,)):
        syl = [Syllable(k, 0, 0, 0.1, None, 0, dict.fromkeys(FEATURES, 0.0) | {"dur": d}) for k, d in enumerate((0.0, 9.0, 0.0))]
        return StressResult(i, True, list(expected), verdict=verdict, syllables=syl)

    a = NS(words=[NS(wp=NS(text=t)) for t in ("a", "b", "c", "d")])
    res = [word(0, "ok"), word(1, "wrong"), word(2, "unclear"), word(3, "ok")]
    swapped, recorded = stress_rows(a, res, skip={3})
    assert [(r["word"], r["claimed"], r["verdict"]) for r in swapped] == [
        ("a", 1, "wrong"), ("a", 3, "wrong"), ("c", 1, "unclear"), ("c", 3, "unclear")]
    assert [r["word"] for r in recorded] == ["a", "b", "c"]
    assert res[0].expected == [2] and res[0].verdict == "ok"


def test_suggested_threshold_allows_one_percent():
    margins = [-5.0, -3.0] + [1.0] * 198
    assert suggest(margins, 200) == 0.0  # 2 of 200 may be flagged, and they are the only losses
    assert suggest(margins, 99) == 5.01  # under 100 words: none may be flagged
