"""Restart-aware alignment, word boundaries, reference word spans, stress messages."""

import numpy as np

from aloud.align import forced_align
from aloud.pipeline import _refine_bounds
from aloud.reference import _word_spans

BLANK = 0


def _logp(frames: list[int], vocab: int = 6) -> np.ndarray:
    """Emissions that clearly say `frames` (token id per frame, 0 = blank)."""
    lp = np.full((len(frames), vocab), np.log(0.01 / (vocab - 1)))
    for t, k in enumerate(frames):
        lp[t, k] = np.log(0.99)
    return lp


# word 0 = tokens 1 2, word 1 = tokens 3 4, word 2 = token 5
TARGETS, STARTS = [1, 2, 3, 4, 5], [0, 2, 4]


def test_clean_reading_has_no_restart():
    lp = _logp([0, 1, 1, 0, 2, 0, 3, 0, 4, 4, 0, 5, 0])
    al = forced_align(lp, TARGETS, BLANK, word_starts=STARTS)
    assert al.restarts == []
    assert not al.abandoned.any()


def test_restarted_word_scores_last_try():
    # "1 2 3 | 1 2 3 4 5": the reader restarted from word 0 after saying the start of word 1
    frames = [0, 1, 0, 2, 0, 3, 3, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0]
    al = forced_align(_logp(frames), TARGETS, BLANK, word_starts=STARTS)
    assert len(al.restarts) == 1
    t, from_tok, to_word = al.restarts[0]
    assert to_word == 0 and from_tok in (2, 3)
    # Final spans are in the second try; the first try's frames are abandoned.
    assert al.spans[0][0] >= 9 and al.spans[2][0] >= 13
    assert al.abandoned[1:7].all() and not al.abandoned[9:].any()


def test_restarts_can_be_disabled():
    frames = [0, 1, 0, 2, 0, 3, 3, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0]
    al = forced_align(_logp(frames), TARGETS, BLANK)
    assert al.restarts == [] and not al.abandoned.any()


def test_refine_bounds_cuts_at_pause_and_valley():
    hop = 0.005
    db = np.full(400, -20.0)  # 2 s of speech-level energy
    db[100:160] = -80  # a pause 0.5–0.8 s
    db[270] = -45  # a valley at 1.35 s
    spikes = [(0.1, 0.4), (0.9, 1.2), (1.5, 1.8)]
    (s0, e0), (s1, e1), (s2, e2) = _refine_bounds(db, spikes, [])
    assert abs(e0 - 0.5) < 2 * hop  # ends where the pause starts
    assert abs(s1 - 0.8) < 2 * hop  # starts where speech resumes
    assert abs(e1 - 1.35) < 2 * hop and abs(s2 - 1.35) < 2 * hop  # connected speech: the valley


def test_reference_word_spans_from_piper_alignment():
    sr = 1000
    align = [("^", 100), ("k", 50), ("ˈ", 10), ("a", 80), (" ", 30), ("b", 40), ("ɛ", 60), (".", 120), ("$", 50)]
    spans = _word_spans(align, 2, sr)
    assert spans == [(0.1, 0.24), (0.27, 0.37)]
    assert _word_spans(align, 3, sr) is None  # count mismatch: no spans rather than wrong ones


def test_stress_message_says_what_to_do():
    from aloud.report_html import stress_message
    from aloud.score_stress import StressResult, Syllable

    syl = [Syllable(i, 0, 0, 0, None, 0) for i in range(4)]
    st = StressResult(0, True, expected=[2], heard=4, margin=0.9, verdict="listen", syllables=syl)
    msg = stress_message(st, ["li", "bre", "rì", "a"], 2)
    assert "li-bre-RÌ-a" in msg and "LI-bre-rì-a" in msg
    st.verdict = "wrong"
    assert stress_message(st, ["li", "bre", "rì", "a"], 2).startswith("Put the stress on “rì”")


def test_reference_check_withholds_unreliable_verdicts():
    from aloud.score_stress import StressResult, check_with_reference

    def run():
        return [StressResult(0, True, expected=[2], heard=4, verdict="listen"),
                StressResult(1, True, expected=[2], heard=3, verdict="wrong"),
                StressResult(2, False)]

    voice_a = [StressResult(0, True, expected=[2], heard=4),  # misjudged on both voices: withhold
               StressResult(1, True, expected=[2], heard=3),  # misjudged on one voice only: keep
               StressResult(2, False)]
    voice_b = [StressResult(0, True, expected=[2], heard=3),
               StressResult(1, True, expected=[2], heard=2),
               StressResult(2, False)]
    yours = run()
    assert check_with_reference(yours, [voice_a, voice_b]) == 1
    assert [s.verdict for s in yours] == ["unclear", "wrong", "unchecked"]
    yours = run()
    assert check_with_reference(yours, [voice_a[:2]]) == 0  # different word lists: no cross-check


def test_substitution_named_instead_of_short_geminate():
    from aloud.score_sounds import PhoneScore, _name_substitutions

    ps = [PhoneScore(0, "e"), PhoneScore(1, "tt", category="geminate", severity="error", heard_as="t"),
          PhoneScore(2, "a"), PhoneScore(3, "kk", category="geminate", severity="error", heard_as="k")]
    ops = [("match", "e", "e"), ("ins", "", "h"), ("sub", "tː", "s"), ("match", "a", "a"), ("sub", "kː", "k")]
    _name_substitutions(ps, ops)
    assert (ps[1].category, ps[1].heard_as) == ("other", "s")  # settanta read as sessanta
    assert (ps[3].category, ps[3].heard_as) == ("geminate", "k")  # just short: stays a geminate error


def test_stressed_vowel_flagged_when_both_checks_agree():
    from aloud.phones import Phone
    from aloud.score_sounds import PhoneScore, _agreeing_stressed_vowels

    phones = [Phone("k"), Phone("o"), Phone("ɔ", stress=1), Phone("a", stress=1)]
    ps = [PhoneScore(0, "k"), PhoneScore(1, "o", by_category={"vowel": -5.0}),
          PhoneScore(2, "ɔ", by_category={"vowel": -4.1}), PhoneScore(3, "a", by_category={"vowel": -1.0})]
    for p in ps[1:]:
        p._labels["vowel"] = "a" if p.ipa != "a" else "e"
    ops = [("match", "k", "k"), ("sub", "o", "a"), ("sub", "ɔ", "a"), ("sub", "a", "e")]
    _agreeing_stressed_vowels(ps, phones, ops)
    assert [p.severity for p in ps] == ["ok", "ok", "error", "ok"]  # unstressed and weak losses stay ok
    assert ps[2].heard_as == "a"


def test_heard_pron_swaps_sounds_and_moves_stress():
    from types import SimpleNamespace as NS

    from aloud.phones import espeak_string, parse_ipa
    from aloud.reference import heard_pron

    ok = NS(severity="ok", heard_as=None, category=None)
    pron = parse_ipa("komprˈɔ")
    ps = [ok] * 5 + [NS(severity="error", heard_as="a", category="vowel")]
    assert espeak_string(heard_pron(pron, ps)) == "komprˈa"
    assert espeak_string(pron) == "komprˈɔ"  # the expected word is untouched

    pron = parse_ipa("sˈɛtte")
    ps = [ok, ok, NS(severity="error", heard_as="s", category="other"), ok]
    assert espeak_string(heard_pron(pron, ps)).replace("ː", "s") in ("sˈɛsse", "sˈɛss")  # "tt" heard as "s": "ss"

    pron = parse_ipa("libreˈria")
    stress = NS(verdict="wrong", heard=4, expected=[2])
    assert heard_pron(pron, [ok] * len(pron.phones), stress).stress_from_end() == 4
    assert pron.stress_from_end() == 2
    assert heard_pron(pron, [ok] * len(pron.phones)) is None
