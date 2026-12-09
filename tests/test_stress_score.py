import numpy as np

from aloud.score_stress import FEATURES, StressResult, Syllable, decide, fit_weights


def _word(values, expected):
    sylls = [Syllable(0, 0, 0, 0.1, None, 0, {f: (v if f == "dur" else 0.0) for f in FEATURES}) for v in values]
    return StressResult(0, True, expected, syllables=sylls)


def cfg(threshold=0.5):
    return {"weights": {f: (1.0 if f == "dur" else 0.0) for f in FEATURES}, "threshold": threshold}


def test_decide_ok_wrong_unsure():
    # positions are counted from the end: [2] = penultimate
    assert decide([_word([0.0, 1.0, 0.0], [2])], cfg())[0].verdict == "ok"
    r = decide([_word([1.0, 0.0, 0.0], [2])], cfg())[0]
    assert r.verdict == "wrong" and r.heard == 3 and r.margin == 1.0
    assert decide([_word([0.3, 0.0, 0.0], [2])], cfg())[0].verdict == "unsure"


def test_any_accepted_stress_is_fine():
    # capito: càpito and capìto both accepted
    assert decide([_word([1.0, 0.0, 0.0], [2, 3])], cfg())[0].verdict == "ok"


def test_fit_weights_finds_the_informative_feature():
    rng = np.random.default_rng(0)
    words, targets = [], []
    for _ in range(200):
        n = int(rng.integers(2, 5))
        t = int(rng.integers(0, n))
        sylls = [{f: float(rng.normal()) for f in FEATURES} for _ in range(n)]
        sylls[t]["dur"] += 2.0
        words.append(sylls)
        targets.append(t)
    w = fit_weights(words, targets)
    assert w["dur"] > 1.0
    assert all(abs(w[f]) < 0.5 for f in FEATURES if f != "dur")
