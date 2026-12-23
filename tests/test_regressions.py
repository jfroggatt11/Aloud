"""Bugs that got past the other tests once."""

import json
from types import SimpleNamespace as NS

import numpy as np

from aloud.phones import Phone


def test_score_command_prints_and_returns_the_reference(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from aloud import cli, takes

    res = NS(duration=1.0, words=[], substitutions={}, variant_choice={}, tokens=[])
    monkeypatch.setattr(takes, "analyse_and_score", lambda *a, **k: (res, [], "REF"))
    assert cli._analyse_and_print("ciao", None, "t") == (res, [], "REF")
    got = {}
    monkeypatch.setattr(cli, "_write_html", lambda *a: got.update(ref=a[-1]))
    (tmp_path / "p.txt").write_text("ciao")
    (tmp_path / "a.wav").write_bytes(b"")
    r = CliRunner().invoke(cli.app, ["score", "--text", str(tmp_path / "p.txt"), "--audio", str(tmp_path / "a.wav"),
                                     "--html", str(tmp_path / "o.html")])
    assert r.exit_code == 0, r.output
    assert got == {"ref": "REF"}


def test_labels_with_a_typo_are_not_overwritten(monkeypatch, tmp_path):
    from aloud import report_html, takes

    monkeypatch.setattr(takes, "to_json", lambda *a: {})
    monkeypatch.setattr(report_html, "report_data", lambda *a, **k: {})
    monkeypatch.setattr(report_html, "render", lambda d: "")
    broken = '{"labelled": true, "words": [],}'
    (tmp_path / "labels.json").write_text(broken)
    takes.write_take_reports(tmp_path, NS(words=[], text=""), [])
    assert (tmp_path / "labels.json").read_text() == broken


def test_fitting_weights_keeps_the_hand_set_cutoffs(monkeypatch, tmp_path):
    from aloud import score_stress
    from aloud.evaluate import write_fitted_weights

    f = tmp_path / "c.json"
    f.write_text(json.dumps({"note": "n", "config": {"threshold": 1.5, "listen_threshold": 0.5, "weights": {"dur": 1}}}))
    monkeypatch.setattr(score_stress, "CONFIG_PATH", f)
    write_fitted_weights({"weights": {"dur": 2}, "threshold": 4.7})
    c = json.loads(f.read_text())["config"]
    assert (c["threshold"], c["listen_threshold"], c["weights"], c["threshold_synthetic_zero_fa"]) == (1.5, 0.5, {"dur": 2}, 4.7)


def test_elided_article_before_a_number_is_one_consonant():
    from aloud.g2p import g2p
    from aloud.normalize import normalize

    toks = normalize("l'8 marzo, un po' d’acqua, vitamina C")
    assert [t.words for t in toks][:2] == [["l'"], ["otto"]]
    assert ["po"] in [t.words for t in toks]
    wp = g2p([[(w, t.index, t.kind) for t in toks for w in t.words]])
    assert [p.sym for p in wp[0].pron.phones] == ["l"]
    assert len(wp[-1].pron.phones) > 1  # the letter C keeps its name


def test_word_clips_stay_out_of_a_restarted_try_between_them():
    from aloud.pipeline import _refine_bounds

    db = np.full(400, -20.0)  # 2 s of speech, silence only at the end
    db[340:] = -80
    (_, e0), (s1, _) = _refine_bounds(db, [(0.1, 0.4), (1.2, 1.5)], [(0.5, 1.1)])
    assert e0 <= 0.5 + 1e-9 and s1 >= 1.1 - 1e-9


def test_speaking_rate_ignores_restarted_tries():
    """The same closure must not look shorter because the reader restarted earlier on."""
    from aloud.align import Alignment, TokenMap
    from aloud.phones import Pron
    from aloud.score_sounds import score_sounds

    vocab = {"_": 0, "a": 1, "tː": 2, "t": 3, "o": 4, "k": 5, "e": 6, "ɛ": 7, "i": 8, "ɔ": 9, "u": 10, "aː": 11, "oː": 12}
    said = [Phone("a"), Phone("t", long=True, long_style="mark"), Phone("o")]
    T = 100
    audio = np.random.default_rng(0).normal(0, 0.1, T * 320).astype(np.float32)
    audio[70 * 320 : 76 * 320] *= 0.01
    logp = np.full((T, len(vocab)), -np.log(len(vocab)))

    def word(text, phones, spans):
        return NS(wp=NS(text=text, pron=Pron(phones)), start=0, end=0, recognized=[],
                  phone_spans=[(i, f / 50, (f + 1) / 50) for i, f in enumerate(spans)])

    def closure(first):  # "a atto"; frames 11-59 are a restarted try when the first word is at frame 10
        ab = np.zeros(T, dtype=bool)
        ab[11:60] = first == 10
        frames = [first, 65, 72, 80]
        a = NS(token_map=TokenMap([1, 1, 2, 4], ["a", "a", "tː", "o"], [(0, 0), (1, 0), (1, 1), (1, 2)]),
               alignment=Alignment(0.0, [(f, f) for f in frames], np.full(T, -1), ab), logp=logp, abandoned=ab,
               words=[word("a", [Phone("a")], frames[:1]), word("atto", said, frames[1:])], duration=T / 50, audio=audio)
        return score_sounds(a, vocab, 0)[1].phones[1].closure

    assert closure(10) == closure(59)  # the same reading time once the restarted try is taken out
