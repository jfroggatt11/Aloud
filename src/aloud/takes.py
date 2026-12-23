"""Recorded takes: score one, write its reports, list them.

A take is a folder under ``recordings/`` with ``audio.wav`` and
``passage.txt`` (from ``aloud record`` or ``aloud serve``). Scoring writes
``report.json`` and ``report.html`` next to them and creates ``labels.json``
if there isn't one yet; existing labels are never overwritten.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

# Voices the stress measurement is cross-checked on: a word's verdict is withheld
# when the measurement gets the stress of every one of these readings wrong.
CHECK_VOICES = ("paola", "riccardo")


def analyse_and_score(passage: str, audio, reference: str | None = "paola"):
    """Run the full pipeline: (Analysis, WordScores with .stress attached, Reference or None).

    With a reference voice, the reference reading is synthesized and the stress
    check is run on it too: words whose reference it misjudges get the
    verdict "unclear" instead of a guess.
    """
    from .acoustic import default_recognizer
    from .pipeline import analyse
    from .score_sounds import score_sounds
    from .score_stress import check_with_reference, score_stress

    rec = default_recognizer()
    res = analyse(passage, audio, rec)
    scores = score_sounds(res, rec.vocab, rec.blank_id)
    stress = score_stress(res)
    ref = None
    if reference:
        from .reference import build_reference, reference_stress

        try:
            ref = build_reference(res, reference)
            checks = []
            for voice in CHECK_VOICES:
                r = ref if voice == reference else build_reference(res, voice, isolated=False)
                if r is not None:
                    checks.append(reference_stress(res, r))
            check_with_reference(stress, checks)
        except Exception as e:  # noqa: BLE001 - scoring still works without the cross-check
            logging.getLogger(__name__).warning("Reference check skipped: %s", e)
    for ws, st in zip(scores, stress):
        ws.stress = st
    if ref is not None and ref.isolated:
        from .reference import add_heard

        try:
            add_heard(res, scores, ref)
        except Exception as e:  # noqa: BLE001
            logging.getLogger(__name__).warning("No 'as heard' audio: %s", e)
    return res, scores, ref


def list_takes(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "audio.wav").exists() and (p / "passage.txt").exists())


def read_labels(take: Path) -> dict | None:
    f = take / "labels.json"
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def title_of(take: Path) -> str:
    try:
        meta = json.loads((take / "meta.json").read_text())
        stem = Path(meta.get("passage_file", "")).stem
    except (OSError, json.JSONDecodeError):
        stem = ""
    return f"{stem or take.name} · {take.name[:13]}"


def write_take_reports(take: Path, res, scores, ref=None, reference: str | None = "paola") -> None:
    from .record import label_template
    from .report_html import report_data, render

    (take / "report.json").write_text(json.dumps(to_json(res, scores), ensure_ascii=False, indent=2), encoding="utf-8")
    labels = read_labels(take)
    if labels is None and (take / "labels.json").exists():
        # A typo from hand-editing must not cost you your labels.
        logging.getLogger(__name__).warning("%s is not valid JSON; left as it is", take / "labels.json")
    elif labels is None:
        (take / "labels.json").write_text(
            json.dumps(label_template(res.words, res.text), ensure_ascii=False, indent=2), encoding="utf-8")
    data = report_data(res, scores, title_of(take), reference, take=take.name, ref=ref,
                       labels=labels if labels and labels.get("labelled") else None)
    (take / "report.html").write_text(render(data), encoding="utf-8")


def score_take(take: Path, reference: str | None = "paola"):
    from .acoustic import load_audio

    passage = (take / "passage.txt").read_text(encoding="utf-8")
    res, scores, ref = analyse_and_score(passage, load_audio(take / "audio.wav"), reference)
    write_take_reports(take, res, scores, ref, reference)
    return res, scores


def to_json(res, scores) -> dict:
    return {
        "duration": res.duration,
        "substitutions": res.substitutions,
        "words": [
            {
                "token": w.token.text,
                "token_index": w.token.index,
                "kind": w.token.kind,
                "word": w.wp.text,
                "expected_ipa": w.wp.pron.ipa(),
                "espeak_ipa": w.wp.espeak,
                "stress_options_from_end": w.wp.stress_options,
                "stress_source": w.wp.stress_source,
                "expected_tokens": w.expected_tokens,
                "recognized_tokens": [d.token for d in w.recognized],
                "start": round(w.start, 3),
                "end": round(w.end, 3),
                "verdict": ws.verdict,
                "errors": ws.errors,
                "infos": ws.infos,
                "score": ws.score,
                "alignment_ops": ws.ops,
                "stress": {
                    "checked": ws.stress.checked, "verdict": ws.stress.verdict, "reason": ws.stress.reason,
                    "expected_from_end": ws.stress.expected, "heard_from_end": ws.stress.heard,
                    "margin": ws.stress.margin, "confidence": ws.stress.confidence,
                    "syllables": [
                        {"start": round(x.start, 3), "end": round(x.end, 3), "prominence": x.prominence,
                         "f0_st": None if x.f0_st is None else round(x.f0_st, 2), "db": round(x.intensity_db, 1),
                         "vowel_s": round(x.duration, 3)}
                        for x in ws.stress.syllables
                    ],
                },
                "phones": [
                    {
                        "ipa": p.ipa, "start": round(p.start, 3), "end": round(p.end, 3),
                        "severity": p.severity, "category": p.category, "heard_as": p.heard_as,
                        "margins": {k: round(v, 2) for k, v in p.by_category.items()},
                        "closure_ratio": p.closure,
                    }
                    for p in ws.phones
                ],
                "notes": w.wp.notes,
                "restarted_tries": [
                    {"start": round(a.start, 3), "end": round(a.end, 3), "heard": [d.token for d in a.heard],
                     "complete": a.complete} for a in w.attempts
                ],
            }
            for w, ws in zip(res.words, scores)
        ],
    }
