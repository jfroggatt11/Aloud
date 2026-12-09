"""Synthetic evaluation: TTS readings with and without injected errors.

    aloud eval-synthetic              # synthesize (cached), score, report

Each item in eval/synthetic_set.json has a sentence, a target word and either
a misspelling ("cena" -> "chena") or a raw IPA replacement (Piper voices
only). Every item is synthesized correctly and with the error by every voice.
All recordings are scored against the *correct* text.

* Detection rate: error recordings whose target word gets an error label;
  "category correct" also requires the right taxonomy label.
* False alarms: words labelled as errors in the correct recordings.

Thresholds are tuned leave-one-voice-out: thresholds for voice V come only
from the other voices' recordings, so the numbers for V are never measured on
the data that tuned them.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict
from pathlib import Path

from .normalize import normalize, spoken_text

ROOT = Path(__file__).resolve().parents[2]
SET_PATH = ROOT / "eval" / "synthetic_set.json"
OUT_DIR = ROOT / "eval" / "out"


def _error_text(item: dict, voice: str) -> str | None:
    pattern = re.compile(rf"(?<!\w){re.escape(item['target'])}(?!\w)")
    if "wrong" in item:
        return spoken_text(pattern.sub(item["wrong"], item["text"], count=1))
    if voice == "espeak":
        return None  # raw phoneme input is Piper-only
    spoken = spoken_text(item["text"])
    return pattern.sub(f"[[ {item['wrong_ipa']} ]]", spoken, count=1)


def synthesize_set(voices: list[str], items: list[dict]) -> list[dict]:
    from .tts import synthesize

    recs = []
    for voice in voices:
        d = OUT_DIR / voice
        d.mkdir(parents=True, exist_ok=True)
        for it in items:
            for version, text in (("correct", spoken_text(it["text"])), ("error", _error_text(it, voice))):
                if text is None:
                    continue
                wav = d / f"{it['id']}_{version}.wav"
                if not wav.exists():
                    synthesize(text, wav, voice=voice)
                recs.append({"voice": voice, "id": it["id"], "version": version, "wav": str(wav), "spoken": text})
    return recs


def _target_word_indices(item: dict, words) -> list[int]:
    tok = next(t for t in normalize(item["text"]) if t.text == item["target"])
    return [i for i, w in enumerate(words) if w.token.index == tok.index]


def collect(recs: list[dict], items: dict[str, dict]) -> list[dict]:
    """Run the pipeline on every recording; keep per-word, per-phone features."""
    from .acoustic import default_recognizer
    from .pipeline import analyse
    from .score_sounds import score_sounds

    rec = default_recognizer()
    rows = []
    for r in recs:
        it = items[r["id"]]
        a = analyse(it["text"], r["wav"], rec)
        scores = score_sounds(a, rec.vocab, rec.blank_id)
        targets = set(_target_word_indices(it, a.words))
        speech_rate = len(a.token_map.ids) / max(a.duration, 1e-6)
        for wi, (w, ws) in enumerate(zip(a.words, scores)):
            rows.append(
                {
                    **{k: r[k] for k in ("voice", "id", "version")},
                    "category": it["category"],
                    "word": w.wp.text,
                    "word_index": wi,
                    "kind": w.token.kind,
                    "is_target": wi in targets,
                    "tokens_per_s": speech_rate,
                    "ops": ws.ops,
                    "phones": [
                        {**{k: v for k, v in asdict(p).items() if not k.startswith("_")},
                         "long": w.wp.pron.phones[p.index].long, "sym": w.wp.pron.phones[p.index].sym}
                        for p in ws.phones
                    ],
                }
            )
    return rows


# ---------------------------------------------------------------- metrics


def word_flags(row: dict, thr: dict[str, float]) -> set[str]:
    out = set()
    for p in row["phones"]:
        for cat, g in p["by_category"].items():
            if cat.startswith("info") or g is None:
                continue
            if g < -thr.get(cat, 0.0):
                out.add(cat)
    return out


def metrics(rows: list[dict], thr: dict[str, float]) -> dict:
    det = {}
    for r in rows:
        if r["version"] == "error" and r["is_target"]:
            key = (r["voice"], r["id"])
            f = word_flags(r, thr)
            d = det.setdefault(key, {"category": r["category"], "flagged": False, "right": False})
            d["flagged"] |= bool(f)
            exp = r["category"]
            d["right"] |= exp in f or (exp == "number" and bool(f))
    correct = [r for r in rows if r["version"] == "correct"]
    fa_words = [r for r in correct if word_flags(r, thr)]
    by_cat: dict[str, list[int]] = {}
    for d in det.values():
        by_cat.setdefault(d["category"], [0, 0, 0])
        by_cat[d["category"]][0] += 1
        by_cat[d["category"]][1] += d["flagged"]
        by_cat[d["category"]][2] += d["right"]
    fa_cat: dict[str, int] = {}
    for r in correct:
        for c in word_flags(r, thr):
            fa_cat[c] = fa_cat.get(c, 0) + 1
    return {
        "n_errors": len(det),
        "detected": sum(d["flagged"] for d in det.values()),
        "detected_right_category": sum(d["right"] for d in det.values()),
        "n_correct_words": len(correct),
        "false_alarm_words": len(fa_words),
        "by_category": by_cat,
        "false_alarms_by_category": fa_cat,
        "false_alarm_examples": sorted({f"{r['voice']}:{r['word']}:{','.join(sorted(word_flags(r, thr)))}" for r in fa_words}),
    }


def tune(rows: list[dict], cats: list[str], max_fa_rate: float = 0.02) -> dict[str, float]:
    """Per category, the smallest margin that keeps that category's false alarms
    (fraction of correct words it fires on) at or below max_fa_rate."""
    correct = [r for r in rows if r["version"] == "correct"]
    n = max(len(correct), 1)
    thr = {}
    for cat in cats:
        gs = sorted(
            -g for r in correct for p in r["phones"] for c, g in p["by_category"].items() if c == cat and g is not None
        )  # margins by which a competitor beat the expected phone
        allowed = int(max_fa_rate * n)
        # threshold t: flag if -gop > t. Keep at most `allowed` correct phones above t.
        thr[cat] = max(0.0, gs[-allowed - 1]) if len(gs) > allowed else 0.0
    return thr


def tune_zero_fa(rows: list[dict], cats: list[str], floor: float = 0.5, slack: float = 0.25) -> dict[str, float]:
    """Smallest threshold with no false alarms on `rows`' correct recordings
    (plus `slack`), but never below `floor`."""
    thr = {}
    for cat in cats:
        margins = [-g for r in rows if r["version"] == "correct" for p in r["phones"]
                   for c, g in p["by_category"].items() if c == cat and g is not None]
        thr[cat] = round(max([floor] + [m + slack for m in margins]), 2)
    return thr


def leave_one_voice_out(rows: list[dict], cats: list[str]) -> dict:
    voices = sorted({r["voice"] for r in rows})
    per_voice = {}
    for v in voices:
        thr = tune_zero_fa([r for r in rows if r["voice"] != v], cats)
        per_voice[v] = {"thresholds": thr, **metrics([r for r in rows if r["voice"] == v], thr)}
    return per_voice


def report(rows: list[dict]) -> dict:
    from .score_sounds import CATEGORIES

    cats = list(CATEGORIES)
    untuned = metrics(rows, {c: 0.0 for c in cats})
    lovo = leave_one_voice_out(rows, cats)
    final = tune_zero_fa(rows, cats)
    return {"untuned": untuned, "leave_one_voice_out": lovo, "final_thresholds": final, "in_sample_final": metrics(rows, final)}


def markdown(R: dict) -> str:
    cats = ["soft_hard_c", "soft_hard_g", "gli", "gn", "sc", "geminate", "z_voicing", "vowel", "number"]
    lines = ["# Synthetic evaluation: sound errors", "",
             "Generated by `aloud eval-synthetic`. Voices: " + ", ".join(sorted(R["leave_one_voice_out"])) + ".",
             "Thresholds for each voice are tuned on the *other* voices (no false alarms allowed there).", "",
             "| voice | detected (right category) | false-alarm words | " + " | ".join(cats) + " |",
             "|---|---|---|" + "---|" * len(cats)]
    tot = [0, 0, 0, 0]
    for v, m in R["leave_one_voice_out"].items():
        bc = m["by_category"]
        cells = [f"{bc[c][2]}/{bc[c][0]}" if c in bc else "–" for c in cats]
        lines.append(f"| {v} | {m['detected_right_category']}/{m['n_errors']} | {m['false_alarm_words']}/{m['n_correct_words']} | " + " | ".join(cells) + " |")
        tot = [tot[0] + m["detected_right_category"], tot[1] + m["n_errors"], tot[2] + m["false_alarm_words"], tot[3] + m["n_correct_words"]]
    lines.append(f"| **all** | **{tot[0]}/{tot[1]}** | **{tot[2]}/{tot[3]}** |" + " |" * len(cats))
    u = R["untuned"]
    lines += ["", f"Untuned (every threshold 0): detected {u['detected_right_category']}/{u['n_errors']}, "
              f"false alarms {u['false_alarm_words']}/{u['n_correct_words']} words.", "",
              "False alarms (held-out voice): " + ", ".join(e for m in R["leave_one_voice_out"].values() for e in m["false_alarm_examples"]),
              "", "Shipped thresholds (tuned on all voices): `" + json.dumps(R["final_thresholds"]) + "`"]
    return "\n".join(lines) + "\n"


def run(voices: list[str], write_thresholds: bool = False) -> dict:
    items = json.loads(SET_PATH.read_text())
    recs = synthesize_set(voices, items)
    rows = collect(recs, {i["id"]: i for i in items})
    (OUT_DIR / "features.json").write_text(json.dumps(rows, ensure_ascii=False))
    R = report(rows)
    (ROOT / "eval" / "results_sounds.md").write_text(markdown(R), encoding="utf-8")
    if write_thresholds:
        from .score_sounds import THRESHOLDS_PATH

        THRESHOLDS_PATH.write_text(json.dumps(
            {"note": "Margins (nats; geminate: closure ratio) a competitor must win by. "
                     "Written by `aloud eval-synthetic --write-thresholds`.",
             "thresholds": R["final_thresholds"]}, indent=2) + "\n")
    return R
