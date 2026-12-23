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

import numpy as np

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
    from .score_sounds import CATEGORIES, score_sounds

    rec = default_recognizer()
    rows = []
    for r in recs:
        it = items[r["id"]]
        a = analyse(it["text"], r["wav"], rec)
        # Infinite thresholds: only the threshold-free "both checks agree" vowel rule sets a severity,
        # so the shipped thresholds can't leak into the held-out numbers.
        scores = score_sounds(a, rec.vocab, rec.blank_id, dict.fromkeys(CATEGORIES, math.inf))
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
        if p["severity"] == "error" and p["category"] == "vowel":  # also flagged by both checks agreeing
            out.add("vowel")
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


# ---------------------------------------------------------------- real recordings


def load_labelled_takes(root: Path) -> list[tuple[Path, dict]]:
    takes = []
    for lab in sorted(Path(root).glob("*/labels.json")):
        d = json.loads(lab.read_text(encoding="utf-8"))
        if d.get("labelled"):
            takes.append((lab.parent, d))
    return takes


def evaluate_recordings(root: Path) -> str:
    """Score every labelled take with the current model/thresholds and compare
    with the hand labels, word by word."""
    from .acoustic import load_audio
    from .takes import analyse_and_score

    takes = load_labelled_takes(root)
    if not takes:
        return f"No labelled takes in {root} (record with `aloud record`, then set \"labelled\": true)."
    n_words = fa = tp = tp_cat = fn = 0
    unmatched: list[str] = []  # labels that no longer line up with a word (e.g. a number now read another way)
    st_unchecked: list[str] = []  # stress mistakes on words the stress check skips
    fa_examples, miss_examples = [], []
    per_cat: dict[str, list[int]] = {}
    st = {"checked": 0, "labelled_wrong": 0, "flagged_wrong": 0, "detected": 0, "false_alarms": 0, "heard_right": 0,
          "listen_detected": 0, "listen_false": 0, "unclear_wrong": 0, "unclear_right": 0}
    st_fa, st_miss = [], []
    st_margins: list[tuple[float, bool]] = []  # (margin of a wrong syllable, -inf if the right one won; labelled wrong?)
    # clip edges you dragged: (take:word, edge, Aloud's edge now minus yours, in ms)
    edge_errors: dict[str, list[tuple[str, str, float]]] = {"fix_mine": [], "fix_ref": []}
    notes: list[str] = []
    for take, lab in takes:
        if (lab.get("notes") or "").strip():
            notes.append(f"- {take.name}: {lab['notes'].strip()}")
        notes += [f"- {take.name}:{g['word']}: {g['note'].strip()}" for g in lab["words"] if (g.get("note") or "").strip()]
        passage = (take / "passage.txt").read_text(encoding="utf-8")
        a, scores, ref = analyse_and_score(passage, load_audio(take / "audio.wav"))
        for g in lab["words"]:
            i = g["i"]
            if i >= len(a.words) or g["word"] != a.words[i].wp.text:
                unmatched.append(f"{take.name}:{g['word']}")
                continue
            spans = {"fix_mine": (a.words[i].start, a.words[i].end),
                     "fix_ref": ref.word_spans[i] if ref and i < len(ref.word_spans) else None}
            for k, sp in spans.items():
                if g.get(k) and sp:
                    for edge, mine_t, fix_t in (("start", sp[0], g[k]["start"]), ("end", sp[1], g[k]["end"])):
                        edge_errors[k].append((f"{take.name}:{g['word']}", edge, 1000 * (mine_t - fix_t)))
        stresses = [ws.stress for ws in scores]
        by_i = {w["i"]: w for w in lab["words"]}
        for i, (w, ws, sr) in enumerate(zip(a.words, scores, stresses)):
            gold = by_i.get(i)
            if gold is None or gold.get("skip") or gold["word"] != w.wp.text:
                continue
            n_words += 1
            if sr.checked:
                st["checked"] += 1
                wrong, flagged = bool(gold.get("stress_wrong")), sr.verdict == "wrong"
                st["labelled_wrong"] += wrong
                st["flagged_wrong"] += flagged
                st["detected"] += wrong and flagged
                st["heard_right"] += (not wrong) and sr.heard in sr.expected
                st["listen_detected"] += wrong and sr.verdict == "listen"
                st["listen_false"] += (not wrong) and sr.verdict == "listen"
                st["unclear_wrong"] += wrong and sr.verdict == "unclear"
                st["unclear_right"] += (not wrong) and sr.verdict == "unclear"
                usable = sr.heard not in sr.expected and sr.verdict != "unclear"
                st_margins.append((sr.margin if usable else float("-inf"), wrong))
                if flagged and not wrong:
                    st["false_alarms"] += 1
                    st_fa.append(f"{take.name}:{w.wp.text}")
                if wrong and not flagged:
                    st_miss.append(f"{take.name}:{w.wp.text}(heard {sr.heard}, margin {sr.margin})")
            elif gold.get("stress_wrong"):
                st_unchecked.append(f"{take.name}:{w.wp.text} ({sr.reason})")
            pred, true = set(ws.errors), set(gold["sound_errors"])
            if true:
                for c in true:
                    per_cat.setdefault(c, [0, 0])
                    per_cat[c][0] += 1
                    per_cat[c][1] += c in pred
                if pred:
                    tp += 1
                    tp_cat += bool(pred & true)
                else:
                    fn += 1
                    miss_examples.append(f"{take.name}:{w.wp.text}({','.join(sorted(true))})")
            elif pred:
                fa += 1
                fa_examples.append(f"{take.name}:{w.wp.text}({','.join(sorted(pred))})")
    n_err = tp + fn
    clean = n_words - n_err
    lines = [
        f"# Your recordings: sound errors ({len(takes)} labelled takes, {n_words} words)", "",
        f"- Words you marked as wrong: {n_err}; flagged by Aloud: {tp} ({tp_cat} with a matching category)",
        f"- Words you marked as fine: {clean}; flagged anyway (false alarms): {fa}"
        + (f" = {fa / clean:.1%}" if clean else ""),
        "", "Per category (detected/labelled): " + ", ".join(f"{c} {d}/{n}" for c, (n, d) in sorted(per_cat.items())),
        "", "False alarms: " + (", ".join(fa_examples) or "none"),
        "", "Missed: " + (", ".join(miss_examples) or "none"),
        *(["", "Labels left out, the word there has changed since: " + ", ".join(unmatched)] if unmatched else []),
        "", f"## Stress ({st['checked']} checkable words)", "",
        f"- Most prominent syllable = the right one on {st['heard_right']}/{st['checked'] - st['labelled_wrong']} words you stressed correctly",
        f"- Wrong stress you marked: {st['labelled_wrong']}; flagged: {st['detected']}",
        f"- False alarms: {st['false_alarms']}" + (f" ({', '.join(st_fa)})" if st_fa else ""),
        f"- 'Listen to this' tier: {st['listen_detected']} of your stress mistakes, {st['listen_false']} correct words",
        f"- Withheld as unclear (reference misjudged too): {st['unclear_wrong']} of your mistakes, "
        f"{st['unclear_right']} correct words",
        "- Missed: " + (", ".join(st_miss) or "none"),
        "- Your stress mistakes on words Aloud doesn't check: " + (", ".join(st_unchecked) or "none"),
        "", "Cutoff sweep (flag when a wrong syllable wins by more than the cutoff):", "",
        "| cutoff | mistakes caught | correct words flagged |", "|---|---|---|",
        *[f"| {c} | {sum(m > c and w for m, w in st_margins)}/{st['labelled_wrong']} | "
          f"{sum(m > c and not w for m, w in st_margins)}/{st['checked'] - st['labelled_wrong']} |"
          for c in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)],
        "", "## Word clips you fixed by hand", "",
        "Aloud's edge minus yours, in ms: negative = Aloud's edge is too early, positive = too late.", "",
        *(_edge_table(edge_errors) or ["- none"]),
        "", "## Your notes", "",
        *(notes or ["- none"]),
    ]
    return "\n".join(lines) + "\n"


def _edge_table(edge_errors: dict[str, list[tuple[str, str, float]]]) -> list[str]:
    rows = []
    for key, who in (("fix_mine", "your recording"), ("fix_ref", "reference in the sentence")):
        for edge in ("start", "end"):
            errs = [(w, d) for w, e, d in edge_errors[key] if e == edge]
            if not errs:
                continue
            d = np.array([x for _, x in errs])
            worst = sorted(errs, key=lambda x: -abs(x[1]))[:5]
            rows.append(f"- {who}, word {edge}: {len(d)} fixed, median {np.median(d):+.0f} ms, "
                        f"mean |error| {np.abs(d).mean():.0f} ms; worst: "
                        + ", ".join(f"{w} {x:+.0f}" for w, x in worst))
    return rows


# ---------------------------------------------------------------- stress

STRESS_SET_PATH = ROOT / "eval" / "stress_set.json"
_MNEMONIC_VOWELS = set("aeEiIoOuU")


def espeak_mnemonic_moved(word: str, pos_from_end: int) -> str:
    """espeak-ng's own phoneme notation for `word` with stress moved."""
    import subprocess

    mn = subprocess.run(["espeak-ng", "-v", "it", "-q", "-x", word], capture_output=True, text=True, check=True).stdout.strip()
    mn = mn.replace("'", "").replace(",", "")
    idx = [i for i, ch in enumerate(mn) if ch in _MNEMONIC_VOWELS]
    k = idx[len(idx) - pos_from_end]
    return mn[:k] + "'" + mn[k:]


def stress_error_text(item: dict, voice: str) -> str:
    from .g2p import g2p
    from .phones import move_stress

    pattern = re.compile(rf"(?<!\w){re.escape(item['target'])}(?!\w)")
    spoken = spoken_text(item["text"])
    if voice == "espeak":
        return pattern.sub(f"[[{espeak_mnemonic_moved(item['target'], item['wrong_pos'])}]]", spoken, count=1)
    ipa = g2p([[(item["target"], 0, "word")]])[0].espeak
    return pattern.sub(f"[[ {move_stress(ipa, item['wrong_pos'])} ]]", spoken, count=1)


def synthesize_stress_set(voices: list[str], items: list[dict]) -> list[dict]:
    from .tts import synthesize

    recs = []
    for voice in voices:
        d = OUT_DIR / "stress" / voice
        d.mkdir(parents=True, exist_ok=True)
        for it in items:
            for version, text in (("correct", spoken_text(it["text"])), ("error", stress_error_text(it, voice))):
                wav = d / f"{it['id']}_{version}.wav"
                if not wav.exists():
                    if voice == "espeak" and version == "error":
                        import subprocess

                        subprocess.run(["espeak-ng", "-v", "it", "-w", str(wav), text], check=True)
                    else:
                        synthesize(text, wav, voice=voice)
                recs.append({"voice": voice, "id": it["id"], "version": version, "wav": str(wav), "spoken": text,
                             "text": it["text"], "target": it["target"]})
    return recs


def collect_stress(voices: list[str]) -> list[dict]:
    """Syllable features for every checkable word in all correct synthetic
    readings, plus the moved-stress target words."""
    from dataclasses import asdict

    from .acoustic import default_recognizer
    from .pipeline import analyse
    from .score_stress import syllable_features
    from .tts import synthesize

    rec = default_recognizer()
    sounds = json.loads(SET_PATH.read_text())
    stress = json.loads(STRESS_SET_PATH.read_text())
    jobs = synthesize_stress_set(voices, stress)
    for v in voices:  # correct readings of the sound set and the practice passages
        for it in sounds:
            wav = OUT_DIR / v / f"{it['id']}_correct.wav"
            if not wav.exists():
                synthesize_set([v], [it])
            jobs.append({"voice": v, "id": "s_" + it["id"], "version": "correct", "wav": str(wav), "text": it["text"], "target": None})
        for p in sorted((ROOT / "eval" / "passages").glob("*.txt")):
            wav = OUT_DIR / "passages" / v / f"{p.stem}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            text = p.read_text(encoding="utf-8").strip()
            if not wav.exists():
                synthesize(spoken_text(text), wav, voice=v)
            jobs.append({"voice": v, "id": p.stem, "version": "correct", "wav": str(wav), "text": text, "target": None})
    rows = []
    for j in jobs:
        a = analyse(j["text"], j["wav"], rec)
        target_idx = set()
        if j["target"]:
            tok = next(t for t in normalize(j["text"]) if j["target"] in (t.text, t.text.split("'")[-1]))
            target_idx = {i for i, w in enumerate(a.words) if w.token.index == tok.index}
        for r in syllable_features(a):
            if not r.checked:
                continue
            is_target = r.word_index in target_idx
            if j["version"] == "error" and not is_target:
                continue  # the rest of an error sentence is not clean data
            rows.append({
                "voice": j["voice"], "id": j["id"], "version": j["version"], "is_target": is_target,
                "word": a.words[r.word_index].wp.text, "expected": r.expected,
                "syllables": [{"features": s.features, "duration": s.duration} for s in r.syllables],
            })
    return rows


def _stress_eval(train: list[dict], test: list[dict], slack: float = 0.25) -> dict:
    from .score_stress import StressResult, Syllable, config, decide, fit_weights

    fit_rows = [r for r in train if r["version"] == "correct" and len(r["expected"]) == 1]
    weights = fit_weights([[s["features"] for s in r["syllables"]] for r in fit_rows],
                          [len(r["syllables"]) - r["expected"][0] for r in fit_rows])

    def run(rows, thr):
        cfg = {**config(), "weights": weights, "threshold": thr}
        res = []
        for r in rows:
            sr = StressResult(0, True, r["expected"], syllables=[Syllable(0, 0, 0, s["duration"], None, 0, s["features"]) for s in r["syllables"]])
            res.append(decide([sr], cfg)[0])
        return res

    # Threshold: no false alarms on the training voices' correct words.
    train_correct = [r for r in train if r["version"] == "correct"]
    margins = [x.margin for x in run(train_correct, 1e9) if x.heard not in x.expected]
    thr = round(max([0.0] + [m + slack for m in margins]), 3)
    out = run(test, thr)
    correct = [(r, x) for r, x in zip(test, out) if r["version"] == "correct"]
    errors = [(r, x) for r, x in zip(test, out) if r["version"] == "error"]
    return {
        "weights": weights, "threshold": thr,
        "accuracy_correct": sum(x.heard in x.expected for _, x in correct) / max(len(correct), 1),
        "n_correct": len(correct), "false_alarms": sum(x.verdict == "wrong" for _, x in correct),
        "n_errors": len(errors), "detected": sum(x.verdict == "wrong" for _, x in errors),
        "heard_wrong_unflagged": sum(x.verdict in ("unsure", "listen") for _, x in errors),
        "fa_examples": [f"{r['voice']}:{r['word']}" for r, x in correct if x.verdict == "wrong"],
        "missed": [f"{r['voice']}:{r['word']}(heard {x.heard}, margin {x.margin})" for r, x in errors if x.verdict != "wrong"],
    }


def stress_report(rows: list[dict]) -> dict:
    voices = sorted({r["voice"] for r in rows})
    lovo = {v: _stress_eval([r for r in rows if r["voice"] != v], [r for r in rows if r["voice"] == v]) for v in voices}
    final = _stress_eval(rows, rows)
    return {"leave_one_voice_out": lovo, "final": final}


def stress_markdown(R: dict) -> str:
    lines = ["# Synthetic evaluation: stress", "",
             "Generated by `aloud eval-stress`. Correct words: every checkable word in correct readings "
             "(sound set, stress set, practice passages). Errors: stress-set target words with the stress "
             "moved (Piper via IPA, espeak via its phoneme notation). Weights and threshold for each voice "
             "are fitted on the other voices; the threshold allows no false alarms there.", "",
             "| voice | right syllable on correct words | false alarms | wrong stress detected | heard wrong but below threshold |",
             "|---|---|---|---|---|"]
    t = [0, 0, 0, 0, 0, 0]
    for v, m in R["leave_one_voice_out"].items():
        lines.append(f"| {v} | {m['accuracy_correct']:.0%} of {m['n_correct']} | {m['false_alarms']}/{m['n_correct']} | "
                     f"{m['detected']}/{m['n_errors']} | {m['heard_wrong_unflagged']} |")
        t = [t[0] + m["false_alarms"], t[1] + m["n_correct"], t[2] + m["detected"], t[3] + m["n_errors"], 0, 0]
    lines.append(f"| **all** | | **{t[0]}/{t[1]}** | **{t[2]}/{t[3]}** | |")
    lines += ["", "False alarms: " + (", ".join(e for m in R["leave_one_voice_out"].values() for e in m["fa_examples"]) or "none"),
              "", "Missed: " + ", ".join(e for m in R["leave_one_voice_out"].values() for e in m["missed"]),
              "", f"Shipped weights (all voices): `{json.dumps(R['final']['weights'])}`, threshold {R['final']['threshold']}"]
    return "\n".join(lines) + "\n"


def write_fitted_weights(final: dict) -> None:
    """Save fitted weights. The cutoffs were set on real recordings, so they are kept: the synthetic
    zero-false-alarm cutoff is only recorded next to them."""
    from .score_stress import CONFIG_PATH

    old = json.loads(CONFIG_PATH.read_text())
    old["config"].update(weights=final["weights"], threshold_synthetic_zero_fa=final["threshold"])
    CONFIG_PATH.write_text(json.dumps(old, indent=2, ensure_ascii=False) + "\n")


def run_stress(voices: list[str], fit: bool = False) -> dict:
    cache = OUT_DIR / "stress_features.json"
    rows = collect_stress(voices)
    cache.write_text(json.dumps(rows, ensure_ascii=False))
    R = stress_report(rows)
    (ROOT / "eval" / "results_stress.md").write_text(stress_markdown(R), encoding="utf-8")
    if fit:
        write_fitted_weights(R["final"])
    return R
