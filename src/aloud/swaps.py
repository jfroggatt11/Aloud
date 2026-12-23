"""Automatic test on real recordings: swap what Aloud *expects*, not what was said.

    aloud eval-swaps            # your takes, plus the two Piper voices

If you said *cena* correctly, with [tʃ], and Aloud is told the word is
/ˈkena/, then your recording contains a known mistake: a soft c where a hard
one belongs. Aloud should flag it. Every correctly read word gives several
such mistakes with certain labels, in your own voice and microphone, without
hand labelling. The acoustic model runs once per recording; each swap only
repeats the alignment and the scoring.

* Sounds: one phone of a word is swapped so that the sound really said is one
  of the learner errors Aloud looks for (``score_sounds.competitors``).
* Stress: the word is claimed to be stressed on each other syllable in turn.

Words Aloud already flags in the unchanged reading are left out of the swaps
(they may be real mistakes), and so are words you labelled wrong or skipped.
How often the unchanged reading is flagged is reported next to the detection
rate. On your takes some of those flags are real mistakes, so it is an upper
bound on false alarms; on the Piper readings all of them are false alarms.

What it can't show: a swap is only as realistic as the sounds you made (you
said a clean [k], not a learner's half-way one), and it assumes unflagged
words were read right.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .phones import Phone
from .score_sounds import CONTEXT_WORDS, FUNCTION_WORDS, STOPS, competitors

ROOT = Path(__file__).resolve().parents[2]
SPACING = 2 * CONTEXT_WORDS + 1  # swapped words this far apart don't share a context window
VOWEL_SWAP = {"a": "e", "e": "i", "ɛ": "i", "i": "e", "o": "u", "ɔ": "u", "u": "o"}
CUTOFFS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
MAX_FLAGGED = 0.01  # suggested thresholds may flag this share of the words as recorded


@dataclass
class Swap:
    category: str  # the label Aloud should give
    index: int  # phone that is wrong in `phones`
    phones: list[Phone]  # the changed expected pronunciation
    said: str
    expected: str


def _restores(phones: list[Phone], i: int, said: list[str], word: str) -> str | None:
    """Category of the competitor at phone i that turns the swapped word back into what was said."""
    for c in competitors(phones, i, word):
        if not c.info and [p.sym for p in c.phones] == said:
            return c.category
    return None


def sound_swaps(phones: list[Phone], word: str) -> list[Swap]:
    """Every single-sound change to the expected word that makes the real reading a known mistake."""
    out: list[Swap] = []

    def add(i: int, new: list[Phone], span: int = 1) -> None:
        said = [p.sym for p in phones[i : i + span]]
        changed = phones[:i] + new + phones[i + span :]
        cat = _restores(changed, i, said, word)
        if cat:
            out.append(Swap(cat, i, changed, "".join(said), "".join(p.sym for p in new)))

    for i, p in enumerate(phones):
        prev, nxt = phones[i - 1] if i else None, phones[i + 1] if i + 1 < len(phones) else None
        between = prev is not None and nxt is not None and prev.is_vowel and nxt.is_vowel
        if p.is_vowel:
            if p.sym in VOWEL_SWAP and word.lower().split("'")[-1] not in FUNCTION_WORDS:
                add(i, [replace(p, esym=VOWEL_SWAP[p.sym])])
            if nxt is not None and not nxt.long and nxt.esym[0] not in "aeiouɛɔɪʊr":  # a consonant left out
                changed = phones[: i + 1] + [Phone("r")] + phones[i + 1 :]
                out.append(Swap("other", i + 1, changed, "∅", "r"))
            continue
        if p.glide:
            continue
        if p.sym in ("k", "tʃ", "ɡ", "dʒ") and not (prev and prev.sym == "s"):
            add(i, [replace(p, esym={"k": "tʃ", "tʃ": "k", "ɡ": "dʒ", "dʒ": "ɡ"}[p.sym])])
        if p.sym in ("ts", "dz"):
            add(i, [replace(p, esym="dz" if p.sym == "ts" else "ts")])
        if between and not p.long and p.sym == "l":
            add(i, [Phone("ʎ")])
        if between and not p.long and p.sym == "n":
            add(i, [Phone("ɲ", long=True, long_style="double")])
        if p.sym == "s" and nxt is not None and nxt.sym == "k" and not nxt.long:
            add(i, [Phone("ʃ")], span=2)
        elif p.sym == "s" and between and not p.long:
            add(i, [Phone("ʃ")])
        if p.sym == "ʃ":
            add(i, [Phone("s"), Phone("k")])
        if between and not p.long and p.sym in STOPS:  # said single, expected double
            out.append(Swap("geminate", i, phones[:i] + [replace(p, long=True, long_style="mark")] + phones[i + 1 :],
                            p.sym, p.sym * 2))
    return out


# ---------------------------------------------------------------- one recording


def sound_rows(a, rec, base, skip: set[int]) -> list[dict]:
    """Score every swap in one recording. `base`: WordScores of the unchanged reading."""
    from .pipeline import with_words
    from .score_sounds import score_sounds

    todo = {i: sound_swaps(w.wp.pron.phones, w.wp.text) for i, w in enumerate(a.words)
            if i not in skip and not base[i].errors and w.phone_spans}
    rows = []
    while any(todo.values()):
        batch: dict[int, Swap] = {}
        for i in sorted(todo, key=lambda i: (-len(todo[i]), i)):  # longest queues first: fewer alignments
            if todo[i] and all(abs(i - j) >= SPACING for j in batch):
                batch[i] = todo[i].pop()
        words = [w.wp for w in a.words]
        for i, s in batch.items():
            words[i] = copy.copy(words[i])
            words[i].pron = replace(words[i].pron, phones=s.phones)
        scores = score_sounds(with_words(a, words, rec), rec.vocab, rec.blank_id, only=set(batch))
        for i, s in batch.items():
            p = scores[i].phones[s.index]
            rows.append({"word": a.words[i].wp.text, "category": s.category, "said": s.said, "expected": s.expected,
                         "margin": p.by_category.get(s.category), "caught": bool(scores[i].errors),
                         "right_kind": s.category in scores[i].errors})
    return rows


def recorded_rows(a, base, skip: set[int]) -> list[dict]:
    """The unchanged reading: each word's worst margin per category."""
    rows = []
    for i, (w, ws) in enumerate(zip(a.words, base)):
        if i in skip or not ws.phones:
            continue
        worst: dict[str, float] = {}
        for p in ws.phones:
            for c, m in p.by_category.items():
                if not c.startswith("info"):
                    worst[c] = min(worst.get(c, m), m)
        rows.append({"word": w.wp.text, "margins": worst, "errors": ws.errors})
    return rows


def stress_rows(a, results, skip: set[int]) -> tuple[list[dict], list[dict]]:
    """(claimed-wrong stress, as recorded). `results` already cross-checked on the reference voices."""
    from .score_stress import decide

    swapped, recorded = [], []
    for st in results:
        if not st.checked or st.word_index in skip:
            continue
        word = a.words[st.word_index].wp.text
        recorded.append({"word": word, "verdict": st.verdict, "margin": st.margin})
        if st.verdict in ("wrong", "listen"):
            continue  # may be a real mistake
        for pos in range(1, len(st.syllables) + 1):
            if pos in st.expected:
                continue
            # copy: decide() writes into the result and its syllables
            r = decide([replace(st, expected=[pos], syllables=[copy.copy(s) for s in st.syllables])])[0]
            swapped.append({"word": word, "claimed": pos, "margin": r.margin,
                            "verdict": "unclear" if st.verdict == "unclear" else r.verdict})
    return swapped, recorded


# ---------------------------------------------------------------- all recordings


def sources(recordings: Path, voices: list[str]) -> list[dict]:
    from .evaluate import OUT_DIR
    from .normalize import spoken_text
    from .takes import list_takes, read_labels
    from .tts import synthesize

    out = []
    for t in list_takes(recordings) if recordings.exists() else []:
        lab = read_labels(t) or {}
        skip = {(w["i"], w["word"]) for w in lab.get("words", [])
                if w.get("skip") or w.get("sound_errors") or w.get("stress_wrong")} if lab.get("labelled") else set()
        out.append({"group": "you", "name": t.name, "text": (t / "passage.txt").read_text(encoding="utf-8"),
                    "audio": t / "audio.wav", "skip": skip})
    for v in voices:
        for p in sorted((ROOT / "eval" / "passages").glob("*.txt")):
            wav = OUT_DIR / "passages" / v / f"{p.stem}.wav"  # shared with eval-stress
            text = p.read_text(encoding="utf-8").strip()
            if not wav.exists():
                wav.parent.mkdir(parents=True, exist_ok=True)
                synthesize(spoken_text(text), wav, voice=v)
            out.append({"group": v, "name": f"{v}/{p.stem}", "text": text, "audio": wav, "skip": set()})
    return out


def shards(srcs: list[dict], n: int) -> list[list[dict]]:
    """Split the recordings into at most n even parts, keeping readings of one passage (which share a reference) together."""
    by_text: dict[str, list[dict]] = {}
    for s in srcs:
        by_text.setdefault(s["text"].strip(), []).append(s)
    parts: list[list[dict]] = [[] for _ in range(n)]
    for group in sorted(by_text.values(), key=len, reverse=True):
        min(parts, key=len).extend(group)
    return [p for p in parts if p]


def _worker_setup(threads: int) -> None:
    import torch

    torch.set_num_threads(threads)


def collect_parallel(srcs: list[dict], jobs: int) -> dict:
    """`collect` in several processes (each loads its own copy of the model, about 1.5 GB)."""
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor

    parts = shards(srcs, jobs)
    if len(parts) < 2:
        return collect(srcs)
    threads = max(1, (os.cpu_count() or 2) // len(parts))
    with ProcessPoolExecutor(len(parts), mp.get_context("spawn"), _worker_setup, (threads,)) as pool:
        done = list(pool.map(collect, parts))
    return {k: [row for d in done for row in d[k]] for k in done[0]}


def collect(srcs: list[dict]) -> dict:
    from .acoustic import default_recognizer, load_audio
    from .pipeline import analyse
    from .reference import build_reference, reference_stress
    from .score_sounds import score_sounds
    from .score_stress import check_with_reference, score_stress
    from .takes import CHECK_VOICES

    rec = default_recognizer()
    refs: dict = {}
    data = {k: [] for k in ("swaps", "recorded", "stress_swaps", "stress_recorded")}
    for src in srcs:
        a = analyse(src["text"], load_audio(src["audio"]), rec)
        base = score_sounds(a, rec.vocab, rec.blank_id)
        skip = {i for i, w in src["skip"] if i < len(a.words) and a.words[i].wp.text == w}
        stress = score_stress(a)
        key = (src["text"].strip(), tuple(sorted(a.variant_choice.items())))
        if key not in refs:  # the reference depends only on the text, so takes of one passage share it
            built = [build_reference(a, v, isolated=False) for v in CHECK_VOICES]
            refs[key] = [reference_stress(a, r) for r in built if r is not None]
        check_with_reference(stress, refs[key])
        sw, st = stress_rows(a, stress, skip)
        for k, rows in (("swaps", sound_rows(a, rec, base, skip)), ("recorded", recorded_rows(a, base, skip)),
                        ("stress_swaps", sw), ("stress_recorded", st)):
            data[k] += [{"group": src["group"], "source": src["name"], **r} for r in rows]
    return data


# ---------------------------------------------------------------- report


def suggest(recorded: list[float], n_words: int, floor: float = 0.0) -> float:
    """Smallest threshold that flags at most MAX_FLAGGED of the words as recorded."""
    lost = sorted((-m for m in recorded), reverse=True)
    allowed = int(MAX_FLAGGED * n_words)
    return round(max(floor, lost[allowed] + 0.01), 2) if len(lost) > allowed else floor


def markdown(data: dict) -> str:
    from .score_sounds import CATEGORIES, thresholds
    from .score_stress import config

    thr, cfg = thresholds(), config()
    lines = ["# Swap test: known mistakes made from correct recordings", "",
             "Generated by `aloud eval-swaps` (how it works: `src/aloud/swaps.py`). The audio is unchanged; one expected "
             "sound, or the expected stress, is swapped, so each row's mistakes are certain.", ""]
    for g in sorted({r["group"] for r in data["recorded"]}, key=lambda g: (g != "you", g)):
        sw, rc = ([r for r in data[k] if r["group"] == g] for k in ("swaps", "recorded"))
        ss, sr = ([r for r in data[k] if r["group"] == g] for k in ("stress_swaps", "stress_recorded"))
        lines += [f"## {'Your takes' if g == 'you' else 'Piper ' + g} "
                  f"({len({r['source'] for r in rc})} recordings, {len(rc)} words)", "",
                  "| sound | caught | right kind | words flagged as recorded | threshold | suggested | caught at suggested |",
                  "|---|---|---|---|---|---|---|"]
        for c in CATEGORIES:
            rows = [r for r in sw if r["category"] == c]
            ms = [r["margins"][c] for r in rc if c in r["margins"]]
            t = suggest(ms, len(rc))
            got = [r["margin"] for r in rows if r["margin"] is not None]
            n = len(rows)
            lines.append(f"| {c} | " + (f"{sum(r['caught'] for r in rows)}/{n} | {sum(r['right_kind'] for r in rows)}/{n}" if n else "– | –")
                         + f" | {sum(c in r['errors'] for r in rc)} | {thr[c]} | {t} | "
                         + (f"{sum(m < -t for m in got)}/{n}" if n else "–") + " |")
        n = max(len(ss), 1)
        count = {v: sum(r["verdict"] == v for r in ss) for v in ("wrong", "listen", "unclear")}
        lines += ["", f"Stress: {len(ss)} swaps. Flagged wrong {count['wrong'] / n:.0%}, 'listen' {count['listen'] / n:.0%}, "
                  f"withheld as unclear {count['unclear'] / n:.0%}, missed {1 - sum(count.values()) / n:.0%}. "
                  f"As recorded, {sum(r['verdict'] == 'wrong' for r in sr)} of {len(sr)} checked words are flagged wrong and "
                  f"{sum(r['verdict'] == 'listen' for r in sr)} 'listen'.", "",
                  f"| stress cutoff (now: wrong {cfg['threshold']}, listen {cfg.get('listen_threshold', cfg['threshold'])}) "
                  "| swaps caught | words flagged as recorded |", "|---|---|---|"]
        for t in CUTOFFS:
            hit = sum(r["margin"] > t and r["verdict"] != "unclear" for r in ss)
            fa = sum(r["margin"] > t and r["verdict"] != "unclear" for r in sr)
            lines.append(f"| {t} | {hit}/{len(ss)} | {fa}/{len(sr)} |")
        lines.append("")
    lines += [f"*Suggested*: the lowest threshold at which that sound flags at most {MAX_FLAGGED:.0%} of the words as recorded. It is "
              "picked on the same recordings it is measured on, so treat it as a hint. *Caught at suggested* counts the swapped "
              "sound's own margin only. The 1% is per sound, so using every suggestion at once flags more than 1% in total."]
    return "\n".join(lines) + "\n"


def run(recordings: Path, voices: list[str], jobs: int = 3) -> str:
    from .evaluate import OUT_DIR

    srcs = sources(recordings, voices)
    if not srcs:
        return f"No takes in {recordings} and no voices given.\n"
    data = collect_parallel(srcs, jobs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "swaps.json").write_text(json.dumps(data, ensure_ascii=False, default=float), encoding="utf-8")
    text = markdown(data)
    (ROOT / "eval" / "results_swaps.md").write_text(text, encoding="utf-8")
    return text
