"""Self-contained HTML report: the passage with clickable words and audio.

One file, no network: the recording and the reference (Piper reading each
word with the stress Aloud expects) are embedded as MP3 data URIs, the
per-word results as JSON, rendered by a little vanilla JS.

Click a word to see it split into syllables with the stress marked
(*cà-pi-to*), what was expected and heard, an explanation of each finding,
the stress check, the dictionary entry, and to play your version next to the
reference (also at reduced speed).
"""

from __future__ import annotations

import base64
import copy
import html
import io
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from .phones import espeak_string
from .syllables import syllabify

log = logging.getLogger(__name__)

CATEGORY_NAMES = {
    "soft_hard_c": "soft / hard c", "soft_hard_g": "soft / hard g", "gli": "gli", "gn": "gn", "sc": "sc",
    "geminate": "double consonant", "z_voicing": "z", "vowel": "vowel", "other": "missing or different sound",
    "info_open_closed": "open / closed vowel", "info_s_voicing": "s between vowels",
    "info_raddoppiamento": "raddoppiamento sintattico",
}
_HEARD = {"∅": "nothing", "lj": "[l]+[j]", "ɡl": "a hard [ɡ]+[l]", "nj": "[n]+[j]", "ɡn": "a hard [ɡ]+[n]",
          "stʃ": "[s]+[tʃ]"}
_ORD = {1: "last", 2: "second-to-last", 3: "third-to-last", 4: "fourth-to-last"}


def _heard(label: str | None) -> str:
    if label is None:
        return "something else"
    return _HEARD.get(label, f"[{label}]")


def explain(p, prev_word: str | None = None) -> str:
    """Plain-English explanation of one phone finding."""
    cat, exp, heard = p.category, p.ipa, _heard(p.heard_as)
    if cat == "soft_hard_c":
        if exp.startswith("tʃ"):
            return f"Soft c: “c” before e or i sounds [tʃ], as in English “chair”. You said {heard}."
        return f"Hard c: “ch”, and “c” before a, o, u, sound [k]. You said {heard}."
    if cat == "soft_hard_g":
        if exp.startswith("dʒ"):
            return f"Soft g: “g” before e or i sounds [dʒ], as in English “jam”. You said {heard}."
        return f"Hard g: “gh”, and “g” before a, o, u, sound [ɡ]. You said {heard}."
    if cat == "gli":
        return f"“gli” is one sound, [ʎ]: like the “lli” in “million”, with the tongue flat on the palate. You said {heard}."
    if cat == "gn":
        return f"“gn” is one sound, [ɲ]: like the “ny” in “canyon”. You said {heard}."
    if cat == "sc":
        if exp.startswith("ʃ"):
            return f"“sc” before e or i sounds [ʃ], as in English “shell”. You said {heard}."
        return f"“sch” sounds [sk]. You said {heard}."
    if cat == "geminate":
        sound = exp[:2] if exp[:2] in ("tʃ", "dʒ") else exp[0]
        return (f"Double consonant: hold the [{sound}] closure longer before releasing it "
                f"(like the pause in “fat‑to”, not “fa‑to”). Yours was as short as a single one.")
    if cat == "z_voicing":
        if exp.startswith("ts"):
            return f"This z is voiceless, [ts] as in “pizza”. You said {heard}."
        return f"This z is voiced, [dz] as in “zero”. You said {heard}."
    if cat == "vowel":
        return f"The vowel [{exp}] sounded like {heard}."
    if cat == "other":
        if p.heard_as and p.heard_as != "∅":
            return f"[{exp}] sounded like {heard}: check you read the right letters here."
        return f"The sound [{exp}] seems to be missing."
    if cat == "info_open_closed":
        return (f"Standard Italian has [{exp}] here; you said {heard}. Open and closed e/o vary by region, "
                f"so this is not counted as a mistake.")
    if cat == "info_s_voicing":
        return (f"Standard Italian has [{exp}] here; you said {heard}. Between vowels, s is voiced in the north "
                f"and voiceless in the south: not counted as a mistake.")
    if cat == "info_raddoppiamento":
        after = f" after “{prev_word}”" if prev_word else ""
        return (f"You doubled this consonant{after} (raddoppiamento sintattico, as in “a casa” → [akˈkaːza]). "
                f"That's standard in central and southern Italy: not a mistake.")
    return f"[{exp}]: {cat}"


# ---------------------------------------------------------------- audio


def _mp3_uri(audio: np.ndarray, sr: int) -> str:
    import soundfile as sf

    buf = io.BytesIO()
    try:
        sf.write(buf, np.asarray(audio, dtype=np.float32), sr, format="MP3")
        mime = "audio/mpeg"
    except Exception:  # noqa: BLE001 - older libsndfile without MP3: fall back to wav
        buf = io.BytesIO()
        sf.write(buf, np.asarray(audio, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
        mime = "audio/wav"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------- data


def _syllables(wp) -> tuple[list[str], int | None, list[str]]:
    s = syllabify(wp.text, wp.pron)
    sylls, stressed = (s.syllables, s.stressed) if s else ([wp.text], None)
    alts: list[str] = []
    current = wp.pron.stress_from_end()
    for pos in wp.stress_options:
        if pos == current:
            continue
        p = copy.deepcopy(wp.pron)
        p.set_stress_from_end(pos)
        a = syllabify(wp.text, p)
        if a and a.text not in alts:
            alts.append(a.text)
    return sylls, stressed, alts


def _caps(sylls: list[str], k: int) -> str:
    return "-".join(x.upper() if j == k else x for j, x in enumerate(sylls))


def stress_message(st, sylls: list[str], stressed: int | None) -> str:
    """What the stress check found, phrased as what to do."""
    if st is None or not st.checked:
        return f"Not checked: {st.reason}." if st is not None and st.reason else ""
    if st.verdict == "unclear":
        return ("Aloud can't judge the stress of this word reliably: its measurement gets the reference reading "
                "wrong too. Compare yourself with ▶ Reference by ear.")
    if st.verdict in ("ok", "unsure"):
        return "Stress sounds right." if st.verdict == "ok" else (
            "Stress sounds about right (another syllable was close).")
    n = len(sylls)
    if stressed is not None and st.heard and len(st.syllables) == n and n > 1:
        h = n - st.heard
        right, yours = _caps(sylls, stressed), _caps(sylls, h)
        if st.verdict == "wrong":
            return (f"Put the stress on “{sylls[stressed]}”: {right}. You stressed “{sylls[h]}” ({yours}). "
                    f"Make “{sylls[stressed]}” longer and stronger, and keep “{sylls[h]}” short.")
        return (f"Check the stress: it should be {right}, but “{sylls[h]}” stood out more ({yours}). "
                f"Compare with the reference.")
    heard = _ORD.get(st.heard, f"{st.heard}th-to-last")
    expected = " or ".join(_ORD.get(e, str(e)) for e in st.expected)
    lead = "Put the stress on" if st.verdict == "wrong" else "Check the stress: it belongs on"
    return f"{lead} the {expected} syllable; the {heard} one stood out more."


def _stress_json(st, sylls: list[str], stressed: int | None) -> dict:
    if st is None:
        return {"checked": False, "verdict": "unchecked", "message": ""}
    out = {"checked": st.checked, "verdict": st.verdict, "margin": round(float(st.margin), 2),
           "message": stress_message(st, sylls, stressed), "prominence": None, "heard_index": None}
    n = len(sylls)
    if st.checked and len(st.syllables) == n:
        out["prominence"] = [round(float(x.prominence), 2) for x in st.syllables]
        out["heard_index"] = n - st.heard if st.heard else None
    return out


def word_json(res, scores, wi: int, dictionary: bool = True) -> dict:
    w, ws = res.words[wi], scores[wi]
    sylls, stressed, alts = _syllables(w.wp)
    prev = res.words[wi - 1].wp.text if wi > 0 else None
    findings = [
        {"severity": p.severity, "category": p.category, "name": CATEGORY_NAMES.get(p.category, p.category),
         "expected": p.ipa, "heard": p.heard_as, "message": explain(p, prev)}
        for p in ws.phones if p.severity != "ok"
    ]
    findings.sort(key=lambda f: f["severity"] != "error")
    return {
        "i": wi, "token": w.token.index, "text": w.wp.text, "syllables": sylls, "stressed": stressed,
        "alternatives": alts, "ipa": w.wp.pron.ipa(), "heard": " ".join(d.token for d in w.recognized),
        "start": round(w.start, 3), "end": round(w.end, 3), "verdict": ws.verdict, "score": ws.score,
        "findings": findings, "stress": _stress_json(ws.stress, sylls, stressed), "ref": espeak_string(w.wp.pron),
        "dict": w.wp.lookup_form.lower() if dictionary else None, "notes": w.wp.notes,
        "attempts": [{"start": round(a.start, 3), "end": round(a.end, 3), "complete": a.complete,
                      "heard": "".join(d.token for d in a.heard)} for a in w.attempts],
    }


def needs_work(word: dict) -> bool:
    return word["verdict"] == "error" or word["stress"]["verdict"] in ("wrong", "listen")


def report_data(res, scores, title: str, reference_voice: str | None = "paola", dictionary: bool = True,
                take: str | None = None, labels: dict | None = None, ref=None) -> dict:
    from .reference import build_reference, sentences

    if ref is None and reference_voice:
        try:
            ref = build_reference(res, reference_voice)
        except Exception as e:  # noqa: BLE001 - the report works without a reference
            log.warning("No reference audio: %s", e)
    dict_cache: dict[str, list[dict]] = {}
    if dictionary:
        try:
            from .dictionary import lookup

            for w in res.words:
                key = w.wp.lookup_form.lower()
                if key not in dict_cache:
                    dict_cache[key] = [e.to_json() for e in lookup(key)][:6]
        except Exception as e:  # noqa: BLE001
            log.warning("Dictionary unavailable: %s", e)

    words = [word_json(res, scores, wi, dictionary) for wi in range(len(res.words))]
    sents = ref.sentences if ref else sentences(res)
    sentence_rows = []
    for si, ids in enumerate(sents):
        toks = [res.words[i].token for i in ids]
        a, b = toks[0].start, toks[-1].end
        while b < len(res.text) and res.text[b] in ".!?;:,»”\"'":
            b += 1
        sentence_rows.append({
            "words": ids, "text": res.text[a:b],
            "mine": [round(res.words[ids[0]].start, 3), round(res.words[ids[-1]].end, 3)],
            "ref": [round(x, 3) for x in ref.sentence_spans[si]] if ref else None,
        })
        for i in ids:
            words[i]["sentence"] = si
    if ref:
        for i, span in enumerate(ref.word_spans):
            words[i]["ref_ctx"] = [round(span[0], 3), round(span[1], 3)] if span else None
        for i, key in ref.heard.items():
            words[i]["heard_ref"] = key
    tokens = []
    for t in res.tokens:
        ids = [x["i"] for x in words if x["token"] == t.index]
        tokens.append({"i": t.index, "text": t.text, "start": t.start, "end": t.end, "kind": t.kind, "words": ids})

    return {
        "title": title, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "duration": round(res.duration, 2),
        "text": res.text, "tokens": tokens, "words": words, "sentences": sentence_rows, "dictionary": dict_cache,
        "audio": _mp3_uri(res.audio, 16000) if res.audio is not None else None,
        "reference": _mp3_uri(ref.audio, ref.sr) if ref else None,
        "refs": {k: _mp3_uri(v, ref.sr) for k, v in ref.isolated.items()} if ref else {},
        "take": take, "labels": labels, "categories": [c for c in CATEGORY_NAMES if not c.startswith("info")],
        "category_names": CATEGORY_NAMES,
    }


ASSETS = Path(__file__).with_name("assets")


def render(data: dict, served: bool = False) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = (ASSETS / "report.html").read_text(encoding="utf-8")
    return (page.replace("__TITLE__", html.escape(data["title"]))
            .replace("/*__RECORDER__*/", (ASSETS / "recorder.js").read_text(encoding="utf-8"))
            .replace("__SERVED__", "true" if served else "false")
            .replace("__DATA__", payload))


def build_html(res, scores, title: str, reference_voice: str | None = "paola", dictionary: bool = True,
               take: str | None = None, labels: dict | None = None, served: bool = False, ref=None) -> str:
    return render(report_data(res, scores, title, reference_voice, dictionary, take, labels, ref), served)
