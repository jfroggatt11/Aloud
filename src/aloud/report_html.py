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
import re
from datetime import datetime

import numpy as np

from .phones import espeak_string
from .syllables import syllabify

log = logging.getLogger(__name__)

CATEGORY_NAMES = {
    "soft_hard_c": "soft / hard c", "soft_hard_g": "soft / hard g", "gli": "gli", "gn": "gn", "sc": "sc",
    "geminate": "double consonant", "z_voicing": "z", "vowel": "vowel", "other": "missing sound",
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


def _reference_audio(res, voice: str) -> tuple[dict[str, str], str | None]:
    """Per-word reference clips (keyed by espeak string) and the whole passage."""
    from .tts import synthesize_array

    refs: dict[str, str] = {}
    for w in res.words:
        key = espeak_string(w.wp.pron)
        if key in refs:
            continue
        try:
            audio, sr = synthesize_array(f"[[ {key} ]]", voice=voice, length_scale=1.1)
            refs[key] = _mp3_uri(np.concatenate([audio, np.zeros(sr // 10, dtype=np.float32)]), sr)
        except Exception as e:  # noqa: BLE001
            log.warning("No reference audio for %s: %s", w.wp.text, e)
    # Whole passage: original punctuation, each word as raw phonemes with the expected stress.
    passage = None
    try:
        parts: list[str] = []
        pos = 0
        by_token: dict[int, list] = {}
        for w in res.words:
            by_token.setdefault(w.token.index, []).append(w)
        for t in res.tokens:
            gap = res.text[pos : t.start]
            parts.append(re.sub(r"[^.,;:!?\s]", " ", gap))
            parts.append(" ".join(f"[[ {espeak_string(w.wp.pron)} ]]" for w in by_token.get(t.index, [])))
            pos = t.end
        parts.append(re.sub(r"[^.,;:!?\s]", " ", res.text[pos:]))
        audio, sr = synthesize_array(re.sub(r"\s+", " ", "".join(parts)).strip(), voice=voice)
        passage = _mp3_uri(audio, sr)
    except Exception as e:  # noqa: BLE001
        log.warning("No reference audio for the passage: %s", e)
    return refs, passage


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


def _stress_json(st, n_syll: int) -> dict:
    if st is None:
        return {"checked": False, "verdict": "unchecked", "message": ""}
    out = {"checked": st.checked, "verdict": st.verdict, "confidence": round(st.confidence, 2), "prominence": None}
    if not st.checked:
        out["message"] = f"Not checked: {st.reason}." if st.reason else "Not checked."
        return out
    heard = _ORD.get(st.heard, f"{st.heard}th-to-last")
    expected = " or ".join(_ORD.get(e, str(e)) for e in st.expected)
    if st.verdict == "ok":
        out["message"] = "Stress sounds right."
    elif st.verdict == "wrong":
        out["message"] = (f"The stress seems to fall on the {heard} syllable; it should be on the {expected} "
                          f"(confidence {st.confidence:.0%}). Listen to the reference.")
    else:
        out["message"] = (f"The {heard} syllable was the most prominent, but not clearly enough to call it a mistake "
                          f"(the stress should be on the {expected}).")
    if len(st.syllables) == n_syll:
        out["prominence"] = [round(float(x.prominence), 2) for x in st.syllables]
        out["heard_index"] = n_syll - st.heard if st.heard else None
    return out


def report_data(res, scores, title: str, reference_voice: str | None = "paola", dictionary: bool = True) -> dict:
    refs, passage_ref = _reference_audio(res, reference_voice) if reference_voice else ({}, None)
    dict_cache: dict[str, list[dict]] = {}
    if dictionary:
        try:
            from .dictionary import lookup

            for w in res.words:
                key = w.wp.lookup_form.lower()
                if key not in dict_cache:
                    dict_cache[key] = [e.to_json() for e in lookup(key)][:6]
        except Exception as e:  # noqa: BLE001 - the report works without the dictionary
            log.warning("Dictionary unavailable: %s", e)

    words = []
    for wi, (w, ws) in enumerate(zip(res.words, scores)):
        sylls, stressed, alts = _syllables(w.wp)
        prev = res.words[wi - 1].wp.text if wi > 0 else None
        findings = [
            {"severity": p.severity, "category": p.category, "name": CATEGORY_NAMES.get(p.category, p.category),
             "expected": p.ipa, "heard": p.heard_as, "message": explain(p, prev),
             "start": round(p.start, 3), "end": round(p.end, 3)}
            for p in ws.phones if p.severity != "ok"
        ]
        findings.sort(key=lambda f: f["severity"] != "error")
        st = _stress_json(ws.stress, len(sylls))
        words.append({
            "i": wi, "token": w.token.index, "text": w.wp.text, "syllables": sylls, "stressed": stressed,
            "alternatives": alts, "ipa": w.wp.pron.ipa(), "heard": " ".join(d.token for d in w.recognized),
            "start": round(w.start, 3), "end": round(w.end, 3), "verdict": ws.verdict, "score": ws.score,
            "findings": findings, "stress": st, "ref": espeak_string(w.wp.pron),
            "dict": w.wp.lookup_form.lower() if dictionary else None, "notes": w.wp.notes,
        })
    tokens = []
    for t in res.tokens:
        ids = [x["i"] for x in words if x["token"] == t.index]
        tokens.append({"i": t.index, "text": t.text, "start": t.start, "end": t.end, "kind": t.kind, "words": ids})

    flagged = sum(1 for x in words if x["verdict"] == "error" or x["stress"]["verdict"] == "wrong")
    return {
        "title": title, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "duration": round(res.duration, 2),
        "text": res.text, "tokens": tokens, "words": words, "dictionary": dict_cache,
        "audio": _mp3_uri(res.audio, 16000) if res.audio is not None else None,
        "reference": passage_ref, "refs": refs, "flagged": flagged,
        "substitutions": res.substitutions,
    }


def build_html(res, scores, title: str, reference_voice: str | None = "paola", dictionary: bool = True) -> str:
    data = report_data(res, scores, title, reference_voice, dictionary)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload))


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aloud – __TITLE__</title>
<style>
  :root {
    --ink: #1d1d1f; --muted: #6e6e73; --line: #e3e3e8; --bg: #fafafa; --card: #fff;
    --err: #c62828; --err-bg: #fdecea; --info: #1565c0; --info-bg: #e8f0fb;
    --stress: #e65100; --stress-bg: #fff3e0; --ok: #2e7d32; --hl: #fff59d;
  }
  @media (prefers-color-scheme: dark) {
    :root { --ink: #f2f2f2; --muted: #a1a1a6; --line: #38383c; --bg: #161618; --card: #1f1f22;
      --err: #ff6b6b; --err-bg: #3a1f1f; --info: #6ea8ff; --info-bg: #1d2a3d;
      --stress: #ffab40; --stress-bg: #3a2a15; --ok: #66bb6a; --hl: #5c5200; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         color: var(--ink); background: var(--bg); }
  header { padding: 20px 28px 12px; border-bottom: 1px solid var(--line); background: var(--card); }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { color: var(--muted); font-size: 14px; }
  .players { display: flex; flex-wrap: wrap; gap: 18px; margin-top: 12px; align-items: center; }
  .players label { font-size: 13px; color: var(--muted); display: block; }
  audio { height: 34px; }
  main { display: grid; grid-template-columns: minmax(0, 3fr) minmax(300px, 2fr); gap: 24px; padding: 24px 28px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 20px 22px; }
  #passage { font-size: 21px; line-height: 2.1; white-space: pre-wrap; }
  .w { cursor: pointer; border-radius: 4px; padding: 1px 2px; border-bottom: 2px solid transparent; }
  .w:hover { background: var(--line); }
  .w.error { color: var(--err); background: var(--err-bg); border-bottom-color: var(--err); }
  .w.stress { color: var(--stress); background: var(--stress-bg); border-bottom-color: var(--stress); }
  .showinfo .w.info { border-bottom: 2px dotted var(--info); }
  .w.sel { outline: 2px solid var(--ink); }
  .w.now { background: var(--hl); }
  .legend { margin-top: 16px; font-size: 13px; color: var(--muted); display: flex; gap: 14px; flex-wrap: wrap; }
  .legend span.k { padding: 0 4px; border-radius: 3px; }
  #issues { margin-top: 20px; }
  #issues h2, #detail h2 { font-size: 15px; margin: 0 0 8px; }
  #issues ul { margin: 0; padding-left: 18px; }
  #issues li { cursor: pointer; margin: 3px 0; }
  #issues li:hover { text-decoration: underline; }
  #detail { position: sticky; top: 16px; align-self: start; }
  .big { font-size: 34px; font-weight: 600; letter-spacing: .5px; }
  .big .st { color: var(--stress); text-decoration: underline; text-underline-offset: 6px; }
  .alts { color: var(--muted); font-size: 14px; }
  .ipa { font-family: "Charis SIL", "Doulos SIL", "Gentium Plus", "Lucida Grande", serif; }
  .row { margin: 8px 0; }
  .row b { display: inline-block; min-width: 82px; color: var(--muted); font-weight: 500; font-size: 14px; }
  button { font: inherit; font-size: 14px; padding: 6px 12px; border-radius: 8px; border: 1px solid var(--line);
           background: var(--bg); color: var(--ink); cursor: pointer; margin: 4px 6px 4px 0; }
  button:hover { border-color: var(--muted); }
  button:disabled { opacity: .4; cursor: default; }
  .f { border-left: 3px solid var(--err); padding: 4px 10px; margin: 8px 0; background: var(--err-bg); border-radius: 0 6px 6px 0; }
  .f.info { border-color: var(--info); background: var(--info-bg); }
  .f.stress { border-color: var(--stress); background: var(--stress-bg); }
  .f.ok { border-color: var(--ok); background: transparent; }
  .f .cat { font-size: 12px; text-transform: uppercase; letter-spacing: .6px; color: var(--muted); }
  .bars { display: flex; gap: 6px; align-items: flex-end; height: 46px; margin: 6px 0 2px; }
  .bars div { flex: 1; background: var(--line); border-radius: 3px 3px 0 0; min-height: 3px; }
  .bars div.exp { background: var(--ok); }
  .bars div.heard { background: var(--stress); }
  .barlab { display: flex; gap: 6px; font-size: 12px; color: var(--muted); }
  .barlab span { flex: 1; text-align: center; }
  .dict { font-size: 14px; }
  .dict .pos { font-style: italic; color: var(--muted); }
  .dict ol { margin: 2px 0 8px; padding-left: 20px; }
  .muted { color: var(--muted); font-size: 13px; }
  footer { padding: 0 28px 28px; color: var(--muted); font-size: 13px; max-width: 900px; }
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <div class="sub" id="summary"></div>
  <div class="players">
    <div><label>Your reading</label><audio id="mine" controls preload="auto"></audio></div>
    <div id="refbox"><label>Reference (synthetic voice)</label><audio id="refall" controls preload="auto"></audio></div>
    <div><label>Speed</label>
      <button data-rate="1" class="rate">1×</button><button data-rate="0.75" class="rate">0.75×</button><button data-rate="0.6" class="rate">0.6×</button></div>
  </div>
</header>
<main>
  <section>
    <div class="card"><div id="passage"></div>
      <div class="legend">
        <span><span class="k w error">word</span> sound mistake</span>
        <span><span class="k w stress">word</span> stress on the wrong syllable</span>
        <label><input type="checkbox" id="showinfo"> underline <span class="k w info" style="border-bottom:2px dotted var(--info)">regional variants</span> (not mistakes)</label>
        <span>Click any word for details.</span>
      </div>
    </div>
    <div class="card" id="issues"></div>
  </section>
  <aside class="card" id="detail"><p class="muted">Click a word in the passage.</p></aside>
</main>
<footer>
  Sounds are scored with a phoneme recogniser and forced alignment; the stress check only flags a word when it is
  confident, so many stress slips go unflagged — compare with the reference when unsure.
  Open/closed e and o, voicing of s between vowels and raddoppiamento sintattico vary by region and are shown for
  information only. All processing ran locally.
</footer>
<script id="data" type="application/json">__DATA__</script>
<script>
(() => {
  const D = JSON.parse(document.getElementById("data").textContent);
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  let rate = 1;

  $("title").textContent = D.title;
  const nWords = D.words.length;
  $("summary").textContent = `${D.duration.toFixed(1)} s · ${nWords} words · ` +
    (D.flagged ? `${D.flagged} to work on` : "no mistakes found") + ` · ${D.generated}`;
  if (D.audio) $("mine").src = D.audio; else $("mine").parentElement.style.display = "none";
  if (D.reference) $("refall").src = D.reference; else $("refbox").style.display = "none";

  // ---- passage with clickable tokens
  const tokEls = {};
  const wordTok = {};
  const pass = $("passage");
  let pos = 0;
  const tokClass = (t) => {
    const ws = t.words.map((i) => D.words[i]);
    if (ws.some((w) => w.verdict === "error")) return "error";
    if (ws.some((w) => w.stress.verdict === "wrong")) return "stress";
    if (ws.some((w) => w.verdict === "info")) return "info";
    return "";
  };
  for (const t of D.tokens) {
    pass.appendChild(document.createTextNode(D.text.slice(pos, t.start)));
    const s = document.createElement("span");
    s.className = "w " + tokClass(t);
    s.textContent = D.text.slice(t.start, t.end);
    s.onclick = () => select(t.i);
    pass.appendChild(s);
    tokEls[t.i] = s;
    for (const i of t.words) wordTok[i] = t.i;
    pos = t.end;
  }
  pass.appendChild(document.createTextNode(D.text.slice(pos)));

  $("showinfo").onchange = (e) => document.body.classList.toggle("showinfo", e.target.checked);

  // ---- list of things to work on
  const issues = [];
  for (const w of D.words) {
    for (const f of w.findings) if (f.severity === "error") issues.push([w, f.name]);
    if (w.stress.verdict === "wrong") issues.push([w, "stress"]);
  }
  $("issues").innerHTML = "<h2>To work on</h2>" + (issues.length
    ? "<ul>" + issues.map(([w, n], k) => `<li data-w="${w.i}">${esc(w.text)} <span class="muted">— ${esc(n)}</span></li>`).join("") + "</ul>"
    : '<p class="muted">Nothing flagged. Well read!</p>');
  for (const li of $("issues").querySelectorAll("li")) li.onclick = () => select(wordTok[+li.dataset.w]);

  // ---- audio: precise segments of the recording through Web Audio
  let ctx = null, buffer = null, current = null;
  async function loadBuffer() {
    if (buffer || !D.audio) return buffer;
    ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
    const bytes = Uint8Array.from(atob(D.audio.split(",")[1]), (c) => c.charCodeAt(0));
    buffer = await ctx.decodeAudioData(bytes.buffer);
    return buffer;
  }
  async function playMine(start, end) {
    stopAll();
    const b = await loadBuffer();
    if (!b) return;
    if (ctx.state === "suspended") await ctx.resume();
    const src = ctx.createBufferSource();
    src.buffer = b;
    src.playbackRate.value = rate;
    src.connect(ctx.destination);
    const a = Math.max(0, start - 0.05), d = Math.min(b.duration, end + 0.08) - a;
    src.start(0, a, d);
    current = src;
  }
  let refAudio = null;
  function playRef(key) {
    stopAll();
    const uri = D.refs[key];
    if (!uri) return;
    refAudio = new Audio(uri);
    refAudio.preservesPitch = true;
    refAudio.playbackRate = rate;
    refAudio.play();
  }
  function stopAll() {
    if (current) { try { current.stop(); } catch (e) {} current = null; }
    if (refAudio) { refAudio.pause(); refAudio = null; }
  }
  for (const b of document.querySelectorAll(".rate")) {
    b.onclick = () => {
      rate = +b.dataset.rate;
      for (const a of [$("mine"), $("refall")]) { a.preservesPitch = true; a.playbackRate = rate; }
      for (const o of document.querySelectorAll(".rate")) o.disabled = o === b;
    };
    if (b.dataset.rate === "1") b.disabled = true;
  }

  // ---- karaoke highlight while the full recording plays
  let lit = null;
  function tick() {
    const t = $("mine").currentTime;
    const w = D.words.find((w) => t >= w.start && t < w.end);
    const el = w ? tokEls[wordTok[w.i]] : null;
    if (el !== lit) { if (lit) lit.classList.remove("now"); if (el) el.classList.add("now"); lit = el; }
    if (!$("mine").paused) requestAnimationFrame(tick);
  }
  $("mine").addEventListener("play", () => requestAnimationFrame(tick));
  $("mine").addEventListener("pause", () => { if (lit) lit.classList.remove("now"); lit = null; });

  // ---- detail panel
  let selected = null;
  function select(ti) {
    if (selected !== null) tokEls[selected].classList.remove("sel");
    selected = ti;
    tokEls[ti].classList.add("sel");
    const t = D.tokens.find((t) => t.i === ti);
    const ws = t.words.map((i) => D.words[i]);
    let h = "";
    if (t.kind === "number") h += `<p class="muted">“${esc(t.text)}” read as: <b>${esc(ws.map((w) => w.text).join(" "))}</b></p>`;
    for (const w of ws) h += wordHtml(w);
    $("detail").innerHTML = h;
    for (const b of $("detail").querySelectorAll("button[data-mine]")) {
      const w = D.words[+b.dataset.mine];
      b.onclick = () => playMine(w.start, w.end);
    }
    for (const b of $("detail").querySelectorAll("button[data-ref]")) b.onclick = () => playRef(D.words[+b.dataset.ref].ref);
    if (window.innerWidth < 860) $("detail").scrollIntoView({behavior: "smooth"});
  }

  function wordHtml(w) {
    const syl = w.syllables.map((s, k) => k === w.stressed && w.syllables.length > 1
      ? `<span class="st">${esc(s)}</span>` : esc(s)).join("-");
    let h = `<div style="margin-bottom:18px"><div class="big">${syl}</div>`;
    if (w.alternatives.length) h += `<div class="alts">also correct: ${w.alternatives.map(esc).join(", ")}</div>`;
    h += `<div class="row"><button data-mine="${w.i}" ${D.audio ? "" : "disabled"}>▶ You</button>` +
         `<button data-ref="${w.i}" ${D.refs[w.ref] ? "" : "disabled"}>▶ Reference</button></div>`;
    h += `<div class="row"><b>expected</b><span class="ipa">/${esc(w.ipa)}/</span></div>`;
    h += `<div class="row"><b>heard</b><span class="ipa">[${esc(w.heard || "–")}]</span></div>`;
    if (!w.findings.length && w.stress.verdict !== "wrong")
      h += `<div class="f ok">No problems found${w.stress.verdict === "ok" ? ", stress included" : ""}.</div>`;
    for (const f of w.findings)
      h += `<div class="f ${f.severity === "info" ? "info" : ""}"><div class="cat">${esc(f.name)}</div>${esc(f.message)}</div>`;
    const st = w.stress;
    if (st.checked) {
      h += `<div class="f ${st.verdict === "wrong" ? "stress" : st.verdict === "ok" ? "ok" : "info"}"><div class="cat">stress</div>${esc(st.message)}`;
      if (st.prominence) {
        const lo = Math.min(...st.prominence), hi = Math.max(...st.prominence), span = (hi - lo) || 1;
        h += `<div class="bars">` + st.prominence.map((p, k) =>
          `<div class="${k === w.stressed ? "exp" : ""} ${k === st.heard_index && k !== w.stressed ? "heard" : ""}" ` +
          `style="height:${10 + 90 * (p - lo) / span}%" title="prominence ${p}"></div>`).join("") + `</div>`;
        h += `<div class="barlab">` + w.syllables.map((s) => `<span>${esc(s)}</span>`).join("") + `</div>`;
        h += `<div class="muted">How prominent each syllable sounded (length, loudness, pitch). Green: where the stress belongs` +
             (st.verdict === "wrong" ? "; orange: where you put it." : ".") + `</div>`;
      }
      h += `</div>`;
    } else if (st.message) {
      h += `<div class="muted">Stress: ${esc(st.message)}</div>`;
    }
    const entries = w.dict ? D.dictionary[w.dict] || [] : [];
    if (entries.length) {
      h += `<div class="dict"><h2 style="margin-top:14px">Dictionary <span class="muted">(Wiktionary)</span></h2>`;
      for (const e of entries.slice(0, 4)) {
        h += `<div><b>${esc(e.word)}</b> <span class="pos">${esc(e.pos)}</span>` +
             (e.hyphenation.length ? ` · ${esc(e.hyphenation.join(", "))}` : "") +
             (e.ipa.length ? ` · <span class="ipa">${esc(e.ipa.join(", "))}</span>` : "") +
             `<ol>${e.glosses.slice(0, 4).map((g) => `<li>${esc(g)}</li>`).join("")}</ol>`;
        for (const [lemma, gl] of Object.entries(e.lemma_glosses || {}))
          h += `<div class="muted" style="margin:-4px 0 8px 20px"><b>${esc(lemma)}</b>: ${gl.slice(0, 3).map(esc).join("; ")}</div>`;
        h += `</div>`;
      }
      h += `</div>`;
    } else if (w.dict) {
      h += `<div class="muted">Not in the offline dictionary.</div>`;
    }
    for (const n of w.notes) h += `<div class="muted">${esc(n)}</div>`;
    return h + "</div>";
  }

  // #t=<token index> preselects a word (links from elsewhere, screenshots)
  const m = location.hash.match(/t=(\d+)/);
  if (m && tokEls[+m[1]] !== undefined) select(+m[1]);
  else if (issues.length) select(wordTok[issues[0][0].i]);
})();
</script>
</body>
</html>
"""
