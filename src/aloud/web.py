"""Optional local web page: pick a passage, record in the browser, get the report.

    uv sync --extra web
    uv run aloud serve            # http://127.0.0.1:8765

Everything stays on this machine: the page records with the browser's
microphone, encodes 16 kHz WAV in JavaScript, posts it to this local server,
which runs the same pipeline as ``aloud score`` and returns the HTML report.
Takes are saved to ``recordings/`` like ``aloud record`` (with labels.json),
so they feed ``aloud eval-recordings`` too.
"""

from __future__ import annotations

import html
import io
import json
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parents[2]
PASSAGES = ROOT / "eval" / "passages"
log = logging.getLogger(__name__)

RECORDINGS = ROOT / "recordings"


def _passages() -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8").strip() for p in sorted(PASSAGES.glob("*.txt"))}


@asynccontextmanager
async def _lifespan(_app):
    from .acoustic import default_recognizer

    default_recognizer()  # load the model before the first request
    yield


app = FastAPI(title="Aloud", lifespan=_lifespan)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    opts = "".join(f'<option value="{html.escape(k)}">{html.escape(k)}</option>' for k in _passages())
    return _PAGE.replace("__OPTIONS__", opts).replace("__PASSAGES__", json.dumps(_passages(), ensure_ascii=False).replace("</", "<\\/"))


@app.post("/score", response_class=HTMLResponse)
def score(
    audio: UploadFile = File(...),
    text: str = Form(""),
    name: str = Form("passage"),
    image: UploadFile | None = File(None),
    save: bool = Form(True),
) -> str:
    import numpy as np

    from .acoustic import default_recognizer, load_audio
    from .pipeline import analyse
    from .record import label_template, level_check, save_take
    from .report_html import build_html
    from .score_sounds import score_sounds
    from .score_stress import score_stress

    if image is not None and image.filename:
        from .ocr import ocr_image

        with tempfile.NamedTemporaryFile(suffix=Path(image.filename).suffix) as f:
            f.write(image.file.read())
            f.flush()
            text = ocr_image(Path(f.name))
    if not text.strip():
        raise HTTPException(400, "No passage: type one, pick one, or upload a photo.")
    suffix = Path(audio.filename or "take.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix) as f:
        f.write(audio.file.read())
        f.flush()
        try:
            samples = load_audio(f.name)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"Could not read the audio ({e}). Use wav, flac, mp3 or ogg.") from e
    warning = level_check(samples)
    if warning and ("silent" in warning or "shorter" in warning):
        raise HTTPException(400, f"The recording is unusable: {warning}.")

    rec = default_recognizer()
    res = analyse(text, samples, rec)
    scores = score_sounds(res, rec.vocab, rec.blank_id)
    for ws, st in zip(scores, score_stress(res)):
        ws.stress = st
    safe = "".join(c for c in name if c.isalnum() or c in "-_") or "passage"
    page = build_html(res, scores, safe)
    if save:
        take = save_take(RECORDINGS, Path(f"{safe}.txt"), text.strip(), np.asarray(samples, dtype=np.float32), "browser")
        (take / "labels.json").write_text(json.dumps(label_template(res.words, text), ensure_ascii=False, indent=2), encoding="utf-8")
        (take / "report.html").write_text(page, encoding="utf-8")
        log.warning("Saved take %s", take)
    back = '<a href="/" style="float:right;font-size:14px;color:inherit">← read again</a>'
    return page.replace("<header>", "<header>" + back, 1)


_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aloud</title>
<style>
  :root { --ink:#1d1d1f; --muted:#6e6e73; --line:#e3e3e8; --bg:#fafafa; --card:#fff; --rec:#c62828; }
  @media (prefers-color-scheme: dark) { :root { --ink:#f2f2f2; --muted:#a1a1a6; --line:#38383c; --bg:#161618; --card:#1f1f22; --rec:#ff6b6b; } }
  body { margin:0; font:16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color:var(--ink); background:var(--bg); }
  main { max-width: 760px; margin: 32px auto; padding: 0 20px; }
  h1 { font-size: 24px; margin: 0 0 4px; } .muted { color: var(--muted); font-size: 14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px 22px; margin:18px 0; }
  textarea { width:100%; min-height:150px; font:19px/1.6 inherit; font-family:inherit; padding:10px 12px; border-radius:8px;
             border:1px solid var(--line); background:var(--bg); color:var(--ink); box-sizing:border-box; }
  select, button, input[type=file] { font:inherit; font-size:15px; }
  button { padding:8px 16px; border-radius:8px; border:1px solid var(--line); background:var(--bg); color:var(--ink); cursor:pointer; margin-right:8px; }
  button.primary { background:var(--ink); color:var(--card); border-color:var(--ink); }
  button:disabled { opacity:.4; cursor:default; }
  #rec.on { background:var(--rec); color:#fff; border-color:var(--rec); }
  .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin:10px 0; }
  #meter { height:6px; background:var(--line); border-radius:3px; overflow:hidden; flex:1; min-width:120px; }
  #meter div { height:100%; width:0; background:#2e7d32; transition: width .05s; }
  #status { min-height: 22px; }
</style></head>
<body><main>
  <h1>Aloud</h1>
  <div class="muted">Read an Italian passage aloud and get feedback on sounds and stress. Runs entirely on this computer.</div>

  <div class="card">
    <div class="row"><label>Passage <select id="pick"><option value="">— type or paste your own —</option>__OPTIONS__</select></label></div>
    <textarea id="text" placeholder="Incolla qui il testo…"></textarea>
    <div class="row muted">or a photo of the text: <input type="file" id="image" accept="image/*"></div>
  </div>

  <div class="card">
    <div class="row">
      <button id="rec">● Record</button>
      <div id="meter"><div></div></div>
      <span id="clock" class="muted">0:00</span>
    </div>
    <div class="row"><audio id="playback" controls hidden></audio></div>
    <div class="row muted">or upload a recording: <input type="file" id="upload" accept="audio/*"></div>
    <div class="row"><label class="muted"><input type="checkbox" id="save" checked> save the take to recordings/ for labelling</label></div>
    <div class="row"><button id="go" class="primary" disabled>Check my reading</button><span id="status" class="muted"></span></div>
  </div>
</main>
<script id="passages" type="application/json">__PASSAGES__</script>
<script>
(() => {
  const $ = (id) => document.getElementById(id);
  const P = JSON.parse($("passages").textContent);
  $("pick").onchange = () => { if ($("pick").value) $("text").value = P[$("pick").value]; };

  // ---- recording: raw PCM through Web Audio, encoded as 16 kHz mono WAV
  let ctx, stream, node, src, chunks = [], wav = null, t0 = 0, timer = null;
  async function start() {
    stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
    ctx = new AudioContext();
    src = ctx.createMediaStreamSource(stream);
    node = ctx.createScriptProcessor(4096, 1, 1);
    chunks = [];
    node.onaudioprocess = (e) => {
      const x = e.inputBuffer.getChannelData(0);
      chunks.push(new Float32Array(x));
      let peak = 0; for (let i = 0; i < x.length; i++) peak = Math.max(peak, Math.abs(x[i]));
      $("meter").firstElementChild.style.width = Math.min(100, peak * 140) + "%";
    };
    src.connect(node); node.connect(ctx.destination);
    t0 = Date.now();
    timer = setInterval(() => { const s = Math.floor((Date.now() - t0) / 1000); $("clock").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }, 250);
    $("rec").classList.add("on"); $("rec").textContent = "■ Stop";
  }
  function stop() {
    clearInterval(timer);
    node.disconnect(); src.disconnect(); stream.getTracks().forEach((t) => t.stop());
    const rate = ctx.sampleRate; ctx.close();
    const n = chunks.reduce((a, c) => a + c.length, 0), all = new Float32Array(n);
    let o = 0; for (const c of chunks) { all.set(c, o); o += c.length; }
    wav = encodeWav(resample(all, rate, 16000), 16000);
    $("playback").src = URL.createObjectURL(wav); $("playback").hidden = false;
    $("meter").firstElementChild.style.width = "0";
    $("rec").classList.remove("on"); $("rec").textContent = "● Record again";
    $("go").disabled = false;
  }
  function resample(x, from, to) {
    if (from === to) return x;
    const r = from / to, n = Math.floor(x.length / r), y = new Float32Array(n);
    for (let i = 0; i < n; i++) {  // average over each output sample's span (simple anti-aliasing)
      const a = Math.floor(i * r), b = Math.min(x.length, Math.floor((i + 1) * r));
      let s = 0; for (let j = a; j < b; j++) s += x[j]; y[i] = s / Math.max(1, b - a);
    }
    return y;
  }
  function encodeWav(x, rate) {
    const buf = new ArrayBuffer(44 + x.length * 2), v = new DataView(buf);
    const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    str(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
    v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, x.length * 2, true);
    for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 0x7fff, true);
    return new Blob([buf], {type: "audio/wav"});
  }
  $("rec").onclick = () => ($("rec").classList.contains("on") ? stop() : start().catch((e) => $("status").textContent = "Microphone unavailable: " + e.message));
  $("upload").onchange = () => { if ($("upload").files[0]) { wav = $("upload").files[0]; $("go").disabled = false; } };

  $("go").onclick = async () => {
    const fd = new FormData();
    fd.append("text", $("text").value);
    fd.append("name", $("pick").value || "passage");
    fd.append("save", $("save").checked);
    fd.append("audio", wav, wav.name || "take.wav");
    if ($("image").files[0]) fd.append("image", $("image").files[0]);
    $("go").disabled = true; $("status").textContent = "Analysing… (a few seconds)";
    try {
      const r = await fetch("/score", {method: "POST", body: fd});
      const body = await r.text();
      if (!r.ok) { let m = body; try { m = JSON.parse(body).detail; } catch (e) {} throw new Error(m); }
      document.open(); document.write(body); document.close();
    } catch (e) { $("status").textContent = e.message; $("go").disabled = false; }
  };
})();
</script>
</body></html>
"""
