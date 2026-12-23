"""Optional local web page: record, read the report, label it, practise.

    uv sync --extra web
    uv run aloud serve            # http://127.0.0.1:8765

Everything stays on this machine. The browser records the microphone and
encodes 16 kHz WAV itself; this server runs the same pipeline as
``aloud score``. Takes are saved to ``recordings/`` like ``aloud record``, so
labels made here feed ``aloud eval-recordings``.

Routes:
    GET  /                      record a passage; list of your takes
    POST /score                 score a new recording (saves a take) → report
    GET  /takes/{take}          a take's report, with labelling and practice
    GET  /takes/{take}/labels   its labels.json
    POST /takes/{take}/labels   save labels.json
    POST /takes/{take}/rescore  re-score with the current code
    POST /practice              score a short try (a word or a sentence) → JSON
"""

from __future__ import annotations

import html
import json
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

ROOT = Path(__file__).resolve().parents[2]
PASSAGES = ROOT / "eval" / "passages"
RECORDINGS = ROOT / "recordings"
ASSETS = Path(__file__).with_name("assets")
log = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_app):
    from .acoustic import default_recognizer

    default_recognizer()  # load the model before the first request
    yield


app = FastAPI(title="Aloud", lifespan=_lifespan)


def _passages() -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8").strip() for p in sorted(PASSAGES.glob("*.txt"))}


def _take(name: str) -> Path:
    """A take folder by name; only existing folders under recordings/ (no path tricks)."""
    if RECORDINGS.exists():
        for p in RECORDINGS.iterdir():
            if p.name == name and p.is_dir():
                return p
    raise HTTPException(404, f"No take called {name!r}")


def _load(upload: UploadFile):
    from .acoustic import load_audio
    from .record import level_check

    suffix = Path(upload.filename or "take.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix) as f:
        f.write(upload.file.read())
        f.flush()
        try:
            samples = load_audio(f.name)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"Could not read the audio ({e}). Use wav, flac, mp3 or ogg.") from e
    warning = level_check(samples)
    if warning and ("silent" in warning or "shorter" in warning):
        raise HTTPException(400, f"The recording is unusable: {warning}.")
    return samples


def _takes_html() -> str:
    from .takes import list_takes, read_labels, title_of

    if not RECORDINGS.exists():
        return '<p class="muted">No takes yet.</p>'
    rows = []
    for t in reversed(list_takes(RECORDINGS)):
        lab = read_labels(t) or {}
        state = "labelled" if lab.get("labelled") else "not labelled"
        report = "" if (t / "report.html").exists() else " · no report yet"
        rows.append(f'<li><a href="/takes/{html.escape(t.name)}">{html.escape(title_of(t))}</a> '
                    f'<span class="muted">· {state}{report}</span></li>')
    return "<ul>" + "".join(rows) + "</ul>" if rows else '<p class="muted">No takes yet.</p>'


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    opts = "".join(f'<option value="{html.escape(k)}">{html.escape(k)}</option>' for k in _passages())
    return ((ASSETS / "serve.html").read_text(encoding="utf-8")
            .replace("__OPTIONS__", opts)
            .replace("__PASSAGES__", json.dumps(_passages(), ensure_ascii=False).replace("</", "<\\/"))
            .replace("__TAKES__", _takes_html())
            .replace("/*__RECORDER__*/", (ASSETS / "recorder.js").read_text(encoding="utf-8")))


@app.post("/score")
def score(
    audio: UploadFile = File(...),
    text: str = Form(""),
    name: str = Form("passage"),
    image: UploadFile | None = File(None),
):
    import numpy as np

    from .record import save_take
    from .takes import analyse_and_score, write_take_reports

    if image is not None and image.filename:
        from .ocr import ocr_image

        with tempfile.NamedTemporaryFile(suffix=Path(image.filename).suffix) as f:
            f.write(image.file.read())
            f.flush()
            text = ocr_image(Path(f.name))
    if not text.strip():
        raise HTTPException(400, "No passage: type one, pick one, or upload a photo.")
    samples = _load(audio)
    safe = "".join(c for c in name if c.isalnum() or c in "-_") or "passage"
    try:  # before saving, so a recording that can't be scored doesn't leave a broken take behind
        res, scores, ref = analyse_and_score(text.strip(), samples)
    except ValueError as e:  # no words in the text, or far too short for it
        raise HTTPException(400, f"Couldn't match the recording to the text ({e}).") from e
    take = save_take(RECORDINGS, PASSAGES / f"{safe}.txt", text.strip(), np.asarray(samples, dtype=np.float32), "browser")
    write_take_reports(take, res, scores, ref)
    return JSONResponse({"take": take.name, "url": f"/takes/{take.name}"})


@app.get("/takes/{name}", response_class=HTMLResponse)
def take_report(name: str) -> str:
    from .takes import score_take

    take = _take(name)
    if not (take / "report.html").exists():
        score_take(take)
    page = (take / "report.html").read_text(encoding="utf-8")
    back = '<a href="/" style="float:right;font-size:14px;color:inherit">← all takes · record again</a>'
    return page.replace("const SERVED = false;", "const SERVED = true;", 1).replace("<header>", "<header>" + back, 1)


@app.get("/takes/{name}/labels")
def get_labels(name: str):
    from .takes import read_labels

    return JSONResponse(read_labels(_take(name)) or {})


@app.post("/takes/{name}/labels")
async def save_labels(name: str, request: Request):
    take = _take(name)
    try:
        labels = await request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(400, "not JSON") from e
    if not isinstance(labels, dict) or not isinstance(labels.get("words"), list):
        raise HTTPException(400, "expected {words: [...]}")
    (take / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"saved": True}


@app.post("/takes/{name}/rescore")
def rescore(name: str):
    from .takes import score_take

    score_take(_take(name))
    return RedirectResponse(f"/takes/{name}", status_code=303)


@app.post("/practice")
def practice(audio: UploadFile = File(...), text: str = Form(...)):
    """Score a short try at a word or sentence; returns the same per-word data as the report."""
    from .report_html import word_json
    from .takes import analyse_and_score

    if not text.strip():
        raise HTTPException(400, "nothing to practise")
    samples = _load(audio)
    try:
        res, scores, _ref = analyse_and_score(text.strip(), samples)
    except ValueError as e:  # e.g. far too short for the text
        raise HTTPException(400, f"Couldn't match the recording to the text ({e}).") from e
    words = [word_json(res, scores, i, dictionary=False) for i in range(len(res.words))]
    ok = all(w["verdict"] != "error" and w["stress"]["verdict"] not in ("wrong", "listen") for w in words)
    return {"words": words, "pass": ok}
