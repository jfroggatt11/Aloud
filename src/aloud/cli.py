"""Command line: score, record, serve, lookup, say, eval-synthetic, eval-stress, eval-recordings, eval-swaps, build-lexicon."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from .takes import to_json
from rich.table import Table

app = typer.Typer(add_completion=False, help="Aloud – Italian read-aloud pronunciation checker.")
console = Console()


@app.command()
def score(
    audio: Path = typer.Option(..., exists=True, help="Recording (wav/m4a/...)."),
    text: Optional[Path] = typer.Option(None, exists=True, help="Passage as a text file."),
    image: Optional[Path] = typer.Option(None, exists=True, help="Photo of the passage (OCR)."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write the per-word report as JSON."),
    html_out: Optional[Path] = typer.Option(None, "--html", help="Write a self-contained HTML report (clickable words, audio)."),
    reference: str = typer.Option("paola", help="Reference voice in the HTML report: paola | riccardo | none."),
    verbose: bool = typer.Option(False, "-v", help="Log stress decisions and fallbacks."),
) -> None:
    """Align a recording against its passage and show expected vs. heard phonemes per word."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s")
    if text:
        passage = text.read_text(encoding="utf-8")
    elif image:
        from .ocr import ocr_image

        passage = ocr_image(image)
        console.print(f"[dim]OCR:[/dim] {passage}")
    else:
        raise typer.BadParameter("give --text or --image")

    ref_voice = None if reference == "none" else reference
    res, scores, ref = _analyse_and_print(passage, audio, audio.name, ref_voice)
    if json_out:
        json_out.write_text(json.dumps(to_json(res, scores), ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"Wrote {json_out}")
    if html_out:
        _write_html(res, scores, (text or image).stem, html_out, ref_voice, ref)


def _write_html(res, scores, title: str, out: Path, reference: str | None = "paola", ref=None) -> None:
    from .report_html import build_html

    with console.status("Writing HTML report (reference audio, dictionary)…"):
        out.write_text(build_html(res, scores, title, reference, ref=ref), encoding="utf-8")
    console.print(f"Wrote {out}  [dim](open it in a browser)[/dim]")


def _analyse_and_print(passage: str, audio, title: str, reference: str | None = "paola"):
    """Run the full analysis and print the per-word table. Returns (analysis, scores, reference)."""
    with console.status("Running acoustic model and reference check…"):
        from .takes import analyse_and_score

        res, scores, ref = analyse_and_score(passage, audio, reference)

    table = Table(title=f"{title}  ({res.duration:.1f}s)", show_lines=False)
    for col in ("token", "word", "expected", "heard (free decoding)", "score", "sounds", "stress", "time"):
        table.add_column(col)
    colour = {"ok": "green", "info": "cyan", "error": "red"}
    for w, ws in zip(res.words, scores):
        heard = " ".join(d.token for d in w.recognized)
        findings = [
            f"{p.ipa}→{p.heard_as} {p.category}" for p in ws.phones if p.severity != "ok"
        ]
        table.add_row(
            w.token.text if w.token.kind == "number" else "",
            f"[{colour[ws.verdict]}]{w.wp.text}[/]",
            w.wp.pron.ipa(),
            heard,
            f"{ws.score:.0f}",
            f"[{colour[ws.verdict]}]" + ("; ".join(findings) or "ok") + "[/]",
            _stress_cell(ws.stress),
            f"{w.start:5.2f}–{w.end:5.2f}",
        )
    console.print(table)
    if res.substitutions:
        console.print("[bold]espeak → model symbol substitutions:[/bold] " + ", ".join(f"{a}→{b}" for a, b in res.substitutions.items()))
    for t, k in res.variant_choice.items():
        console.print(f"[bold]{res.tokens[t].text}[/bold]: read as “{' '.join(res.tokens[t].variants[k])}” (variant {k + 1}/{len(res.tokens[t].variants)})")
    for w in res.words:
        for n in w.wp.notes:
            console.print(f"[dim]{w.wp.text}: {n}[/dim]")

    return res, scores, ref


_ORD = {1: "last", 2: "2nd-last", 3: "3rd-last", 4: "4th-last"}


def _stress_cell(st) -> str:
    if not st.checked:
        return "[dim]–[/dim]"
    if st.verdict == "ok":
        return "[green]ok[/green]"
    if st.verdict == "unclear":
        return "[dim]by ear[/dim]"
    heard = _ORD.get(st.heard, f"{st.heard}th-last")
    if st.verdict == "wrong":
        return f"[red]✗ on {heard} ({st.confidence:.0%})[/red]"
    if st.verdict == "listen":
        return f"[yellow]listen: {heard}[/yellow]"
    return f"[dim]? {heard}[/dim]"


@app.command()
def record(
    text: Optional[Path] = typer.Option(None, exists=True, help="Passage to read (e.g. eval/passages/p01_c_g.txt)."),
    device: Optional[str] = typer.Option(None, help="Input device index or name substring (see --list-devices)."),
    seconds: Optional[float] = typer.Option(None, help="Record for a fixed time instead of until Enter."),
    out: Path = typer.Option(Path("recordings"), help="Folder for takes."),
    no_score: bool = typer.Option(False, "--no-score", help="Only save the take."),
    list_devices: bool = typer.Option(False, "--list-devices", help="List input devices and exit."),
) -> None:
    """Show a passage, record yourself reading it, save the take and score it."""
    from rich.panel import Panel

    from .record import input_devices, label_template, level_check, pick_device, record as rec_audio, save_take

    if list_devices:
        for i, name in input_devices():
            console.print(f"{i:3d}  {name}")
        return
    if text is None:
        raise typer.BadParameter("give --text")
    passage = text.read_text(encoding="utf-8").strip()
    dev, dev_name = pick_device(device)
    console.print(Panel(passage, title=text.name, padding=(1, 2)))
    console.print(f"[dim]Microphone: {dev_name}[/dim]")
    if seconds is None:
        input("Press Enter to start recording… ")
    audio = rec_audio(dev, seconds, on_start=lambda: console.print(
        "[bold red]● Recording[/bold red] – " + ("press Enter to stop" if seconds is None else f"{seconds:.0f} s")))
    warning = level_check(audio)
    if warning:
        console.print(f"[yellow]Warning: {warning}[/yellow]")
        if "silent" in warning or "shorter" in warning:
            raise typer.Exit(1)
    take = save_take(out, text, passage, audio, dev_name)
    console.print(f"Saved {take}")
    if no_score:
        return
    res, scores, ref = _analyse_and_print(passage, audio, take.name)
    from .takes import write_take_reports

    with console.status("Writing the report (dictionary)…"):
        write_take_reports(take, res, scores, ref)
    console.print(f"Report: {take / 'report.html'}  [dim](or open it from `aloud serve` to label and practise)[/dim]")
    console.print(f"Label your mistakes in {take / 'labels.json'} (set \"labelled\": true when done).")


@app.command()
def rescore(
    root: Path = typer.Option(Path("recordings"), exists=True),
    take: Optional[str] = typer.Option(None, help="Only this take (folder name)."),
) -> None:
    """Re-score recorded takes with the current code and rewrite their reports (labels are kept)."""
    logging.basicConfig(level=logging.WARNING)
    from .takes import list_takes, score_take

    takes = [t for t in list_takes(root) if take in (None, t.name)]
    for t in takes:
        with console.status(f"Scoring {t.name}…"):
            res, scores = score_take(t)
        n_un = sum(s.stress.verdict == "unclear" for s in scores)
        n_err = sum(bool(s.errors) for s in scores)
        n_st = sum(s.stress.verdict == "wrong" for s in scores)
        n_li = sum(s.stress.verdict == "listen" for s in scores)
        n_re = sum(bool(w.attempts) for w in res.words)
        console.print(f"{t.name}: {n_err} sound, {n_st} stress, {n_li} listen, {n_un} stress unclear, {n_re} restarted")


@app.command("eval-recordings")
def eval_recordings(root: Path = typer.Option(Path("recordings"), exists=True)) -> None:
    """Compare the model with your hand labels on recorded takes."""
    logging.basicConfig(level=logging.WARNING)
    from .evaluate import evaluate_recordings

    with console.status("Scoring labelled takes…"):
        text = evaluate_recordings(root)
    print(text)


@app.command()
def say(
    text: str,
    out: Path = typer.Option(Path("say.wav"), "-o"),
    raw: bool = typer.Option(False, help="Pass text to the TTS as-is (it then reads numbers its own way)."),
    voice: str = typer.Option("paola", help="paola | riccardo | espeak"),
) -> None:
    """Synthesize `text` with the local Piper voice (numbers expanded the way Aloud expects)."""
    from .normalize import spoken_text
    from .tts import synthesize

    synthesize(text if raw else spoken_text(text), out, voice=voice)
    console.print(f"Wrote {out}")


@app.command("eval-synthetic")
def eval_synthetic(
    voices: str = typer.Option("paola,riccardo,espeak", help="Comma-separated TTS voices."),
    write_thresholds: bool = typer.Option(False, help="Save tuned thresholds to src/aloud/thresholds.json."),
) -> None:
    """Synthesize the error set, score it, and report detection / false-alarm rates."""
    logging.basicConfig(level=logging.WARNING)
    from .evaluate import ROOT, run

    with console.status("Synthesizing and scoring…"):
        run(voices.split(","), write_thresholds)
    print((ROOT / "eval" / "results_sounds.md").read_text())


@app.command("eval-stress")
def eval_stress(
    voices: str = typer.Option("paola,riccardo,espeak", help="Comma-separated TTS voices."),
    fit: bool = typer.Option(False, help="Save fitted weights/threshold to src/aloud/stress_config.json."),
) -> None:
    """Synthesize moved-stress errors, fit prominence weights, report detection / false alarms."""
    logging.basicConfig(level=logging.WARNING)
    from .evaluate import ROOT, run_stress

    with console.status("Synthesizing and measuring syllables…"):
        run_stress(voices.split(","), fit)
    print((ROOT / "eval" / "results_stress.md").read_text())


@app.command("eval-swaps")
def eval_swaps(
    root: Path = typer.Option(Path("recordings"), help="Folder of takes."),
    voices: str = typer.Option("paola,riccardo", help="Also test these TTS voices reading the passages ('' for none)."),
    jobs: int = typer.Option(3, min=1, help="Processes to use (each needs about 1.5 GB of memory)."),
) -> None:
    """Test on your own takes without hand labels: swap the expected sound or stress, see if Aloud notices."""
    logging.basicConfig(level=logging.WARNING)
    from .swaps import run

    with console.status("Swapping sounds and stress…"):
        text = run(root, [v for v in voices.split(",") if v], jobs)
    print(text)


@app.command()
def lookup(word: str) -> None:
    """Look a word up in the offline dictionary (Wiktionary via kaikki.org)."""
    from .dictionary import lookup as dict_lookup

    entries = dict_lookup(word)
    if not entries:
        console.print(f"“{word}” is not in the offline dictionary.")
        raise typer.Exit(1)
    for e in entries:
        head = f"[bold]{e.word}[/bold] [italic]{e.pos}[/italic]"
        if e.hyphenation:
            head += "  " + ", ".join(e.hyphenation)
        if e.ipa:
            head += "  " + ", ".join(e.ipa)
        console.print(head)
        for k, g in enumerate(e.glosses, 1):
            console.print(f"  {k}. {g}", highlight=False)
        for lemma, gl in e.lemma_glosses.items():
            console.print(f"     [dim]{lemma}: {'; '.join(gl[:3])}[/dim]", highlight=False)


@app.command()
def serve(port: int = typer.Option(8765), open_browser: bool = typer.Option(True, "--open/--no-open")) -> None:
    """Local web page: record in the browser and get the HTML report (needs `uv sync --extra web`)."""
    try:
        import uvicorn

        from .web import app as web_app
    except ImportError:
        console.print("The web page needs extra packages: [bold]uv sync --extra web[/bold]")
        raise typer.Exit(1)
    url = f"http://127.0.0.1:{port}"
    console.print(f"Aloud on {url}  (Ctrl-C to stop)")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(4.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(web_app, host="127.0.0.1", port=port, log_level="warning")


@app.command("build-lexicon")
def build_lexicon_cmd() -> None:
    """(Re)build the Wiktionary stress lexicon and the offline dictionary."""
    from .dictionary import build_dictionary
    from .lexicon import build_lexicon

    console.print(f"stress lexicon: {len(build_lexicon())} words")
    console.print(f"dictionary: {build_dictionary()} entries")


if __name__ == "__main__":
    app()
