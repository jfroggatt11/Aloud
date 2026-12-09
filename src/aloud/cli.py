"""Command line: `aloud score`, `aloud say`, `aloud build-lexicon`."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(add_completion=False, help="Aloud – Italian read-aloud pronunciation checker.")
console = Console()


@app.command()
def score(
    audio: Path = typer.Option(..., exists=True, help="Recording (wav/m4a/...)."),
    text: Optional[Path] = typer.Option(None, exists=True, help="Passage as a text file."),
    image: Optional[Path] = typer.Option(None, exists=True, help="Photo of the passage (OCR)."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write the per-word report as JSON."),
    verbose: bool = typer.Option(False, "-v", help="Log stress decisions and fallbacks."),
) -> None:
    """Align a recording against its passage and show expected vs. heard phonemes per word."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s")
    from .pipeline import analyse

    if text:
        passage = text.read_text(encoding="utf-8")
    elif image:
        from .ocr import ocr_image

        passage = ocr_image(image)
        console.print(f"[dim]OCR:[/dim] {passage}")
    else:
        raise typer.BadParameter("give --text or --image")

    with console.status("Running acoustic model…"):
        from .acoustic import default_recognizer
        from .score_sounds import score_sounds

        rec = default_recognizer()
        res = analyse(passage, audio, rec)
        scores = score_sounds(res, rec.vocab, rec.blank_id)

    table = Table(title=f"{audio.name}  ({res.duration:.1f}s)", show_lines=False)
    for col in ("token", "word", "expected", "heard (free decoding)", "score", "result", "time"):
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

    if json_out:
        json_out.write_text(json.dumps(_to_json(res, scores), ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"Wrote {json_out}")


def _to_json(res, scores) -> dict:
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
            }
            for w, ws in zip(res.words, scores)
        ],
    }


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


@app.command("build-lexicon")
def build_lexicon_cmd() -> None:
    """(Re)build the Wiktionary stress lexicon cache."""
    from .lexicon import build_lexicon

    console.print(f"{len(build_lexicon())} words")


if __name__ == "__main__":
    app()
