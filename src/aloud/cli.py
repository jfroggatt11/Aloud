"""Command line: `aloud score`, `aloud say`, `aloud build-lexicon`."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .phones import CANONICAL

app = typer.Typer(add_completion=False, help="Aloud – Italian read-aloud pronunciation checker.")
console = Console()


def _canon(tokens: list[str]) -> str:
    s = "".join(tokens).replace("ː", "")
    for a, b in CANONICAL.items():
        s = s.replace(a, b)
    return re.sub(r"(.)\1", r"\1", s)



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
        res = analyse(passage, audio)

    table = Table(title=f"{audio.name}  ({res.duration:.1f}s)", show_lines=False)
    for col in ("token", "word", "expected", "model tokens", "heard", "time", ""):
        table.add_column(col)
    for w in res.words:
        exp, heard = w.expected_tokens, [d.token for d in w.recognized]
        same = _canon(exp) == _canon(heard)
        stress = "" if not w.wp.stress_options else f" [dim]({w.wp.stress_source})[/dim]"
        table.add_row(
            w.token.text if w.token.kind == "number" else "",
            w.wp.text,
            w.wp.pron.ipa() + stress,
            " ".join(exp),
            " ".join(heard),
            f"{w.start:5.2f}–{w.end:5.2f}",
            "[green]✓[/green]" if same else "[yellow]≠[/yellow]",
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
        json_out.write_text(json.dumps(_to_json(res), ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"Wrote {json_out}")


def _to_json(res) -> dict:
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
                "phones": [
                    {"ipa": w.wp.pron.phones[i].ipa(), "start": round(a, 3), "end": round(b, 3)}
                    for i, a, b in w.phone_spans
                ],
                "notes": w.wp.notes,
            }
            for w in res.words
        ],
    }


@app.command()
def say(
    text: str,
    out: Path = typer.Option(Path("say.wav"), "-o"),
    raw: bool = typer.Option(False, help="Pass text to Piper as-is (Piper then reads numbers its own way)."),
) -> None:
    """Synthesize `text` with the local Piper voice (numbers expanded the way Aloud expects)."""
    from .normalize import spoken_text
    from .tts import synthesize

    synthesize(text if raw else spoken_text(text), out)
    console.print(f"Wrote {out}")


@app.command("build-lexicon")
def build_lexicon_cmd() -> None:
    """(Re)build the Wiktionary stress lexicon cache."""
    from .lexicon import build_lexicon

    console.print(f"{len(build_lexicon())} words")


if __name__ == "__main__":
    app()
