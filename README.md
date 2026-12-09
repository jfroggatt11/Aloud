# Aloud: local Italian read-aloud checker (prototype)

Read an Italian passage aloud and get word-by-word feedback on sounds, stress
and numbers. Everything runs locally on CPU, with no cloud APIs.

**Status:** milestone 1 works: normalisation → G2P → phoneme recognition →
forced alignment, printing expected vs. recognised phonemes per word.
Scoring, the stress check and the HTML report come in milestones 2–4.

## Setup (macOS; Linux works the same with apt packages)

```sh
brew install espeak-ng tesseract tesseract-lang ffmpeg   # apt: espeak-ng tesseract-ocr-ita ffmpeg
uv sync
uv run aloud build-lexicon        # downloads the Wiktionary extract (~77 MB) and builds the stress lexicon
```

The first run downloads the following into `~/.cache/aloud` and `~/.cache/huggingface`
(override with `ALOUD_CACHE`):

| what | size | source |
|---|---|---|
| `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | ~1.2 GB | Hugging Face |
| Piper voice `it_IT-paola-medium` | 63 MB | Hugging Face (rhasspy/piper-voices) |
| kaikki.org Italian Wiktionary extract | 77 MB | kaikki.org |

**macOS only:** `phonemizer` can't find Homebrew's `libespeak-ng.dylib` by
itself. `aloud.config.setup_espeak()` sets `PHONEMIZER_ESPEAK_LIBRARY`
automatically. Nothing else in the project depends on the OS.

## Usage

```sh
uv run aloud say "Nel 1975 costava € 3,50." -o take.wav     # Piper reference (numbers expanded the Aloud way)
uv run aloud score --text passage.txt --audio take1.wav [--json out.json] [-v]
uv run aloud score --image photo.jpg --audio take1.wav
uv run pytest
```

## How it works

1. **Normalisation** (`normalize.py`). The passage is split into tokens with
   character offsets. Numbers are expanded with `num2words` plus rules: years,
   `21`, decimals with commas, `%`, `€` amounts, times, dates, `3º`/`1ª`,
   Roman numerals before *secolo* or after a name, `'900`. A number can have
   several readings (`14:30` → *quattordici e trenta* / *quattordici e mezza*).
   The pipeline aligns each reading against the audio and keeps the one that
   fits best.
2. **G2P** (`g2p.py`, `phones.py`, `lexicon.py`):
   - espeak-ng IPA is generated **per sentence**, because espeak de-stresses
     function words only in context, then split back into words.
   - Number words are phonemized piece by piece
     (*mille·nove·cento·settanta·cinque*), because espeak mis-reads the glued
     forms.
   - Stress comes from a lexicon built from Wiktionary IPA. Stress positions
     are counted in syllables from the end of the word, so elided forms like
     *dell'anno* still match *anno*. If espeak disagrees with the lexicon, the
     lexicon wins and the disagreement is logged. If the spelling allows
     several stresses (*capito*: càpito/capìto), all of them are accepted. A
     written accent in the passage (*càpito*) forces that stress.
3. **Recognition** (`acoustic.py`). wav2vec2 XLSR-53 fine-tuned on espeak
   phonemes, 50 frames per second. It sits behind the `PhonemeRecognizer`
   protocol (`vocab`, `blank_id`, `frame_rate`, `emissions()`), so a
   quantised or ONNX model can be swapped in.
4. **Alignment** (`align.py`). CTC Viterbi forced alignment in numpy, plus
   greedy free decoding. Long consonants keep espeak's own spelling (`tː` vs
   `ll`), since that's what the model was trained on. espeak symbols with no
   model token are mapped to the nearest equivalent (`dz` → `d z`) and listed
   in the output.

Large files (models, audio, lexicon) are never committed; see `.gitignore`.
