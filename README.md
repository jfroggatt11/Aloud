# Aloud: local Italian read-aloud checker (prototype)

Read an Italian passage aloud and get word-by-word feedback on sounds, stress
and numbers. Everything runs locally on CPU, with no cloud APIs.

**Status:** milestones 1–2 work: normalisation → G2P → phoneme recognition →
forced alignment → sound scoring, with a synthetic evaluation
(`eval/results_sounds.md`). The stress check and the HTML report come in
milestones 3–4.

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
uv run aloud say "Nel 1975 costava € 3,50." -o take.wav [--voice paola|riccardo|espeak]
uv run aloud score --text passage.txt --audio take1.wav [--json out.json] [-v]
uv run aloud score --image photo.jpg --audio take1.wav
uv run aloud eval-synthetic [--write-thresholds]   # synthetic error set → eval/results_sounds.md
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

5. **Sound scoring** (`score_sounds.py`). There are two measurements; see
   the module docstring for details.
   - **Substitutions (CTC GOP).** For each expected phone, plausible learner
     errors are spelled out as competing phone sequences:
     - `tʃ→k`, `k→tʃ` before e/i, `dʒ→ɡ`, `ɡ→dʒ`
     - `ʎ→l/lj/ɡl`, `ɲ→n/nj/ɡn`, `ʃ→sk/s`, `sk→ʃ`
     - `ts↔dz`, other vowels, deletion

     The total CTC log-likelihood of each competitor is compared with the
     expected sequence, in a window of ±2 words. The **margin** is
     `log P(expected) − log P(best competitor in the category)`. A few
     renderings the model gives *correct* speech count as "expected": it
     writes `ʎ` as `j` and `tʃ` as `ʃ`. A category fires when its margin is
     below `−threshold[category]` (`src/aloud/thresholds.json`).
   - **Double consonants (duration).** CTC cannot hear length: it prefers a
     single `t` even for a correct `tː`. So for stops and affricates between
     vowels, the energy dip between the vowels is measured and multiplied by
     the speaking rate (phones per second). A double is flagged as missing
     when this ratio is below `1 − threshold`. Doubled *l, m, n, r, s, f, v*
     are not judged yet (no reliable cue on this data).
   - **Regional variation is reported as `info`, never as an error.** This
     covers open vs. closed e/o, voicing of *s* between vowels, and
     raddoppiamento sintattico (a long stop after *a*, *è*, *che*, *tre*,
     final-stressed words, …). Vowels in function words (*di*, *il*, *la*,
     …) are not judged.
   - **Free decoding is supporting evidence only.** It is aligned with
     Needleman–Wunsch and reported (`alignment_ops` in the JSON), but it
     never raises an error by itself, because the model writes correct
     `tʃ` as `ʃ` too often.
   - **The word score (0–100)** is the mean, over the word's sounds, of
     `sigmoid(margin + threshold)`, so 50 sits exactly at the flagging
     boundary.

## Evaluation

`aloud eval-synthetic` builds the set in `eval/synthetic_set.json`:
- 20 sentences, each with a target word misspelled to inject an error
  (*cena→chena*, *palla→pala*, …) or given raw IPA for Piper (*zero* with
  `ts`).
- Each sentence is read correctly and with the error by three voices: Piper
  *paola*, Piper *riccardo* and espeak-ng.
- Every recording is scored against the correct text.
- Thresholds are tuned **leave-one-voice-out**, allowing no false alarms on
  the tuning voices, so each voice's numbers come from thresholds it never
  saw. Results are in `eval/results_sounds.md`.

Synthetic speech is an optimistic test: Piper and espeak work out
pronunciations with the same espeak-ng rules we compare against. Real
recordings are the real test.

Large files (models, audio, lexicon) are never committed; see `.gitignore`.
