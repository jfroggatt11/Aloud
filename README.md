# Aloud: local Italian read-aloud checker (prototype)

Read an Italian passage aloud and get word-by-word feedback on sounds, stress
and numbers. Everything runs locally on CPU, with no cloud APIs.

**Status:**
- **Milestones 1–2 work:** normalisation → G2P → phoneme recognition →
  alignment → sound scoring (`eval/results_sounds.md`).
- **Milestone 3:** recording/labelling tools work. The stress check runs but
  is **not yet reliable on synthetic speech** (`eval/results_stress.md`). It
  reports the syllable it heard and almost never flags.
- **Milestone 4:** HTML report (clickable words, your audio next to a
  reference, syllables with the stress marked, explanations, offline
  dictionary), `aloud lookup`, and an optional local web page (`aloud serve`).
- **After the first real recordings:** restarts are handled (the last try is
  scored), "What you said" view, reference read sentence by sentence with
  exact word cuts, two stress tiers with fix-it messages, labelling in the
  report, and practice mode in `aloud serve`.

## Setup (macOS; Linux works the same with apt packages)

```sh
brew install espeak-ng tesseract tesseract-lang ffmpeg   # apt: espeak-ng tesseract-ocr-ita ffmpeg
uv sync
uv run aloud build-lexicon        # downloads the Wiktionary extract (~77 MB), builds the stress lexicon and dictionary
uv sync --extra web               # optional: the local web page (FastAPI)
```

The first run downloads the following into `~/.cache/aloud` and `~/.cache/huggingface`
(override with `ALOUD_CACHE`):

| what | size | source |
|---|---|---|
| `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | ~1.2 GB | Hugging Face |
| Piper voice `it_IT-paola-medium` | 63 MB | Hugging Face (rhasspy/piper-voices) |
| kaikki.org Italian Wiktionary extract | 77 MB | kaikki.org |
| offline dictionary built from it (`dictionary_it.sqlite`) | 85 MB | built locally |

**macOS only:** `phonemizer` can't find Homebrew's `libespeak-ng.dylib` by
itself. `aloud.config.setup_espeak()` sets `PHONEMIZER_ESPEAK_LIBRARY`
automatically. Nothing else in the project depends on the OS.

## Usage

```sh
uv run aloud say "Nel 1975 costava € 3,50." -o take.wav [--voice paola|riccardo|espeak]
uv run aloud score --text passage.txt --audio take1.wav [--json out.json] [-v]
uv run aloud score --image photo.jpg --audio take1.wav
uv run aloud score --text passage.txt --audio take1.wav --html report.html [--reference riccardo|none]
uv run aloud lookup capito                         # offline dictionary
uv run aloud serve                                 # local web page: record, label, practise
uv run aloud rescore [--take NAME]                 # re-score saved takes with the current code
uv run aloud eval-synthetic [--write-thresholds]   # synthetic error set → eval/results_sounds.md
uv run aloud eval-stress [--fit]                   # moved-stress set → eval/results_stress.md
uv run aloud eval-swaps                            # automatic test on your own takes → eval/results_swaps.md
uv run pytest
```

## Recording yourself

```sh
uv run aloud record --list-devices
uv run aloud record --text eval/passages/p01_c_g.txt [--device "MacBook"]
```

- **Microphone choice.** If your default input is a virtual device
  (BlackHole, Background Music, Aggregate), the first real microphone is
  picked instead.
- **Recording.** Press Enter to start and Enter to stop. The take is saved
  to `recordings/<date>_<passage>/` (`audio.wav`, `passage.txt`,
  `meta.json`, `report.json`, `report.html`, `labels.json`).
- **In the browser.** `aloud serve` does the same from a web page on
  `127.0.0.1` (pick a passage, record, read the report); takes are saved to
  `recordings/` too unless you untick the box.
- **Silent takes.** If a take comes out silent, macOS has blocked the mic:
  allow your terminal/editor under System Settings → Privacy & Security →
  Microphone.
- **Restarts are fine.** If you stumble, restart the word or the phrase:
  only your last try is scored, and earlier tries show up struck through in
  the report's "What you said" tab.
- **Labelling.** Open the take in `aloud serve` (or its `report.html`), click
  each word you know you got wrong and mark "✗ sound" (pick the category)
  and/or "✗ stress"; "✓ fine" confirms a word Aloud flagged was actually
  right. If a word's clip is cut wrong (yours or the reference's), drag its
  edges on the waveform under the labels; the fix is used for ▶ playback
  straight away and `eval-recordings` reports how far off Aloud's edges were.
  **Save labels** writes `labels.json` (from a plain `report.html` it
  downloads one to put in the take's folder). You can still edit
  `labels.json` by hand: add categories to `sound_errors`, set
  `stress_wrong`, then `"labelled": true`.
- **As heard.** A flagged word also has "▶ As Aloud heard it": Piper saying
  the word with the sound Aloud heard swapped in and the stress where you put
  it, to compare with "▶ Reference".
- **Practice.** In `aloud serve`, a take's "Practise these" goes through each
  flagged word (reference, slow reference, your try, record, re-check until
  it passes) and then the whole sentence it's in.
- **Accuracy.** `uv run aloud eval-recordings` scores every labelled take
  with the current settings and compares the result with your labels.

`eval/passages/` has 10 practice passages: c/g, gli/gn/sc, doubles, stress,
numbers, dates, z/s, everyday speech, written accents, a story.

## Phone speed test (experimental)

Checks whether the speech model runs fast enough in Chrome on an Android phone, without the Mac doing the work.

1. Make the compressed models (about 750 MB in `~/.cache/aloud/onnx`): `uv run python tools/export_onnx.py`
2. Start the test page: `uv run python tools/phone_test/serve.py`
3. Install `adb`: `brew install --cask android-platform-tools`
4. On the phone, turn on Developer options and USB debugging, plug it in and accept the prompt.
5. `adb reverse tcp:8766 tcp:8766`, then open `http://localhost:8766` in Chrome on the phone.

Your recording stays in the page. The first start downloads ONNX Runtime Web (about 45 MB).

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
   greedy free decoding. The path may also jump from inside a word back to
   the start of the same or an earlier word (up to 6 back, at a fixed
   log-probability cost): a reader restarting. Frames of restarted tries are
   left out of scoring and shown in the report. On the 30 synthetic passages
   no restart is ever taken; on the first 12 real takes every repeat found
   was a real one. Word start/end times are then moved from the CTC spikes
   to the nearest pause or energy valley (`pipeline._refine_bounds`). Long consonants keep espeak's own spelling (`tː` vs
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

6. **Stress** (`score_stress.py`; see the module docstring).
   - Words checked: 2+ syllables, known stress, not a function word, not a
     compound number.
   - Cues measured for each vowel:
     - vowel duration (CTC spike → next phone, trimmed at pauses);
     - syllable length (between energy dips);
     - median F0 and F0 slope (Praat via parselmouth);
     - peak energy.

     All are relative to the word's mean.
   - Prominence is a weighted sum with corrections for the last syllable.
     The weights are fitted on correct speech by a conditional logit,
     stored in `src/aloud/stress_config.json`, and editable by hand.
   - The most prominent syllable is compared with the accepted positions.
     If a wrong syllable wins by more than `threshold` (1.5) the word is
     flagged as **wrong stress**; by more than `listen_threshold` (0.5) it is
     marked **listen to this**. The report says what to do ("Put the stress
     on rì: li-bre-RÌ-a. You stressed LI"). Both cutoffs were set by hand on
     the first real takes; `aloud eval-recordings` prints a cutoff sweep from
     your labels to retune them.
   - **Cross-check on the reference.** The same measurement is run on Piper
     readings of the passage (*paola* and *riccardo*), whose stress is known
     to be right. If it picks the wrong syllable on both, it can't be trusted
     for that word, and the verdict becomes **unclear: compare by ear**
     instead of a guess. On the first 12 takes that's about 8% of checked
     words, mostly final-stress words (*caffè*, *ordinò*, *passerò*). One
     voice failing alone doesn't count: *paola* stresses some words weakly.

7. **Report** (`report_html.py`, `syllables.py`, `dictionary.py`). One
   self-contained HTML file with no network access: the recording and the
   reference are embedded as MP3.
   - The passage is shown with mistakes in red, stress mistakes in orange
     and (optionally) regional variants underlined. A "to work on" list sits
     underneath, and the words light up while your recording plays.
   - Clicking a word shows:
     - the spelling split into syllables with the stress marked: *cà-pi-to*,
       with *é/ó* for closed and *è/ò* for open vowels, and the other
       accepted stresses;
     - the expected and heard phonemes;
     - a plain-English explanation of each finding;
     - the stress check with each syllable's prominence;
     - the Wiktionary entry, including the lemma for inflected forms
       (*capito* → *capire*, *capitare*).
   - **▶ You** plays your word, cut at the refined boundaries.
     **▶ Reference** plays Piper saying the word on its own;
     **▶ Reference in the sentence** cuts it from the reference reading.
     Whole sentences can be compared too. Everything plays at 1×, 0.75× or
     0.6×.
   - The reference (`reference.py`) is read clause by clause with Piper's
     punctuation and real pauses, every word given as Aloud's expected
     phonemes (so it has the stress Aloud checks for). The Piper voice is
     patched once (`onnx`) to output phoneme durations, which gives exact
     word positions in the reference.
   - The syllable split follows the expected pronunciation. It agrees with
     Wiktionary's hyphenation for 96.8% of 20,000 words. The rest are mostly
     hiatus words like *ri-en-tro*, which the stress check's glide rule counts
     as *rien-tro*.
   - The dictionary is a SQLite file built once from the kaikki extract.
     `report.html#t=12` opens the report with token 12 selected.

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

`aloud eval-swaps` tests on your own takes without hand labels (`swaps.py`).
It leaves the audio alone and changes what Aloud *expects*: if you said *cena*
correctly and Aloud is told to expect /ˈkena/, the recording contains a known
soft/hard c mistake. The same is done for stress. It reports how many of these
each check catches, how many words are flagged with nothing swapped, and a
suggested threshold per sound; it never changes the thresholds itself. The
Piper voices are tested too, as readings known to be right. Words Aloud
already flags, and words you labelled wrong, are left out of the swaps. It
takes about a minute (`--jobs` sets the number of processes).

Synthetic speech is an optimistic test: Piper and espeak work out
pronunciations with the same espeak-ng rules we compare against. Real
recordings are the real test.

Large files (models, audio, lexicon) are never committed; see `.gitignore`.
