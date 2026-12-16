# spk_asr — transcribing a diarization result (RTTM + audio → STM)

This guide shows how to transcribe your own RTTM and audio files with `spk_asr` and how to align speaker names across systems for visualization. It also lists what the code does and its known issues. For the benchmark recipes (Viettin-close, sim, overlap bench, matrix), see `README.md`.

**Last updated: 2026-12-16.** What changed in each version, with dates and test results: section 6 (update history).

## 1. What the pipeline does

```
wav + RTTM (same file name)
 → merge same-speaker segments (gap < 2 s, merged length ≤ 15 s, never across another speaker's turn)
 → split segments longer than 30 s into equal pieces
 → segments < segment.min_dur (0.3 s): placeholder "[tiếng nói ngắn]" (default) | dropped | decoded
   (--short_action, see 2.6)
 → cut each segment from the audio, run ASR in batches (sorted by length)
 → optional repetition filter: "dạ dạ dạ dạ" loops dropped / removed (off by default, see 2.7.2)
 → overlap clean-up after ASR (approach A1 / A2 / A3 / custom; default A3)
 → optional KenLM filter: segments with < 3 words and perplexity > threshold are dropped (off by default, see 2.7)
 → STM  (+ DER, cpWER, tcpWER, speaker-independent WER/CER when a reference exists)
```

| Part | File | Role |
|---|---|---|
| Entry points | `run_asr.py` | one dataset with one diarization source |
| | `run_matrix.py` | several datasets × diarization sources, one ASR model |
| | `run_overlap_bench.py` | compares A1/A2/A3 across models |
| | `evaluate.py` | re-scores existing output |
| Main loop | `src/pipeline.py` (`transcribe_set`) | pairs wav and RTTM files, merges, splits, crops, decodes, cleans up, writes |
| Segments | `src/segments.py` | `read_rttm`, `merge_same_speaker`, `split_long` |
| Overlap clean-up | `src/overlap_bench.py` | A1/A2/A3 |
| | `src/overlap.py` | `custom`: clean-up before ASR + duplicate check after ASR |
| | `src/fuzzy.py` | fuzzy Vietnamese syllable matching + Smith-Waterman alignment |
| ASR models | `src/models/*`, `configs/asr-models/*.yaml` | Cohere 2.0, Whisper (HF / fine-tuned checkpoint), Granite (+LoRA), LightSpeech, dummy |
| LM filter | `src/lm_filter.py` | KenLM perplexity filter for very short segments |
| Scoring | `src/metrics.py`, `src/eval_runner.py` | Vietnamese normalisation, frame-based DER (Hungarian speaker mapping), MeetEval cpWER/tcpWER |

### Overlap clean-up (`approach=`)
Each speaker's segment is cut from the mixed audio. Where two speakers overlap, both crops contain the same speech, so the same words can appear in both transcripts.

- **Which overlaps are checked:** `find_events` only finds **partial** overlaps, where X starts first and ends after Y starts but before Y ends (`X.start < Y.start < X.end < Y.end`).
- **How a duplicate is detected:**
  - the number of words inside the overlap is estimated from each segment's share of the overlap time, plus `match.slack_words` extra words;
  - the last words of X are aligned with the first words of Y by Smith-Waterman. Two syllables count as equal if they are the same, the same without tone marks, or differ by `max_edit` characters (tám ≈ tán);
  - if enough words match, the overlap is a duplicate.
- **What each approach does with a duplicate:**

  | `approach` | Action |
  |---|---|
  | `A1` | nothing, raw ASR output |
  | `A2` | drop the shorter segment |
  | `A3` (default) | delete only the repeated words from the shorter segment; its time boundaries stay |
  | `custom` | resolve overlaps before ASR, then a duplicate check after ASR, using `segment.overlap.*` |

## 2. How to run with your own RTTM and audio: `transcribe.py`

`transcribe.py` takes normal command-line flags, not Hydra syntax. It writes two files per recording, directly into `--out_dir`:

| Input | Output in `--out_dir` |
|---|---|
| **Single file:** `--wav meeting1.wav --rttm any_name.rttm` | `meeting1.stm`, `meeting1.txt` |
| **Directories:** `--wav_dir WAVS --rttm_dir RTTMS` (paired by base name: `WAVS/<name>.wav` + `RTTMS/<name>.rttm`) | `<name>.stm`, `<name>.txt` for each pair |

- **File naming:** the output name is the audio file's name without its extension. In single-file mode the RTTM can have any name.
- **Speaker labels:** the RTTM speaker label is written unchanged in both outputs. The file ID inside the RTTM is ignored; only start, duration and speaker (columns 4, 5, 8) are read.
- **Skipped files (directory mode):** a wav without an RTTM, an RTTM without a wav, or a broken symlink is skipped with a warning.
- **Audio format:** any sample rate is resampled to 16 kHz, and stereo is averaged to mono.

### 2.1 Single audio + single RTTM
```bash
cd /home/voice/data/code/VDT_02/baottn/spk_asr
source /home/voice/data/venvs/cohere/bin/activate
python transcribe.py --wav /path/meeting1.wav --rttm /path/meeting1_doverlap.rttm \
    --out_dir out/meeting1 --model cohere-transcribe-2.0
# -> out/meeting1/meeting1.stm, out/meeting1/meeting1.txt
```

### 2.2 Directory of audio + directory of RTTM
```bash
python transcribe.py --wav_dir /data/mtg/wav --rttm_dir /data/mtg/rttm \
    --out_dir out/mtg --model cohere-transcribe-2.0
# -> out/mtg/<name>.stm, out/mtg/<name>.txt for every <name>.wav that has a <name>.rttm
```
If the RTTM names don't match the audio names, rename them with symlinks:
```bash
mkdir -p /data/mtg/rttm
ln -sf /path/meeting1_doverlap.rttm /data/mtg/rttm/meeting1.rttm
```

### 2.3 Output format
`<name>.stm`, with columns `<name> 1 <speaker> <start> <end> <text>`:
```
meeting1 1 spk02 12.340 18.900 xin chào mọi người hôm nay chúng ta ...
```
`<name>.txt`, Audacity labels with columns `start<TAB>end<TAB><speaker>: <text>`. Import it in Audacity with File → Import → Labels.
```
12.340	18.900	spk02: xin chào mọi người hôm nay chúng ta ...
```
Segments with empty ASR text are left out of both files unless you pass `--write_empty`.

### 2.4 Models

| `--model` | Environment |
|---|---|
| `cohere-transcribe-2.0` (default) | `source /home/voice/data/venvs/cohere/bin/activate` |
| `whisper-large-v3-turbo`, `whisper-large-v3-turbo-base` | `source /home/voice/data/code/VDT_02/baottn/virtual-env/lightspeech-env/bin/activate` |
| `granite-5-final`, `granite-4`, `granite-speech-5.0-2b` | lightspeech-env |
| `lightspeech-offline-60000h`, `lightspeech-offline-60000h-ctc-greedy` | lightspeech-env |
| `dummy` (pipeline test, no GPU) | either |

- **Where settings live:** each model's settings are in `configs/asr-models/<model>.yaml`.
- **Changing a setting for one run:** use `--asr KEY=VALUE`, which can be repeated, e.g. `--asr device=cuda:1 --asr batch_size=8`.
  - Nested keys use dots: LightSpeech's device is `--asr model.device=cuda:1`.
  - A key that doesn't exist in the model's config is rejected with an error.
- **Fine-tuned Granite:** set `prompt` in its yaml to the prompt used in training.

### 2.5 All options

| Option | Default | Effect |
|---|---|---|
| `--wav`, `--rttm` | | single-file mode (give both) |
| `--wav_dir`, `--rttm_dir` | | directory mode (give both) |
| `--audio_ext` | `.wav` | audio extension in `--wav_dir` |
| `--files a b ...` | all | only these base names (directory mode) |
| `--out_dir` | required | where `.stm` and `.txt` are written |
| `--model` | `cohere-transcribe-2.0` | `configs/asr-models/<model>.yaml` |
| `--asr KEY=VALUE` | | override a model setting (repeatable) |
| `--language` | `vi` | passed to the model; `none` = the model's own default |
| `--merge_gap` | 2.0 | merge same-speaker segments with silence < this (s) before ASR; `0` = off |
| `--merge_max_dur` | 15.0 | maximum length of a merged segment (s) |
| `--max_dur` | 30.0 | segments longer than this are split into equal pieces |
| `--min_dur` | 0.3 | segments shorter than this are handled by `--short_action` |
| `--short_action` | `placeholder` | `placeholder` / `drop` / `decode` (see 2.6) |
| `--short_text` | `[tiếng nói ngắn]` | the placeholder text |
| `--approach` | `A3` | overlap clean-up after ASR: `A1` / `A2` / `A3` / `custom` (section 1) |
| `--lm_model` | off | KenLM `.arpa`/`.bin`; giving it turns the LM filter on (see 2.7) |
| `--lm_min_words` | 3 | only segments with fewer words are scored |
| `--lm_threshold` | 1000 | drop a scored segment if its perplexity is above this |
| `--lm_dry_run` | off | score only, drop nothing |
| `--lm_scores` | off | also write `<out_dir>/_lm_filter/<name>.tsv` |
| `--lm_keep TEXT ...`, `--lm_keep_file F` | none | texts never dropped by the LM filter (see 2.7) |
| `--lm_keep_mode` | `phrase` | `phrase` = whole text equals an entry, `words` = every word is in the list |
| `--script_filter` | off | keep only Vietnamese/English text: remove Chinese etc., fold `Müller` → `Muller` (see 2.7.3) |
| `--script_action` | `auto` | `auto` / `remove` / `drop` |
| `--script_min_words`, `--no_fold_latin`, `--script_extra_chars` | 1, fold, "" | when a segment is dropped; remove instead of fold foreign Latin words; extra allowed characters |
| `--script_report` | off | write `<out_dir>/_script_filter/<name>.tsv` |
| `--rep_filter` | off | repetition filter for looping hallucinations (see 2.7.2) |
| `--rep_action` | `auto` | `auto` / `drop` / `collapse` |
| `--rep_min_repeats`, `--rep_min_repeats_ngram`, `--rep_max_ngram` | 4, 3, 4 | what counts as a loop |
| `--rep_min_other_words`, `--rep_keep_copies` | 1, 1 | when a segment is dropped; copies kept when a loop is removed |
| `--rep_report` | off | write `<out_dir>/_repeat_filter/<name>.tsv` |
| `--overwrite` | off | redo files whose `.stm` already exists (skipped by default; their `.txt` is still regenerated) |
| `--write_empty` | off | keep segments with empty ASR text |

Defaults are read from `configs/config.yaml` (`segment.*`, `approach`, `match.*`), so they match `run_asr.py`.

### 2.6 Short segments (`--min_dur`, `--short_action`)
ASR on very short crops is unreliable and often produces filler or hallucinated words. Segments shorter than `--min_dur` are handled by `--short_action`:

| `--short_action` | Decoded? | In the output |
|---|---|---|
| `placeholder` (default, previous behaviour) | no | yes, with `--short_text` (default `[tiếng nói ngắn]`) |
| `drop` | no | **no**: the segment is removed |
| `decode` | yes | yes, with the ASR text (`--min_dur` is ignored) |

```bash
python transcribe.py ... --min_dur 0.5 --short_action drop    # remove segments shorter than 0.5 s
python transcribe.py ... --short_text "[ngắn]"                 # different placeholder
```
- **When the check happens:** after same-speaker merging and long-segment splitting. A short piece that merges into a longer turn of the same speaker is not affected.
- **Log:** each file's log line shows the count, e.g. `4 -> 2 segs (2 decoded, 2 short: drop)`.

### 2.7 KenLM filter for very short segments (`--lm_model`)
Very short ASR outputs (1–2 words) are often wrong: noise, laughter or crosstalk decoded as a random word, or the leftover of a segment shortened by A3 de-duplication. Real short turns ("vâng", "dạ", "đúng rồi") are frequent words, so an n-gram LM gives them a low perplexity, while wrong words usually get a high one.

- **When it runs:** last, after short-segment handling (2.6) and overlap clean-up, just before the STM is written.
- **Which segments are scored:** text is normalised first (lowercase, punctuation and `[...]` tags removed). Only segments with fewer than `--lm_min_words` (3) words are scored. Longer segments, empty text and the `[tiếng nói ngắn]` placeholder are never touched.
- **Score:** KenLM per-word perplexity, with `<s>`/`</s>` (same as `kenlm.Model.perplexity`). Above `--lm_threshold` → the segment is dropped.
- **Requires:** `pip install https://github.com/kpu/kenlm/archive/master.zip` in the env you use, plus a Vietnamese n-gram LM. The LM's training text should be normalised like the filter's input (lowercase, no punctuation; `segment.lm_filter.tone_style` if needed).

```bash
# 1) tune: score without dropping, look at the scores
python transcribe.py ... --lm_model /path/vi_4gram.bin --lm_dry_run --lm_scores
#    -> out/_lm_filter/<name>.tsv: start end speaker n_words ppl keep_list dropped text
# 2) apply
python transcribe.py ... --lm_model /path/vi_4gram.bin --lm_threshold 800
```
- **Threshold:** 1000 is only a starting point. Perplexity depends on the LM (order, vocabulary, training data), so pick it from the dry-run TSVs: sort by `ppl` and find where real words turn into garbage.
- **Keep list (exceptions):** texts that are never dropped, however high their perplexity: `--lm_keep "vâng" "dạ" "đồng ý" "ừm"` and/or `--lm_keep_file keep.txt` (one text per line, `#` starts a comment; both are merged). Entries are normalised the same way as the segments, so `Vâng.` matches `vâng`.
  - `--lm_keep_mode phrase` (default): the segment's whole text must equal an entry. `vâng ạ` is kept only if `vâng ạ` is listed.
  - `--lm_keep_mode words`: every word of the segment must appear somewhere in the list. With `vâng`, `ạ`, `dạ` listed, `vâng ạ` and `dạ vâng` are kept.
  - Listed segments are still scored; the TSV has a `keep_list` column (1 = on the list).
  - Hydra: `segment.lm_filter.keep=[vâng,dạ,"đồng ý"]`, `segment.lm_filter.keep_file=...`, `segment.lm_filter.keep_mode=words`.
- **Log:** e.g. `LM: 3 scored (<3 words), 2 ppl>1000 (1 on keep list), -1`.
- **Hydra scripts:** same settings under `segment.lm_filter.*` (`enabled`, `model`, `min_words`, `threshold`, `dry_run`, `save_scores`, ...), e.g. `python run_asr.py segment.lm_filter.enabled=true segment.lm_filter.model=/path/vi_4gram.bin`. There `save_scores` is on by default (`<stm_dir>/_lm_filter/`).
- **Without re-running ASR:** `postprocess_stm.py` applies the filter to existing STMs (2.7.1).
- **Set it once in the config instead of flags:** in `configs/config.yaml` set `segment.lm_filter.enabled: true`, `model: /abs/path/vi_4gram.bin` (and e.g. `keep_file: keep.txt`, `threshold: 800`). `transcribe.py` and `postprocess_stm.py` then use it with no `--lm_*` flag; the same works for `segment.repeat_filter.enabled: true`.
  - Flags still override single values for one run (`--lm_threshold 500`, `--lm_keep_file other.txt`); `--no_lm` / `--no_rep_filter` switch a filter off.
  - Relative paths in the config are looked up in the current folder first, then in `spk_asr/` (use absolute paths if you also run `run_asr.py` from elsewhere).
  - Score/report TSVs from these two scripts are written only with `--lm_scores` / `--rep_report`; the config's `save_scores` / `save_report` apply to `run_asr.py` / `run_matrix.py`.
  - The first log line says what will run, e.g. `filters: repeat filter ON (auto, ...) | LM filter ON (/path/vi_4gram.bin, < 3 words, ppl > 800 + keep.txt)`.

#### 2.7.1 Post-processing existing STMs (`postprocess_stm.py`, no audio / no ASR)
Re-applies the text-only steps to STMs you already have and writes a new `<name>.stm` + `<name>.txt` (Audacity) per input into `--out_dir`. Inputs can be STM files, directories of `*.stm`, or both.

```bash
# smoke test on previous outputs: drop placeholders, score + filter with the LM, keep the scores
python postprocess_stm.py out/mtg --out_dir out/mtg_pp --drop_placeholder \
    --lm_model /path/vi_4gram.bin --lm_dry_run --lm_scores
python postprocess_stm.py out/meeting1/meeting1.stm --out_dir out/m1_pp --lm_model /path/vi_4gram.bin --lm_threshold 800
```

| Option | Effect (steps run in this order) |
|---|---|
| `--drop_placeholder` (`--short_text`) | remove `[tiếng nói ngắn]` segments, same result as `--short_action drop` |
| `--min_dur S` | remove segments shorter than S seconds |
| `--approach A2\|A3` | overlap de-duplication; default `none`. Only for STMs written with `A1` (A3 output is already de-duplicated) |
| `--script_filter`, `--script_*` | script filter, as in `transcribe.py` (2.7.3); runs first, before the repetition filter |
| `--rep_filter`, `--rep_*` | repetition filter, as in `transcribe.py` (2.7.2); runs before the de-duplication |
| `--lm_model`, `--lm_min_words`, `--lm_threshold`, `--lm_dry_run`, `--lm_scores`, `--lm_keep`, `--lm_keep_file`, `--lm_keep_mode` | KenLM filter and its keep list, as in `transcribe.py` (2.7) |
| `--write_empty` | keep segments with empty text |

- `--out_dir` must differ from the input folder (inputs are never overwritten).
- The log shows per file what each step removed, e.g. `m1: 6 -> 3 segs | placeholder -1 | A3: 1 duplicated overlaps | LM: 3 scored (<3 words), 2 ppl>300, -2`.

#### 2.7.2 Repetition filter for looping hallucinations (`--rep_filter`)
ASR models sometimes loop on noise or silence: `dạ dạ dạ dạ dạ dạ`, `đáo đáo đáo đáo`, `cảm ơn các bạn cảm ơn các bạn cảm ơn các bạn`.

- **What counts as a loop:** the same word repeated back to back at least `--rep_min_repeats` (4) times, or the same 2–4-word phrase at least `--rep_min_repeats_ngram` (3) times. Words are compared after normalisation, so `Đáo, đáo, đáo, đáo.` is a loop. `dạ dạ dạ` (3 times) is left alone as possible real speech.
- **What happens (`--rep_action auto`, default):**

  | Segment | Result |
  |---|---|
  | `dạ dạ dạ dạ dạ dạ` (the whole sentence is a loop) | segment dropped |
  | `cảm ơn các bạn cảm ơn các bạn cảm ơn các bạn` | segment dropped |
  | `chúng ta họp dạ dạ dạ dạ dạ dạ dạ dạ` (loop is part of the sentence) | `chúng ta họp dạ`: only the loop is removed |
  | `... quý tới nhé, cảm ơn cảm ơn cảm ơn cảm ơn` | `... quý tới nhé, cảm ơn` |

  - One copy of the repeated unit is kept, because it is usually real speech. `--rep_keep_copies 0` removes the whole loop (`chúng ta họp`).
  - `--rep_min_other_words N`: drop the segment when fewer than N words remain outside the loops (default 1 = only when the whole sentence is a loop).
  - `--rep_action drop` drops every segment that has a loop; `--rep_action collapse` never drops, it only removes the loops.
- **When it runs:** right after ASR, before overlap de-duplication (loops would confuse the duplicate matching) and before the LM filter. In `postprocess_stm.py` it runs after the short-segment steps, in the same position.
- **Report:** `--rep_report` writes `_repeat_filter/<name>.tsv` with every changed segment: loops found (`dạ x8`), action, old and new text. The log shows e.g. `repeat: -4 dropped, 3 collapsed`.
- **Hydra:** `segment.repeat_filter.enabled=true` (+ `action`, `min_repeats`, `min_repeats_ngram`, `max_ngram`, `min_other_words`, `keep_copies`, `save_report`).

```bash
# smoke test on previous outputs: see what would change
python postprocess_stm.py out/mtg --out_dir out/mtg_pp --rep_filter --rep_report
# all text filters together
python postprocess_stm.py out/mtg --out_dir out/mtg_pp --drop_placeholder --rep_filter \
    --lm_model /path/vi_4gram.bin --lm_keep_file keep.txt --lm_threshold 800
```

#### 2.7.3 Script filter: keep only Vietnamese / English text (`--script_filter`)

The ASR sometimes outputs text in other scripts (mostly Chinese). This filter keeps only Vietnamese/English text.
It is **off by default**; with it off, the output is identical to before.

| Input | Output |
|---|---|
| `chúng ta họp 你好` | `chúng ta họp` |
| `你好你好` | segment dropped (`auto`) |
| `OK吧 anh` / `abc中def` | `OK anh` / `abc def` |
| `привет anh ơi`, `สวัสดี em`, `안녕 chị` | `anh ơi`, `em`, `chị` |
| `Müller nói naïve`, `Straße`, `Łódź` | `Muller nói naive`, `Strasse`, `Lodz` (fold to ASCII) |
| `ＯＫ ｅｍ` (full-width), `ch​ào` (zero-width space) | `OK em`, `chào` |
| `café hòa khỏe Đà Nẵng`, `<unk> dạ`, `(cười)` | unchanged |

- **Allowed characters** (after Unicode NFC): Vietnamese letters (ASCII + 134 precomposed letters), digits,
  ASCII punctuation, `… “ ” ‘ ’ – —`, whitespace, plus `--script_extra_chars` (e.g. `"°%€"`). Everything else
  (CJK, kana, Hangul, Thai, Cyrillic, Arabic, Hebrew, Greek, Devanagari, emoji, symbols such as `©™°€`) is
  removed. The regex is in `src/script_filter.py`:
  ```python
  VI_LETTERS = "A-Za-zÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝàáâãèéêìíòóôõùúýĂăĐđĨĩŨũƠơƯư\u1EA0-\u1EF9"
  FOREIGN = re.compile(rf"[^{VI_LETTERS}0-9\s!-/:-@\[-`{{-~…“”‘’–—]+")   # removed (replaced by a space)
  ```
- **Latin words → English spelling:** a Latin word with a letter Vietnamese does not use (ü ö ñ ç ß æ ø ł å ř …)
  is folded to ASCII as a whole (`brûlée` → `brulee`). `--no_fold_latin` removes such words instead.
  - Not possible with rules: words that only use letters shared with Vietnamese (`café`, `crème`, `Kraków`)
    can't be told apart from Vietnamese and stay unchanged; translating foreign words (`merci`) or
    re-spelling phonetic English (`phây búc` → `Facebook`) needs a dictionary or a model.
- **Action** (`--script_action`): `auto` (default) removes the foreign text and drops the segment if fewer than
  `--script_min_words` (1) words are left (tags and punctuation don't count); `remove` never drops (an empty
  text is then handled like any empty segment); `drop` drops every segment with foreign text.
- **When it runs:** first, right after ASR, before the repetition filter (so `dạ dạ dạ dạ dạ 谢谢` is cleaned to
  a pure loop and then dropped by the repetition filter). In `postprocess_stm.py` it runs after the
  short-segment steps.
- **Report:** `--script_report` writes `_script_filter/<name>.tsv`: removed text, folds (`Müller->Muller`),
  action (cleaned / folded / drop), old and new text. The log shows e.g.
  `script: 4 cleaned, 1 folded, -1 dropped`.
- **Config / Hydra:** `segment.script_filter.enabled=true` (+ `action`, `min_words`, `fold_latin`,
  `extra_chars`, `save_report`); `--no_script_filter` switches it off for one run.
- **Tested:** 200,000 synthetic segments × 6 modes (1.2 M runs, 0 failures): all 134 Vietnamese letters and
  Vietnamese/English words unchanged; every non-Vietnamese Latin letter folded or removed; output idempotent;
  ~18,000 segments/s.

```bash
# smoke test on previous outputs
python postprocess_stm.py out/mtg --out_dir out/mtg_pp --script_filter --script_report
# all text filters together
python postprocess_stm.py out/mtg --out_dir out/mtg_pp --drop_placeholder --script_filter --rep_filter \
    --lm_model /path/vi_4gram.bin --lm_keep_file keep.txt --lm_threshold 800
```

### 2.8 Benchmarks and scoring (`run_asr.py`)
`run_asr.py`, `run_matrix.py` and `run_overlap_bench.py` keep their Hydra interface and nested output folders (`<output.root>/stm/<model>__diar-<rttm_name>__<approach>/`). See `README.md`.
- **New options:** `segment.short_action`, `segment.repeat_filter.*` and `segment.lm_filter.*` are available there too, and `run_asr.py` also accepts a single file with `data.wav=... data.rttm=...`.
- **`data.rttm_name`:** only a label for the output folder name, unless `data.rttm_dir` is not set. In that case it also selects `<benchmark.dir>/rttm-<name>`.

To score against a reference:
1. Put one reference STM per file in a folder and set `benchmark.ref_stm_dir` to it.
2. Set `benchmark.rttm_dir` to the reference RTTM folder; DER is computed against it.
3. Keep `eval.enabled=true` (the default).

Results go to `<output.root>/results/summary.md`, with DER, cpWER, tcpWER, WER and CER. Both sides are normalised the same way first (`eval.normalize.*`).

## 3. Aligning speaker names across systems for visualization: `align_speakers.py`

Each system names speakers differently: the reference has `Thuan`, system A `spk02`, system B `speaker_3`. `align_speakers.py` renames each hypothesis's speakers to the matching reference speakers, so the same person has the same name in every track. Times and text are not changed.

- **Matching:** one-to-one, by the most overlapped speech time (Hungarian assignment on 10 ms frames, the same mapping DER scoring uses).
- **Unmatched speakers:** a hypothesis speaker with no reference counterpart keeps its own label with a `*` suffix, e.g. `spk05*`. This happens when the system found more speakers, or when the speaker has zero overlap. The table shows which reference speaker it overlaps most.
- **Reference:** ground truth or any of the hypotheses.
- **Formats:** inputs can be mixed:
  - `.stm`
  - `.rttm`
  - Audacity labels `.txt` / `.lab`, in the form `start<TAB>end<TAB>speaker: text` or just `speaker`.

There are two modes:

| Mode | Input | Output |
|---|---|---|
| **Single recording** | `--ref <file> --hyp f1 f2 ...` | `--out_dir/{ref.txt, <name>.*, mapping.tsv}` |
| **Directories** | `--ref_dir <dir> --hyp_dirs D1 D2 ...`: one folder per system, files paired by name (`ref_dir/m1.rttm`, `D1/m1.stm`, `D2/m1.txt`, ...) | `--out_dir/<recording>/{ref.txt, <system>.*, mapping.tsv}` for each recording, plus `--out_dir/mapping.tsv` for all |

### 3.1 Single recording: pass all hypothesis files
```bash
python align_speakers.py --ref gt/meeting1.rttm \
    --hyp out/dover/meeting1.stm out/nemotron/meeting1.txt diar/meeting1_redimnet2.rttm \
    --names dover nemotron redimnet2 --out_dir aligned/meeting1
```

### 3.2 Directories: one folder per system
```bash
python align_speakers.py --ref_dir gt/rttm \
    --hyp_dirs out/dover out/nemotron diar/redimnet2 \
    --names dover nemotron redimnet2 --out_dir aligned
# -> aligned/meeting1/{ref.txt, dover.stm, dover.txt, nemotron.txt, redimnet2.rttm, redimnet2.txt, mapping.tsv}
#    aligned/meeting2/...
#    aligned/mapping.tsv   (all recordings, with a "recording" column)
```
- **Which recordings:** every file in `--ref_dir` is one recording; `--files m1 m2` restricts the list.
- **Missing files:** a system with no file for a recording is skipped for that recording, with a warning.
- **Several files for one recording:** `transcribe.py` writes both `m1.stm` and `m1.txt` into the same folder. When a folder has more than one file for a recording, the file is chosen in `--ext` priority order (default `.stm .rttm .txt .lab`). For example, `--ext .txt` reads the Audacity labels instead.
- **Multi-recording files:** if a file in a folder holds several recordings, only the lines whose file ID equals the recording name are used.
- **Default system names:** the folder name. If two folders have the same name (`dover/stm`, `nemo/stm`), the parent folder is added (`dover_stm`, `nemo_stm`).

### 3.3 Options

| Option | Mode | Effect |
|---|---|---|
| `--ref` | single | reference file |
| `--hyp f1 f2 ...` | single | hypothesis files (any of the formats above) |
| `--file_id` | single | which recording to use when an STM/RTTM holds several (e.g. a benchmark-wide `ref.stm`) |
| `--ref_dir` | directories | reference folder |
| `--hyp_dirs D1 D2 ...` | directories | one folder per system |
| `--files m1 m2 ...` | directories | only these recordings |
| `--ext .stm .rttm ...` | directories | extensions to look for, in priority order |
| `--names n1 n2 ...` | both | name per hypothesis (single) or per system (directories). Default: file or folder name; the parent folder is added when two are equal |
| `--ref_name` | both | name of the reference label track (default `ref`) |
| `--out_dir` | both | output folder |

### 3.4 Output files

| File | Content |
|---|---|
| `<name>.stm` / `<name>.rttm` | relabeled copy of the hypothesis in its input format. Lines and comments are kept; only the speaker field changes |
| `<name>.txt` | Audacity label track for each hypothesis (an Audacity input is written only here) |
| `<ref_name>.txt` | Audacity label track of the reference, names unchanged |
| `mapping.tsv` | per hypothesis speaker: new label, overlap with its reference speaker, talk times, the reference speaker it overlaps most |

The same mapping is also printed:
```
B: 3 segments, 2 speakers -> 2 matched, 0 unmatched
                 A -> Thuan          overlap     9.00s / talk     9.00s
                 B -> Minh           overlap     6.00s / talk    11.00s
    reference speakers with no match: Lan
```

To view the result, import the audio and all `.txt` files into one Audacity project (File → Import → Labels). You get one label track per system, with the same name for the same person.

How to read the result:
- **Split speaker:** a reference speaker split into two system speakers shows as one matched label plus one `*` label.
- **Merged speakers:** two reference speakers merged by the system show as one reference speaker listed as having no match.

## 4. Differences from the meeting_note API (`do-voice2text_meeting_note`)

| | `spk_asr` (default) | API |
|---|---|---|
| Merge before ASR | **on**: gap < 2 s, ≤ 15 s, not across other speakers | `turn_merge` **off** (if on: 0.3 s, 30 s) |
| Merge after ASR | none | `text_merge` **on**: 0.3 s, 30 s |
| Overlap clean-up | A3 (partial overlaps only) | `overlap_dedup` (handles exact-timeslice overlaps, per the API docs) |
| Short segments | < 0.3 s → `[tiếng nói ngắn]` | not described |
| Long segments | split into equal pieces at 30 s | no cap given (the 30 s limit only caps merges) |
| ASR | any of 5 backends | Cohere through vLLM |

The two give different segment boundaries for the same RTTM. Compare them with cpWER/tcpWER, not line by line.

## 5. Known issues (not fixed yet)

1. **A3 deletes the wrong words when a segment has a duplicate at both ends** (`src/overlap_bench.py`, `apply_methods`).
   - Word positions are computed on the original text, but deletions are applied to text that is already shortened. When a short turn Y repeats the end of X and the start of Z, removing its first words shifts later positions, so the second deletion hits the wrong words.
   - Reproduced: B = `chín mười hôm nay chúng ta họp bàn kế hoạch` (overlapping A at its start and C at its end) should become `hôm nay chúng ta họp`. It becomes `hôm nay chúng ta họp bàn kế`.
   - Fix: collect the positions to delete for each segment across all overlaps, then delete them once.
2. **A segment completely inside another speaker's segment is never checked** (`find_events` ignores "contained" overlaps and equal start times).
   - A backchannel such as B `[3, 5]` inside A `[0, 10]` keeps its words in both transcripts. This is common with DOVER-Lap and other systems that output overlapping speech.
   - With `approach=custom`, `resolve_overlaps` drops covered segments and backchannels before ASR instead. With A1/A2/A3, `segment.overlap.*` is ignored.
3. **`custom` `drop_words` deletes by count from the edge** (`src/overlap.py`). The count comes from normalised words, but raw words are deleted, and tokens that normalise to nothing (punctuation, tags) make the two counts differ.
4. **Smaller points:**
   - `[tiếng nói ngắn]` is written into the STM by default. Scoring removes it, but a meeting-notes transcript shows it. Use `--short_action drop` to remove those segments instead (2.6).
   - `split_long` cuts at fixed 30 s points and can split a word. This only affects RTTM segments longer than 30 s, because merged segments are capped at 15 s.
   - `max_new_tokens: 448` (Cohere) may cut off a dense 30 s Vietnamese segment.
   - `segment.pad` widens the audio crop but not the written timestamps (default 0).

## 6. Update history

All text filters are **off by default**. With them off, the output is the same as the version before them.
Changes to diarization (3D-Speaker, DOVER-Lap) are logged in the repo `README.md`, section 9.

| Date | Version | Change | Default |
|---|---|---|---|
| 2026-12-16 | not committed yet | Script filter: keep only Vietnamese/English text, fold foreign Latin to ASCII (2.7.3) | off |
| 2026-12-14 | v8 (`3de8885`) | Shared filter options for `transcribe.py` and `postprocess_stm.py`; the config is honoured by both | — |
| 2026-12-14 | v7 (`c4cc26c`) | Repetition filter for looping hallucinations (2.7.2); KenLM keep list + `keep.txt` | off |
| 2026-12-14 | v6 (`48db825`) | KenLM perplexity filter for very short segments (2.7); `postprocess_stm.py` (2.7.1) | off |
| 2026-12-14 | v5 (`99f0298`) | `transcribe.py` (own RTTM + audio → STM + Audacity labels), `align_speakers.py`, meeting-note API comparison | — |

Pipeline order after all updates:

> RTTM → merge / split → short segments → ASR → **script filter** → **repetition filter** → overlap de-dup → **KenLM filter** → STM

### 2026-12-16: script filter (not committed yet)

- **Why:** user feedback asked for a regex that removes words that are neither Vietnamese nor English (mostly
  Chinese hallucinated by the ASR), and to normalise Latin words to English where possible.
- **Change:**
  - new `src/script_filter.py`: allowed = Vietnamese letters (ASCII + 134 precomposed letters after NFC), digits,
    ASCII punctuation, `… “ ” ‘ ’ – —`; every other character run is removed;
  - a Latin word with a letter Vietnamese does not use is folded to ASCII (`Müller` → `Muller`, `Straße` →
    `Strasse`); full-width text → ASCII (`ＯＫ` → `OK`); zero-width characters removed;
  - actions `auto` (default: drop the segment if no word is left) / `remove` / `drop`;
  - runs first after ASR, before the repetition filter; also in `postprocess_stm.py`;
  - config `segment.script_filter` (`enabled: false`), flags `--script_filter`, `--no_script_filter`,
    `--script_action`, `--script_min_words`, `--no_fold_latin`, `--script_extra_chars`, `--script_report`.
- **Files:** `src/script_filter.py` (new), `src/pipeline.py`, `src/cli_filters.py`, `transcribe.py`,
  `postprocess_stm.py`, `configs/config.yaml`, this README.
- **Not possible with rules:** words that only use letters shared with Vietnamese (`café`, `crème`) stay
  unchanged; translation (`merci`) and phonetic English (`phây búc` → `Facebook`) need a dictionary or a model.
- **Results:**
  - 200,000 synthetic segments × 6 modes (`auto` / `remove` / `drop` × fold / remove foreign Latin) =
    1,200,000 runs, **0 failures**. Each segment mixes 1–15 tokens: Vietnamese (incl. decomposed input),
    English, shared-letter words, foreign Latin, full-width, zero-width, tags, punctuation, mixed tokens
    (`OK吧`), and 12 foreign scripts / symbol sets. Expected outputs were built from hand-written tables.
    Also checked: no disallowed character left, filter output needs no second pass, no exceptions.

    | Mode | Pass | Fail | Unchanged | Changed | Dropped |
    |---|---:|---:|---:|---:|---:|
    | auto / fold (default) | 200,000 | 0 | 47,885 | 134,431 | 17,684 |
    | auto / remove foreign Latin | 200,000 | 0 | 47,885 | 132,841 | 19,274 |
    | remove / fold | 200,000 | 0 | 47,885 | 152,115 | 0 |
    | remove / remove foreign Latin | 200,000 | 0 | 47,885 | 152,115 | 0 |
    | drop / fold | 200,000 | 0 | 47,885 | 23,422 | 128,693 |
    | drop / remove foreign Latin | 200,000 | 0 | 47,885 | 17,776 | 134,339 |

  - All 134 Vietnamese accented letters pass unchanged; every other Latin letter is folded or removed.
  - Speed: about 18,700 segments/s.
  - Examples (default mode):

    | Original | Output |
    |---|---|
    | `chúng ta họp hôm nay 你好` | `chúng ta họp hôm nay` |
    | `你好你好` | dropped |
    | `OK吧 anh Müller nói naïve` | `OK anh Muller nói naive` |
    | `ＯＫ em` | `OK em` |
    | `привет anh ơi` | `anh ơi` |
    | `café hòa khỏe Đà Nẵng` | unchanged |
    | `dạ dạ dạ dạ dạ 谢谢` | `dạ dạ dạ dạ dạ`, then dropped by the repetition filter |

  - Filter off (default config): `postprocess_stm.py` output (STM + labels) byte-identical to v8/HEAD.
  - Bug found by the large test and fixed before release: segments like `( Vâng ö ta (cười)` were dropped,
    because the word count treated `( … )` as a tag. Only a one-word `(cười)`, `[…]`, `<…>` counts as a tag now.
  - Known cosmetic issue: removing text next to punctuation can leave a stray mark (`họp, 你好.` → `họp, .`).
  - Not yet tested on real ASR output.

### 2026-12-14: v8, shared filter options (`3de8885`)

- **Change:** `src/cli_filters.py` holds the filter options for both `transcribe.py` and `postprocess_stm.py`.
  `configs/config.yaml` (`segment.repeat_filter`, `segment.lm_filter` incl. `lm_filter.model`) gives the
  defaults, flags override single values, `--no_rep_filter` / `--no_lm` switch a filter off for one run.
  Relative paths are looked up in the current directory first, then in `spk_asr/`. Report/score TSVs are
  written only with `--rep_report` / `--lm_scores`.
- **Why:** before, `postprocess_stm.py` ignored the config, and `transcribe.py` rejected `--lm_*` flags unless
  `--lm_model` was given, even with the model set in the config.
- **Results:** config-only runs (no flags) and flag overrides work in both scripts; conflicting flags give
  clear errors.

### 2026-12-14: v7, repetition filter and KenLM keep list (`c4cc26c`)

- **Change:**
  - `src/repeat_filter.py`: a loop = the same word repeated ≥ 4 times, or the same 2–4-word phrase ≥ 3 times,
    compared after normalisation. `auto` drops the segment when the whole sentence is a loop and otherwise
    removes only the loop, keeping one copy (2.7.2);
  - KenLM keep list: `--lm_keep`, `--lm_keep_file`, `--lm_keep_mode phrase|words`; texts on the list are never
    dropped by the LM filter;
  - `keep.txt`: 136 short Vietnamese answers in 6 groups (agreement, negation, fillers, questions,
    thanks/greetings, reactions).
- **Why:** user feedback about hallucinations such as `dạ dạ dạ dạ dạ dạ` and `đáo đáo đáo đáo`, and short real
  answers (`vâng`, `dạ`, `đồng ý`) that must not be dropped by the LM filter.
- **Results (synthetic STMs):** pure loops dropped; a loop inside a sentence collapsed
  (`chúng ta họp dạ dạ dạ dạ` → `chúng ta họp dạ`); `dạ dạ dạ` (3 times) kept as possible real speech;
  `keep.txt` loads 136 entries.

### 2026-12-14: v6, KenLM filter and `postprocess_stm.py` (`48db825`)

- **Change:**
  - `src/lm_filter.py`: after short-segment handling and de-duplication, segments with fewer than 3 words are
    scored with a KenLM model (per-word perplexity incl. `</s>`) and dropped if the perplexity is above the
    threshold (default 1000). `--lm_dry_run` scores without dropping; `--lm_scores` writes the scores (2.7);
  - `postprocess_stm.py`: re-runs the text-only steps on existing STMs (no audio, no ASR) and writes new STM +
    Audacity labels (2.7.1).
- **Why:** very short segments with high perplexity are most likely ASR errors; `postprocess_stm.py` lets the
  filters be tried on earlier outputs without re-running ASR.
- **Results:** checked on synthetic STMs. The threshold has to be tuned on real data
  (`--lm_dry_run --lm_scores`, then look at the TSV).

### 2026-12-14: v5, `transcribe.py` and meeting-note API comparison (`99f0298`)

- **Change:** `transcribe.py` (own RTTM + audio → STM + Audacity labels, single files or directories),
  `align_speakers.py` (speaker names aligned across systems for listening), this guide, and the comparison
  with the meeting-note API (section 4).
