# spk_asr — transcribing a diarization result (RTTM + audio → STM)

This guide shows how to transcribe your own RTTM and audio files with `spk_asr` and how to align speaker names across systems for visualization. It also lists what the code does and its known issues. For the benchmark recipes (Viettin-close, sim, overlap bench, matrix), see `README.md`.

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
