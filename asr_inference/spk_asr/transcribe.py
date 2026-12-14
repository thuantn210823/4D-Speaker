#!/usr/bin/env python3
"""Transcribe diarization results: audio + RTTM -> STM + Audacity labels, written to --out_dir.

Two input modes:
  single file   --wav meeting1.wav --rttm any_name.rttm      -> <out_dir>/meeting1.stm, meeting1.txt
  directories   --wav_dir WAVS --rttm_dir RTTMS              -> <out_dir>/<name>.stm, <name>.txt
                (audio and RTTM are paired by base name: WAVS/<name>.wav + RTTMS/<name>.rttm)

Outputs (speaker = RTTM speaker label, unchanged):
  <name>.stm   <name> 1 <speaker> <start> <end> <text>
  <name>.txt   Audacity labels: <start>\t<end>\t<speaker>: <text>

Examples:
  python transcribe.py --wav m1.wav --rttm m1_dover.rttm --out_dir out --model cohere-transcribe-2.0
  python transcribe.py --wav_dir wavs --rttm_dir rttm --out_dir out --model whisper-large-v3-turbo
  python transcribe.py ... --min_dur 0.5 --short_action drop --approach A3 --asr device=cuda:1 --asr batch_size=8

Defaults for merging / short segments / overlap matching come from configs/config.yaml;
models are configs/asr-models/<model>.yaml.
"""
import argparse
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

log = logging.getLogger("spk_asr")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("input (single file OR directories)")
    g.add_argument("--wav", help="one audio file")
    g.add_argument("--rttm", help="its RTTM (any file name)")
    g.add_argument("--wav_dir", help="directory of audio files")
    g.add_argument("--rttm_dir", help="directory of RTTMs with the same base names")
    g.add_argument("--audio_ext", default=".wav", help="audio extension in --wav_dir (default .wav)")
    g.add_argument("--files", nargs="+", default=None, help="only these base names (directory mode)")
    p.add_argument("--out_dir", required=True, help="where <name>.stm and <name>.txt are written")

    m = p.add_argument_group("ASR model")
    m.add_argument("--model", default="cohere-transcribe-2.0",
                   help="name of configs/asr-models/<model>.yaml (default cohere-transcribe-2.0)")
    m.add_argument("--asr", action="append", default=[], metavar="KEY=VALUE",
                   help="override a model setting, repeatable: --asr device=cuda:1 --asr batch_size=8")
    m.add_argument("--language", default="vi", help='language passed to the model (default vi; "none" = model default)')

    s = p.add_argument_group("segments (defaults: configs/config.yaml)")
    s.add_argument("--merge_gap", type=float, help="merge same-speaker segments with silence < this (s); 0 = off")
    s.add_argument("--merge_max_dur", type=float, help="max length of a merged segment (s)")
    s.add_argument("--max_dur", type=float, help="split segments longer than this (s)")
    s.add_argument("--min_dur", type=float, help="segments shorter than this are handled by --short_action")
    s.add_argument("--short_action", choices=["placeholder", "drop", "decode"],
                   help="short segments: placeholder text | drop | decode anyway")
    s.add_argument("--short_text", help='placeholder text (default "[tiếng nói ngắn]")')
    s.add_argument("--approach", choices=["A1", "A2", "A3", "custom"],
                   help="overlap clean-up after ASR (default A3)")

    r = p.add_argument_group("repetition filter (looping hallucinations like 'dạ dạ dạ dạ'); off unless --rep_filter")
    r.add_argument("--rep_filter", action="store_true", help="enable it")
    r.add_argument("--rep_action", choices=["auto", "drop", "collapse"],
                   help="auto (default): whole sentence is a loop -> drop the segment; loop is part of the sentence "
                        "-> remove only the loop | drop: drop any segment with a loop | collapse: never drop")
    r.add_argument("--rep_min_other_words", type=int,
                   help="auto: drop if fewer words than this remain outside the loops (default 1)")
    r.add_argument("--rep_min_repeats", type=int, help="single word repeated >= this many times (default 4)")
    r.add_argument("--rep_min_repeats_ngram", type=int, help="2..4-word phrase repeated >= this many times (default 3)")
    r.add_argument("--rep_max_ngram", type=int, help="longest repeated phrase looked for, in words (default 4)")
    r.add_argument("--rep_keep_copies", type=int,
                   help="copies of the repeated unit kept when a loop is removed (default 1; 0 = remove it all)")
    r.add_argument("--rep_report", action="store_true",
                   help="write <out_dir>/_repeat_filter/<name>.tsv with the changed segments")

    l = p.add_argument_group("KenLM filter for very short segments (runs after de-dup; off unless --lm_model)")
    l.add_argument("--lm_model", help="KenLM .arpa/.bin -> enables the filter (needs the kenlm package)")
    l.add_argument("--lm_min_words", type=int, help="only segments with fewer words are scored (default 3)")
    l.add_argument("--lm_threshold", type=float, help="drop if perplexity > this (default 1000)")
    l.add_argument("--lm_dry_run", action="store_true", help="score only, drop nothing")
    l.add_argument("--lm_keep", nargs="+", metavar="TEXT",
                   help='never drop these texts, e.g. --lm_keep "vâng" "dạ" "đồng ý" "ừm"')
    l.add_argument("--lm_keep_file", help="never drop the texts in this file (one per line, # comments)")
    l.add_argument("--lm_keep_mode", choices=["phrase", "words"],
                   help="phrase (default): whole text equals an entry | words: every word is in the list")
    l.add_argument("--lm_scores", action="store_true",
                   help="also write <out_dir>/_lm_filter/<name>.tsv with the scores (to tune --lm_threshold)")

    o = p.add_argument_group("output")
    o.add_argument("--overwrite", action="store_true", help="redo files whose .stm already exists")
    o.add_argument("--write_empty", action="store_true", help="keep segments with empty ASR text")
    o.add_argument("--sample_rate", type=int, default=16000)
    a = p.parse_args()

    single, dirs = bool(a.wav or a.rttm), bool(a.wav_dir or a.rttm_dir)
    if single == dirs:
        p.error("give either --wav + --rttm (single file) or --wav_dir + --rttm_dir (directories)")
    if single and not (a.wav and a.rttm):
        p.error("single-file mode needs both --wav and --rttm")
    if dirs and not (a.wav_dir and a.rttm_dir):
        p.error("directory mode needs both --wav_dir and --rttm_dir")
    rep_opts = [a.rep_action, a.rep_min_other_words, a.rep_min_repeats, a.rep_min_repeats_ngram, a.rep_max_ngram,
                a.rep_keep_copies]
    if (any(v is not None for v in rep_opts) or a.rep_report) and not a.rep_filter:
        p.error("--rep_* options need --rep_filter")
    if (a.lm_min_words is not None or a.lm_threshold is not None or a.lm_dry_run or a.lm_scores
            or a.lm_keep or a.lm_keep_file or a.lm_keep_mode) and not a.lm_model:
        p.error("--lm_* options need --lm_model")
    for path, flag, isok in ((a.lm_model, "--lm_model", os.path.isfile),
                             (a.wav, "--wav", os.path.isfile), (a.rttm, "--rttm", os.path.isfile),
                             (a.wav_dir, "--wav_dir", os.path.isdir), (a.rttm_dir, "--rttm_dir", os.path.isdir)):
        if path and not isok(path):
            p.error(f"{flag} not found: {path}")
    return a


def load_cfg(a):
    """config.yaml + the model yaml, composed by Hydra (model yamls use `defaults:`), plus CLI overrides."""
    from hydra import compose, initialize_config_dir
    from src.resolvers import register
    register()  # config.yaml uses ${diar_dir:...}

    overrides = [f"asr-models@asr={a.model}"] + [f"asr.{kv}" for kv in a.asr]
    for key in ("merge_gap", "merge_max_dur", "max_dur", "min_dur", "short_action", "short_text"):
        v = getattr(a, key)
        if v is not None:
            overrides.append(f"segment.{key}={v!r}" if isinstance(v, str) else f"segment.{key}={v}")
    if a.approach:
        overrides.append(f"approach={a.approach}")
    if a.rep_filter:
        overrides += ["segment.repeat_filter.enabled=true",
                      f"segment.repeat_filter.save_report={str(a.rep_report).lower()}"]
        for key in ("action", "min_other_words", "min_repeats", "min_repeats_ngram", "max_ngram", "keep_copies"):
            v = getattr(a, "rep_" + key)
            if v is not None:
                overrides.append(f"segment.repeat_filter.{key}={v}")
    if a.lm_model:
        overrides += ["segment.lm_filter.enabled=true", f"segment.lm_filter.model={os.path.abspath(a.lm_model)!r}",
                      f"segment.lm_filter.dry_run={str(a.lm_dry_run).lower()}",
                      f"segment.lm_filter.save_scores={str(a.lm_scores).lower()}"]
        if a.lm_min_words is not None:
            overrides.append(f"segment.lm_filter.min_words={a.lm_min_words}")
        if a.lm_threshold is not None:
            overrides.append(f"segment.lm_filter.threshold={a.lm_threshold}")
        if a.lm_keep:  # quoted list -> any text (spaces, diacritics) is safe in the override
            overrides.append("segment.lm_filter.keep=[" + ",".join(repr(t) for t in a.lm_keep) + "]")
        if a.lm_keep_file:
            overrides.append(f"segment.lm_filter.keep_file={os.path.abspath(a.lm_keep_file)!r}")
        if a.lm_keep_mode:
            overrides.append(f"segment.lm_filter.keep_mode={a.lm_keep_mode}")
    from hydra.errors import HydraException
    with initialize_config_dir(config_dir=os.path.join(HERE, "configs"), version_base=None):
        try:
            return compose(config_name="config", overrides=overrides)
        except HydraException as e:
            msg = str(e).splitlines()[0]
            sys.exit(f"config error: {msg}\n  model settings are in configs/asr-models/{a.model}.yaml; "
                     "--asr KEY=VALUE only changes existing keys (nested: --asr model.device=cuda:1)")


def write_labels(stm_path, label_path):
    """STM -> Audacity labels (start<TAB>end<TAB>speaker: text)."""
    from src.metrics import read_stm
    rows = read_stm(stm_path)
    with open(label_path, "w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda r: (r["start"], r["end"])):
            f.write(f"{r['start']:.3f}\t{r['end']:.3f}\t{r['speaker']}: {' '.join(r['text'].split())}\n")
    return len(rows)


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    a = parse_args()
    cfg = load_cfg(a)

    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from src.pipeline import pair_files, transcribe_set

    audio_src, rttm_src = (a.wav, a.rttm) if a.wav else (a.wav_dir, a.rttm_dir)
    ids, _, _ = pair_files(audio_src, rttm_src, a.audio_ext, a.files)
    if not ids:
        sys.exit(f"no (audio, rttm) pair found in {audio_src} / {rttm_src} (audio_ext={a.audio_ext})")
    os.makedirs(a.out_dir, exist_ok=True)

    log.info("model %s | segment %s | approach %s", a.model,
             OmegaConf.to_container(cfg.segment), cfg.approach)
    todo = [u for u in ids if a.overwrite or not os.path.exists(os.path.join(a.out_dir, u + ".stm"))]
    if todo:
        model = instantiate(cfg.asr, _convert_="all")
        if str(a.language).lower() != "none":
            model.set_language(a.language)
        transcribe_set(model, audio_src, rttm_src, a.out_dir, cfg.segment, a.sample_rate, a.audio_ext,
                       a.files, a.overwrite, "1", a.write_empty, tag=f"[{model.name}|{cfg.approach}]",
                       approach=cfg.approach, match=cfg.match, write_sidecar=False)
    else:
        log.info("all %d files already have an .stm (use --overwrite to redo); refreshing labels only", len(ids))

    for u in ids:  # labels for every pair, also ones transcribed in an earlier run
        stm = os.path.join(a.out_dir, u + ".stm")
        if os.path.exists(stm):
            n = write_labels(stm, os.path.join(a.out_dir, u + ".txt"))
            log.info("%s: %d segments -> %s.stm, %s.txt", u, n, u, u)
        else:
            log.error("%s: no STM written", u)
    print(f"done: {len(ids)} file(s) -> {os.path.abspath(a.out_dir)}")


if __name__ == "__main__":
    main()
