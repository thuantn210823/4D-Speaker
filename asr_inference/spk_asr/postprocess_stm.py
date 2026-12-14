#!/usr/bin/env python3
"""Re-run the text-only post-processing on existing STMs (no audio, no ASR) -> new STM + Audacity labels.

Steps, in pipeline order (each optional):
  1. --drop_placeholder   remove short-segment placeholders ("[tiếng nói ngắn]")  (= short_action drop)
     --min_dur S          remove segments shorter than S seconds
  2. --rep_filter         looping hallucinations ("dạ dạ dạ dạ"): drop the segment or collapse the loop
  3. --approach A2|A3     overlap de-duplication (only for STMs written with A1 / raw ASR; A3 output is
                          already de-duplicated)
  4. --lm_model PATH      KenLM perplexity filter for segments with < --lm_min_words words

Inputs: STM files and/or directories of *.stm (mixed is fine). Each input <name>.stm gives
  <out_dir>/<name>.stm   <file> <channel> <speaker> <start> <end> <text>
  <out_dir>/<name>.txt   Audacity labels: <start>\t<end>\t<speaker>: <text>
  <out_dir>/_lm_filter/<name>.tsv   with --lm_scores
  <out_dir>/_repeat_filter/<name>.tsv   with --rep_report

Examples:
  python postprocess_stm.py out/meeting1/meeting1.stm --out_dir pp --drop_placeholder
  python postprocess_stm.py out/mtg --out_dir pp --lm_model vi_4gram.bin --lm_dry_run --lm_scores
  python postprocess_stm.py out/mtg --out_dir pp --rep_filter --rep_report
  python postprocess_stm.py out/mtg --out_dir pp --drop_placeholder --rep_filter --lm_model vi_4gram.bin --lm_threshold 800
"""
import argparse
import glob
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

log = logging.getLogger("spk_asr")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="STM files and/or directories of *.stm")
    p.add_argument("--out_dir", required=True, help="where the new <name>.stm and <name>.txt are written")

    s = p.add_argument_group("short segments")
    s.add_argument("--drop_placeholder", action="store_true", help="remove segments whose text is --short_text")
    s.add_argument("--short_text", default="[tiếng nói ngắn]", help='placeholder text (default "[tiếng nói ngắn]")')
    s.add_argument("--min_dur", type=float, default=0.0, help="remove segments shorter than this (s); 0 = off")

    d = p.add_argument_group("overlap de-duplication (match.* settings from configs/config.yaml)")
    d.add_argument("--approach", choices=["none", "A2", "A3"], default="none",
                   help="none (default) | A2 drop the shorter duplicated segment | A3 delete only the repeated words")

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

    l = p.add_argument_group("KenLM filter (segment.lm_filter.* defaults from configs/config.yaml)")
    l.add_argument("--lm_model", help="KenLM .arpa/.bin -> enables the filter (needs the kenlm package)")
    l.add_argument("--lm_min_words", type=int, help="only segments with fewer words are scored (default 3)")
    l.add_argument("--lm_threshold", type=float, help="drop if perplexity > this (default 1000)")
    l.add_argument("--lm_dry_run", action="store_true", help="score only, drop nothing")
    l.add_argument("--lm_keep", nargs="+", metavar="TEXT",
                   help='never drop these texts, e.g. --lm_keep "vâng" "dạ" "đồng ý" "ừm"')
    l.add_argument("--lm_keep_file", help="never drop the texts in this file (one per line, # comments)")
    l.add_argument("--lm_keep_mode", choices=["phrase", "words"],
                   help="phrase (default): whole text equals an entry | words: every word is in the list")
    l.add_argument("--lm_scores", action="store_true", help="write <out_dir>/_lm_filter/<name>.tsv")

    p.add_argument("--write_empty", action="store_true", help="keep segments with empty text")
    a = p.parse_args()
    rep_opts = [a.rep_action, a.rep_min_other_words, a.rep_min_repeats, a.rep_min_repeats_ngram, a.rep_max_ngram,
                a.rep_keep_copies]
    if (any(v is not None for v in rep_opts) or a.rep_report) and not a.rep_filter:
        p.error("--rep_* options need --rep_filter")
    if (a.lm_min_words is not None or a.lm_threshold is not None or a.lm_dry_run or a.lm_scores
            or a.lm_keep or a.lm_keep_file or a.lm_keep_mode) and not a.lm_model:
        p.error("--lm_* options need --lm_model")
    if a.lm_model and not os.path.isfile(a.lm_model):
        p.error(f"--lm_model not found: {a.lm_model}")
    return a


def collect(inputs):
    """-> sorted list of STM paths; error on missing inputs or duplicate base names."""
    paths = []
    for x in inputs:
        if os.path.isdir(x):
            found = sorted(glob.glob(os.path.join(x, "*.stm")))
            if not found:
                log.warning("no *.stm in %s", x)
            paths += found
        elif os.path.isfile(x):
            paths.append(x)
        else:
            sys.exit(f"input not found: {x}")
    names = {}
    for q in paths:
        n = os.path.splitext(os.path.basename(q))[0]
        if n in names and os.path.abspath(names[n]) != os.path.abspath(q):
            sys.exit(f"two inputs have the same name {n}.stm: {names[n]} and {q} (use separate runs)")
        names[n] = q
    return list(names.values())


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] - %(message)s")
    a = parse_args()
    from omegaconf import OmegaConf
    from src.lm_filter import LMFilter, save_scores
    from src.metrics import read_stm, write_stm
    from transcribe import write_labels

    cfg = OmegaConf.load(os.path.join(HERE, "configs", "config.yaml"))
    lm = None
    if a.lm_model:
        lm_cfg = dict(OmegaConf.to_container(cfg.segment.lm_filter), enabled=True,
                      model=os.path.abspath(a.lm_model), dry_run=a.lm_dry_run)
        if a.lm_min_words is not None:
            lm_cfg["min_words"] = a.lm_min_words
        if a.lm_threshold is not None:
            lm_cfg["threshold"] = a.lm_threshold
        if a.lm_keep:
            lm_cfg["keep"] = list(lm_cfg.get("keep") or []) + a.lm_keep
        if a.lm_keep_file:
            lm_cfg["keep_file"] = os.path.abspath(a.lm_keep_file)
        if a.lm_keep_mode:
            lm_cfg["keep_mode"] = a.lm_keep_mode
        lm = LMFilter.from_cfg(lm_cfg)
    match = OmegaConf.to_container(cfg.match)
    rep = None
    if a.rep_filter:
        from src.repeat_filter import RepeatFilter, save_report as save_rep_report, stats as rep_stats
        rep_cfg = dict(OmegaConf.to_container(cfg.segment.repeat_filter), enabled=True)
        for key in ("action", "min_other_words", "min_repeats", "min_repeats_ngram", "max_ngram", "keep_copies"):
            if getattr(a, "rep_" + key) is not None:
                rep_cfg[key] = getattr(a, "rep_" + key)
        rep = RepeatFilter.from_cfg(rep_cfg)

    paths = collect(a.inputs)
    if not paths:
        sys.exit("no STM files found")
    os.makedirs(a.out_dir, exist_ok=True)
    out_abs = os.path.abspath(a.out_dir)
    tot = dict(inp=0, ph=0, short=0, rep=0, rep_col=0, dedup=0, lm=0, empty=0, out=0)
    for q in paths:
        name = os.path.splitext(os.path.basename(q))[0]
        if os.path.dirname(os.path.abspath(q)) == out_abs:
            sys.exit(f"--out_dir is the folder of the input {q}: choose another one (inputs would be overwritten)")
        rows = sorted(read_stm(q), key=lambda r: (r["file"], r["start"], r["end"]))
        st = dict(inp=len(rows))
        if a.drop_placeholder:
            ph = " ".join(a.short_text.split())
            n = len(rows)
            rows = [r for r in rows if " ".join(r["text"].split()) != ph]
            st["ph"] = n - len(rows)
        if a.min_dur > 0:
            n = len(rows)
            rows = [r for r in rows if r["end"] - r["start"] >= a.min_dur - 1e-6]
            st["short"] = n - len(rows)
        if rep:
            rows, rrecs = rep(rows, describe=lambda r: dict(start=r["start"], end=r["end"], speaker=r["speaker"]))
            st["rep"] = sum(r["action"] == "drop" for r in rrecs)
            st["rep_col"] = len(rrecs) - st["rep"]
            if a.rep_report:
                save_rep_report(rrecs, os.path.join(a.out_dir, "_repeat_filter", name + ".tsv"))
        if a.approach != "none":
            from src.overlap_bench import apply_methods, find_events
            out = []
            for f in dict.fromkeys(r["file"] for r in rows):  # per recording
                srt, ev = find_events([r for r in rows if r["file"] == f])
                outs, dec = apply_methods(srt, ev, dict(match))
                out += outs[a.approach]
                st["dedup"] = st.get("dedup", 0) + sum(x["is_dup"] for x in dec)
            rows = out
        n = len(rows)
        if not a.write_empty:
            rows = [r for r in rows if r["text"].strip()]
        st["empty"] = n - len(rows)
        recs = []
        if lm:
            rows, recs = lm(rows, describe=lambda r: dict(start=r["start"], end=r["end"], speaker=r["speaker"]))
            st["lm"] = sum(r["dropped"] for r in recs)
            if a.lm_scores:
                save_scores(recs, os.path.join(a.out_dir, "_lm_filter", name + ".tsv"))
        st["out"] = len(rows)
        rows.sort(key=lambda r: (r["file"], r["start"], r["end"]))
        write_stm(rows, os.path.join(a.out_dir, name + ".stm"))
        write_labels(os.path.join(a.out_dir, name + ".stm"), os.path.join(a.out_dir, name + ".txt"))
        if len({r["file"] for r in rows}) > 1:
            log.warning("%s holds several recordings: its .txt labels mix them", q)
        msg = f"{name}: {st['inp']} -> {st['out']} segs"
        if a.drop_placeholder:
            msg += f" | placeholder -{st['ph']}"
        if a.min_dur > 0:
            msg += f" | <{a.min_dur:g}s -{st['short']}"
        if rep:
            msg += " | " + rep_stats(rrecs)
        if a.approach != "none":
            msg += f" | {a.approach}: {st['dedup']} duplicated overlaps"
        if st["empty"]:
            msg += f" | empty -{st['empty']}"
        if lm:
            msg += (f" | LM: {len(recs)} scored (<{lm.min_words} words), "
                    f"{sum(r['ppl'] > lm.threshold for r in recs)} ppl>{lm.threshold:g} "
                    f"({sum(r['ppl'] > lm.threshold and r['keep_list'] for r in recs)} on keep list), -{st['lm']}"
                    + (" (dry run)" if lm.dry_run else ""))
        log.info(msg)
        for k in tot:
            tot[k] += st.get(k, 0)
    print(f"done: {len(paths)} file(s), {tot['inp']} -> {tot['out']} segments "
          f"(placeholder -{tot['ph']}, short -{tot['short']}, repeat -{tot['rep']} / {tot['rep_col']} collapsed, empty -{tot['empty']}, LM -{tot['lm']}) "
          f"-> {out_abs}")


if __name__ == "__main__":
    main()
