#!/usr/bin/env python3
"""Re-run the text-only post-processing on existing STMs (no audio, no ASR) -> new STM + Audacity labels.

Steps, in pipeline order (each optional). The script / repetition / LM filters also run when they are enabled
in configs/config.yaml (segment.script_filter / repeat_filter / lm_filter incl. lm_filter.model) - no flag needed
then; flags override single values, --no_script_filter / --no_rep_filter / --no_lm switch them off.
  1. --drop_placeholder   remove short-segment placeholders ("[tiếng nói ngắn]")  (= short_action drop)
     --min_dur S          remove segments shorter than S seconds
  1b. --script_filter     keep only Vietnamese/English text: remove Chinese etc., fold Müller -> Muller
  2. --rep_filter         looping hallucinations ("dạ dạ dạ dạ"): drop the segment or collapse the loop
  3. --approach A2|A3     overlap de-duplication (only for STMs written with A1 / raw ASR; A3 output is
                          already de-duplicated)
  4. --lm_model PATH      KenLM perplexity filter for segments with < --lm_min_words words

Inputs: STM files and/or directories of *.stm (mixed is fine). Each input <name>.stm gives
  <out_dir>/<name>.stm   <file> <channel> <speaker> <start> <end> <text>
  <out_dir>/<name>.txt   Audacity labels: <start>\t<end>\t<speaker>: <text>
  <out_dir>/_lm_filter/<name>.tsv   with --lm_scores
  <out_dir>/_repeat_filter/<name>.tsv   with --rep_report
  <out_dir>/_script_filter/<name>.tsv   with --script_report

Examples:
  python postprocess_stm.py out/meeting1/meeting1.stm --out_dir pp --drop_placeholder
  python postprocess_stm.py out/mtg --out_dir pp --lm_model vi_4gram.bin --lm_dry_run --lm_scores
  python postprocess_stm.py out/mtg --out_dir pp --rep_filter --rep_report
  python postprocess_stm.py out/mtg --out_dir pp --script_filter --script_report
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

    from src.cli_filters import add_filter_args
    add_filter_args(p)

    p.add_argument("--write_empty", action="store_true", help="keep segments with empty text")
    a = p.parse_args()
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
    from src.cli_filters import describe, resolve_filters
    from src.repeat_filter import RepeatFilter, save_report as save_rep_report, stats as rep_stats
    from src.script_filter import ScriptFilter, save_report as save_sc_report, stats as sc_stats
    sc_cfg, rep_cfg, lm_cfg = resolve_filters(a, cfg.segment, lambda m: sys.exit(f"postprocess_stm.py: error: {m}"))
    log.info("filters: %s", describe(sc_cfg, rep_cfg, lm_cfg))
    sc, rep, lm = ScriptFilter.from_cfg(sc_cfg), RepeatFilter.from_cfg(rep_cfg), LMFilter.from_cfg(lm_cfg)
    match = OmegaConf.to_container(cfg.match)

    paths = collect(a.inputs)
    if not paths:
        sys.exit("no STM files found")
    os.makedirs(a.out_dir, exist_ok=True)
    out_abs = os.path.abspath(a.out_dir)
    tot = dict(inp=0, ph=0, short=0, sc=0, sc_chg=0, rep=0, rep_col=0, dedup=0, lm=0, empty=0, out=0)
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
        if sc:
            rows, srecs = sc(rows, describe=lambda r: dict(start=r["start"], end=r["end"], speaker=r["speaker"]))
            st["sc"] = sum(r["action"] == "drop" for r in srecs)
            st["sc_chg"] = len(srecs) - st["sc"]
            if sc_cfg['save_report']:
                save_sc_report(srecs, os.path.join(a.out_dir, "_script_filter", name + ".tsv"))
        if rep:
            rows, rrecs = rep(rows, describe=lambda r: dict(start=r["start"], end=r["end"], speaker=r["speaker"]))
            st["rep"] = sum(r["action"] == "drop" for r in rrecs)
            st["rep_col"] = len(rrecs) - st["rep"]
            if rep_cfg['save_report']:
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
            if lm_cfg['save_scores']:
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
        if sc:
            msg += " | " + sc_stats(srecs)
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
          f"(placeholder -{tot['ph']}, short -{tot['short']}, "
          + (f"script -{tot['sc']} / {tot['sc_chg']} changed, " if sc else "")
          + f"repeat -{tot['rep']} / {tot['rep_col']} collapsed, empty -{tot['empty']}, LM -{tot['lm']}) "
          f"-> {out_abs}")


if __name__ == "__main__":
    main()
