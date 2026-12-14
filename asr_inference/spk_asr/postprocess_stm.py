#!/usr/bin/env python3
"""Re-run the text-only post-processing on existing STMs (no audio, no ASR) -> new STM + Audacity labels.

Steps, in pipeline order (each optional):
  1. --drop_placeholder   remove short-segment placeholders ("[tiếng nói ngắn]")  (= short_action drop)
     --min_dur S          remove segments shorter than S seconds
  2. --approach A2|A3     overlap de-duplication (only for STMs written with A1 / raw ASR; A3 output is
                          already de-duplicated)
  3. --lm_model PATH      KenLM perplexity filter for segments with < --lm_min_words words

Inputs: STM files and/or directories of *.stm (mixed is fine). Each input <name>.stm gives
  <out_dir>/<name>.stm   <file> <channel> <speaker> <start> <end> <text>
  <out_dir>/<name>.txt   Audacity labels: <start>\t<end>\t<speaker>: <text>
  <out_dir>/_lm_filter/<name>.tsv   with --lm_scores

Examples:
  python postprocess_stm.py out/meeting1/meeting1.stm --out_dir pp --drop_placeholder
  python postprocess_stm.py out/mtg --out_dir pp --lm_model vi_4gram.bin --lm_dry_run --lm_scores
  python postprocess_stm.py out/mtg --out_dir pp --drop_placeholder --lm_model vi_4gram.bin --lm_threshold 800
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

    l = p.add_argument_group("KenLM filter (segment.lm_filter.* defaults from configs/config.yaml)")
    l.add_argument("--lm_model", help="KenLM .arpa/.bin -> enables the filter (needs the kenlm package)")
    l.add_argument("--lm_min_words", type=int, help="only segments with fewer words are scored (default 3)")
    l.add_argument("--lm_threshold", type=float, help="drop if perplexity > this (default 1000)")
    l.add_argument("--lm_dry_run", action="store_true", help="score only, drop nothing")
    l.add_argument("--lm_scores", action="store_true", help="write <out_dir>/_lm_filter/<name>.tsv")

    p.add_argument("--write_empty", action="store_true", help="keep segments with empty text")
    a = p.parse_args()
    if (a.lm_min_words is not None or a.lm_threshold is not None or a.lm_dry_run or a.lm_scores) and not a.lm_model:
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
        lm = LMFilter.from_cfg(lm_cfg)
    match = OmegaConf.to_container(cfg.match)

    paths = collect(a.inputs)
    if not paths:
        sys.exit("no STM files found")
    os.makedirs(a.out_dir, exist_ok=True)
    out_abs = os.path.abspath(a.out_dir)
    tot = dict(inp=0, ph=0, short=0, dedup=0, lm=0, empty=0, out=0)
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
        if a.approach != "none":
            msg += f" | {a.approach}: {st['dedup']} duplicated overlaps"
        if st["empty"]:
            msg += f" | empty -{st['empty']}"
        if lm:
            msg += (f" | LM: {len(recs)} scored (<{lm.min_words} words), "
                    f"{sum(r['ppl'] > lm.threshold for r in recs)} ppl>{lm.threshold:g}, -{st['lm']}"
                    + (" (dry run)" if lm.dry_run else ""))
        log.info(msg)
        for k in tot:
            tot[k] += st.get(k, 0)
    print(f"done: {len(paths)} file(s), {tot['inp']} -> {tot['out']} segments "
          f"(placeholder -{tot['ph']}, short -{tot['short']}, empty -{tot['empty']}, LM -{tot['lm']}) "
          f"-> {out_abs}")


if __name__ == "__main__":
    main()
