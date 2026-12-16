"""Command-line options for the text filters (script + repetition + KenLM), shared by transcribe.py and
postprocess_stm.py.

configs/config.yaml (segment.script_filter / repeat_filter / lm_filter) gives the defaults; flags override them:
  - a filter runs if it is enabled in the config OR turned on by a flag (--script_filter / --rep_filter /
    --lm_model), and --no_script_filter / --no_rep_filter / --no_lm switch it off for one run;
  - other --script_* / --rep_* / --lm_* flags override single config values;
  - report/score TSVs are written only with --script_report / --rep_report / --lm_scores (config save_* is for
    run_asr.py),
    so --out_dir holds only <name>.stm and <name>.txt by default.
"""
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # spk_asr/
REP_KEYS = ("action", "min_other_words", "min_repeats", "min_repeats_ngram", "max_ngram", "keep_copies")


def add_filter_args(p):
    s = p.add_argument_group("script filter (keep only Vietnamese/English text, e.g. remove Chinese hallucinations); "
                             "default: segment.script_filter in configs/config.yaml")
    s.add_argument("--script_filter", action="store_true", help="turn it on (even if the config has enabled: false)")
    s.add_argument("--no_script_filter", action="store_true", help="turn it off (even if the config has enabled: true)")
    s.add_argument("--script_action", choices=["auto", "remove", "drop"],
                   help="auto (default): remove the foreign text, drop the segment if nothing is left | remove: never "
                        "drop | drop: drop any segment with foreign text")
    s.add_argument("--script_min_words", type=int, help="auto: drop if fewer words than this remain (default 1)")
    s.add_argument("--no_fold_latin", action="store_true",
                   help="remove words with Latin letters Vietnamese does not use (default: fold them, Müller -> Muller)")
    s.add_argument("--script_extra_chars", help='extra allowed characters, e.g. "°%%€"')
    s.add_argument("--script_report", action="store_true",
                   help="write <out_dir>/_script_filter/<name>.tsv with the changed segments")

    r = p.add_argument_group("repetition filter (looping hallucinations like 'dạ dạ dạ dạ'); "
                             "default: segment.repeat_filter in configs/config.yaml")
    r.add_argument("--rep_filter", action="store_true", help="turn it on (even if the config has enabled: false)")
    r.add_argument("--no_rep_filter", action="store_true", help="turn it off (even if the config has enabled: true)")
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

    l = p.add_argument_group("KenLM filter for very short segments; default: segment.lm_filter in configs/config.yaml "
                             "(runs if enabled there with a model, or with --lm_model)")
    l.add_argument("--lm_model", help="KenLM .arpa/.bin -> turns the filter on (overrides segment.lm_filter.model)")
    l.add_argument("--no_lm", action="store_true", help="turn it off (even if the config enables it)")
    l.add_argument("--lm_min_words", type=int, help="only segments with fewer words are scored (default 3)")
    l.add_argument("--lm_threshold", type=float, help="drop if perplexity > this (default 1000)")
    l.add_argument("--lm_dry_run", action="store_true", help="score only, drop nothing")
    l.add_argument("--lm_keep", nargs="+", metavar="TEXT",
                   help='never drop these texts (added to the config list), e.g. --lm_keep "vâng" "dạ" "đồng ý"')
    l.add_argument("--lm_keep_file", help="never drop the texts in this file (replaces segment.lm_filter.keep_file)")
    l.add_argument("--lm_keep_mode", choices=["phrase", "words"],
                   help="phrase (default): whole text equals an entry | words: every word is in the list")
    l.add_argument("--lm_scores", action="store_true",
                   help="write <out_dir>/_lm_filter/<name>.tsv with the scores (to tune --lm_threshold)")


def _path(x):
    """Config/CLI path: absolute, else relative to the current dir if it exists there, else to spk_asr/."""
    if not x:
        return x
    x = os.path.expanduser(str(x))
    if os.path.isabs(x) or os.path.exists(x):
        return os.path.abspath(x)
    return os.path.join(HERE, x)


def resolve_filters(a, seg_cfg, error):
    """a: argparse namespace; seg_cfg: the config's `segment` (DictConfig/dict); error: callable(msg) that exits.
    Returns (script_filter dict, repeat_filter dict, lm_filter dict), all with `enabled` resolved and file paths
    made absolute."""
    from omegaconf import OmegaConf
    to = lambda c: OmegaConf.to_container(c, resolve=True) if OmegaConf.is_config(c) else dict(c or {})

    sc = to(seg_cfg.get("script_filter"))
    if a.script_filter and a.no_script_filter:
        error("--script_filter and --no_script_filter together")
    sc["enabled"] = (bool(sc.get("enabled")) or a.script_filter) and not a.no_script_filter
    if a.script_action is not None:
        sc["action"] = a.script_action
    if a.script_min_words is not None:
        sc["min_words"] = a.script_min_words
    if a.no_fold_latin:
        sc["fold_latin"] = False
    if a.script_extra_chars is not None:
        sc["extra_chars"] = a.script_extra_chars
    sc["save_report"] = a.script_report
    sc_flags = [a.script_action is not None, a.script_min_words is not None, a.no_fold_latin,
                a.script_extra_chars is not None, a.script_report]
    if any(sc_flags) and not sc["enabled"]:
        error("--script_* options need the script filter on: --script_filter, or segment.script_filter.enabled: true")

    rep = to(seg_cfg.get("repeat_filter"))
    if a.rep_filter and a.no_rep_filter:
        error("--rep_filter and --no_rep_filter together")
    rep["enabled"] = (bool(rep.get("enabled")) or a.rep_filter) and not a.no_rep_filter
    for k in REP_KEYS:
        if getattr(a, "rep_" + k) is not None:
            rep[k] = getattr(a, "rep_" + k)
    rep["save_report"] = a.rep_report
    rep_flags = [getattr(a, "rep_" + k) is not None for k in REP_KEYS] + [a.rep_report]
    if any(rep_flags) and not rep["enabled"]:
        error("--rep_* options need the repetition filter on: --rep_filter, or segment.repeat_filter.enabled: true")

    lm = to(seg_cfg.get("lm_filter"))
    if a.lm_model and a.no_lm:
        error("--lm_model and --no_lm together")
    if a.lm_model:
        lm["model"] = a.lm_model
    lm["enabled"] = (bool(lm.get("enabled")) or bool(a.lm_model)) and not a.no_lm
    lm["model"] = _path(lm.get("model"))
    if a.lm_min_words is not None:
        lm["min_words"] = a.lm_min_words
    if a.lm_threshold is not None:
        lm["threshold"] = a.lm_threshold
    if a.lm_dry_run:
        lm["dry_run"] = True
    if a.lm_keep:
        lm["keep"] = list(lm.get("keep") or []) + list(a.lm_keep)
    if a.lm_keep_file:
        lm["keep_file"] = a.lm_keep_file
    lm["keep_file"] = _path(lm.get("keep_file"))
    if a.lm_keep_mode:
        lm["keep_mode"] = a.lm_keep_mode
    lm["save_scores"] = a.lm_scores
    lm_flags = [a.lm_min_words is not None, a.lm_threshold is not None, a.lm_dry_run, a.lm_scores,
                bool(a.lm_keep), bool(a.lm_keep_file), bool(a.lm_keep_mode)]
    if any(lm_flags) and not lm["enabled"]:
        error("--lm_* options need the LM filter on: --lm_model PATH, or segment.lm_filter.enabled: true "
              "+ segment.lm_filter.model in configs/config.yaml")
    if lm["enabled"]:
        if not lm.get("model"):
            error("LM filter is on but no model: pass --lm_model or set segment.lm_filter.model in configs/config.yaml")
        if not os.path.isfile(lm["model"]):
            error(f"KenLM model not found: {lm['model']}")
        if lm.get("keep_file") and not os.path.isfile(lm["keep_file"]):
            error(f"keep file not found: {lm['keep_file']}")
    return sc, rep, lm


def describe(sc, rep, lm):
    """One log line saying which filters will run."""
    s = (f"script filter ON ({sc.get('action', 'auto')}, "
         + ("fold latin" if sc.get("fold_latin", True) else "remove foreign latin") + ") | ") if sc["enabled"] else ""
    r = (f"repeat filter ON ({rep.get('action')}, >= {rep.get('min_repeats')}x word / "
         f"{rep.get('min_repeats_ngram')}x phrase)") if rep["enabled"] else "repeat filter off"
    if lm["enabled"]:
        keep = len(lm.get("keep") or []), os.path.basename(lm["keep_file"]) if lm.get("keep_file") else None
        m = (f"LM filter ON ({lm['model']}, < {lm.get('min_words')} words, ppl > {lm.get('threshold')}"
             + (", DRY RUN" if lm.get("dry_run") else "")
             + (f", keep: {keep[0]} texts" if keep[0] else "") + (f" + {keep[1]}" if keep[1] else "") + ")")
    else:
        m = "LM filter off"
    return f"{s}{r} | {m}"
