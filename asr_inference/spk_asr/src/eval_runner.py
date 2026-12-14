import csv
import glob
import json
import logging
import os

from omegaconf import OmegaConf

from .metrics import evaluate, labels_to_ref_stm, stm_dir_to_ref_stm
from .pipeline import DIAR_SIDECAR

log = logging.getLogger("spk_asr.eval")
COLS = ["system", "files", "DER", "MS", "FA", "CS", "cpWER", "tcpWER", "WER", "CER",
        "ref_words", "cp_ins", "cp_del", "cp_sub", "missed_speaker", "falarm_speaker"]


def build_ref(cfg):
    b = cfg.benchmark
    os.makedirs(os.path.dirname(os.path.abspath(cfg.eval.ref_stm)), exist_ok=True)
    if b.get("ref_stm_dir"):
        nf, ns = stm_dir_to_ref_stm(b.ref_stm_dir, cfg.eval.ref_stm)
        src = b.ref_stm_dir
    else:
        nf, ns = labels_to_ref_stm(b.ref_labels_dir, b.ref_labels_glob, b.ref_labels_suffix, cfg.eval.ref_stm)
        src = b.ref_labels_dir
    log.info("reference STM: %d files, %d segments (from %s) -> %s", nf, ns, src, cfg.eval.ref_stm)
    if nf == 0:
        raise SystemExit(f"no reference found in {src}")


def hyp_rttm_dir(stm_dir):
    p = os.path.join(stm_dir, DIAR_SIDECAR)
    return open(p).read().strip() if os.path.exists(p) else None


def merge_dir(stm_dir, out_path):
    with open(out_path, "w", encoding="utf-8") as out:
        for p in sorted(glob.glob(os.path.join(stm_dir, "*.stm"))):
            out.write(open(p, encoding="utf-8").read())
    return out_path


def score_systems(cfg, stm_dirs, verbose=True):
    """stm_dirs: {system_name: dir with per-file .stm}. Writes CSV/JSON/markdown table, returns rows."""
    build_ref(cfg)
    norm = OmegaConf.to_container(cfg.eval.normalize)
    if cfg.benchmark.get("language") in ("zh", "ja", "yue"):
        norm["char_level"] = True
    res_dir = cfg.eval.results_dir
    os.makedirs(res_dir, exist_ok=True)
    rows = []
    for name, d in sorted(stm_dirs.items()):
        if not glob.glob(os.path.join(d, "*.stm")):
            continue
        hyp = merge_dir(d, os.path.join(res_dir, f"hyp__{name}.stm"))
        s, per_file, missing = evaluate(cfg.eval.ref_stm, hyp, norm, cfg.eval.tcpwer_collar, cfg.eval.der_collar,
                                        der_ref_rttm_dir=cfg.benchmark.rttm_dir, tmp_dir=res_dir,
                                        der_hyp_rttm_dir=hyp_rttm_dir(d))
        if missing:
            log.warning("[%s] %d reference files without output (not scored): %s", name, len(missing), missing[:5])
        rows.append({"system": name, **s})
        with open(os.path.join(res_dir, f"per_file__{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_file[0]))
            w.writeheader(); w.writerows(per_file)
        log.info("[%s] DER %.2f | cpWER %.2f | tcpWER %.2f | WER %.2f", name, s["DER"], s["cpWER"], s["tcpWER"], s["WER"])

    with open(os.path.join(res_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(rows, open(os.path.join(res_dir, "summary.json"), "w"), indent=2, ensure_ascii=False)

    hdr = ["system", "DER", "MS", "FA", "CS", "cpWER", "tcpWER", "WER", "CER"]
    md = [f"**{cfg.benchmark.name}** — tcpWER collar {cfg.eval.tcpwer_collar}s, DER collar {cfg.eval.der_collar}s (%)", "",
          "| " + " | ".join(hdr) + " |", "|:---|" + "---:|" * (len(hdr) - 1)]
    for r in rows:
        md.append("| " + " | ".join([r["system"]] + [f"{r[k]:.2f}" if r.get(k) is not None else "N/A" for k in hdr[1:]]) + " |")
    open(os.path.join(res_dir, "summary.md"), "w").write("\n".join(md) + "\n")
    if verbose:
        print("\n".join(md))
    return rows
