#!/usr/bin/env python3
"""
Run ONE ASR model over datasets x diarization systems (model loaded once), save STMs, score
DER / cpWER / tcpWER, and write a combined table.

    python run_matrix.py asr-models@asr=whisper-large-v3-turbo-base
    python run_matrix.py -m asr-models@asr=whisper-large-v3-turbo-base,whisper-large-v3-turbo,granite-speech-5.0-2b
    python run_matrix.py 'matrix.diar=[gt,nemotron]' 'matrix.datasets=[sim_aishell4_3to5spk_small]'
    python run_matrix.py matrix.eval=false        # only produce STMs

Outputs (matrix.out_root):
    <dataset>/stm/<asr>__diar-<diar>/<uttid>.stm      hypothesis STM per file
    <dataset>/ref.stm, <dataset>/results/...          reference + per-system scores
    summary_all.csv / summary_all.md                   all datasets x diar x asr found so far
"""
import csv
import glob
import logging
import os

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict

from src.eval_runner import score_systems
from src.pipeline import transcribe_set
from src.resolvers import lang_of, register

register()
log = logging.getLogger("spk_asr.matrix")


def dataset_cfg(cfg, ds):
    c = cfg.copy()
    with open_dict(c):
        c.benchmark.root = cfg.matrix.root
        c.benchmark.dataset = ds
        c.benchmark.language = lang_of(ds, cfg.matrix.languages) or cfg.benchmark.language
    return c


def collect(out_root):
    rows = []
    for p in sorted(glob.glob(os.path.join(out_root, "*", "results", "summary.csv"))):
        ds = p.split(os.sep)[-3]
        for r in csv.DictReader(open(p)):
            asr, _, diar = r["system"].partition("__diar-")
            rows.append({"dataset": ds, "asr": asr, "diar": diar, **r})
    if not rows:
        return
    keys = ["dataset", "asr", "diar", "files", "DER", "MS", "FA", "CS", "cpWER", "tcpWER", "WER", "CER", "ref_words"]
    with open(os.path.join(out_root, "summary_all.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    # markdown: rows = asr x diar, column groups = dataset x (DER, cpWER, tcpWER)
    dsets = sorted({r["dataset"] for r in rows})
    idx = {(r["asr"], r["diar"], r["dataset"]): r for r in rows}
    systems = sorted({(r["asr"], r["diar"]) for r in rows})
    names = [d.replace("sim_", "") for d in dsets]
    hdr = ["ASR", "diar"] + [f"{n} {m}" for n in names for m in ("DER", "cpWER", "tcpWER")]
    md = ["Scores in %.", "",
          "| " + " | ".join(hdr) + " |", "|:---|:---|" + "---:|" * (len(hdr) - 2)]
    for a, d in systems:
        cells = []
        for ds in dsets:
            r = idx.get((a, d, ds))
            cells += [r[m] if r and r.get(m) not in (None, "") else "N/A" for m in ("DER", "cpWER", "tcpWER")]
        md.append("| " + " | ".join([a, d] + cells) + " |")
    open(os.path.join(out_root, "summary_all.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


@hydra.main(version_base=None, config_path="configs", config_name="matrix")
def main(cfg: DictConfig):
    model = instantiate(cfg.asr, _convert_="all")
    for ds in cfg.matrix.datasets:
        c = dataset_cfg(cfg, ds)
        model.set_language(c.benchmark.language)
        stm_dirs = {}
        for diar in cfg.matrix.diar:
            with open_dict(c):
                c.data.rttm_name = diar
            rttm_dir, stm_dir = c.data.rttm_dir, c.output.stm_dir   # resolved per dataset/diar
            if not os.path.isdir(rttm_dir):
                log.warning("[%s] diarization dir missing, skip: %s", ds, rttm_dir)
                continue
            transcribe_set(model, c.data.audio_dir, rttm_dir, stm_dir, c.segment, c.data.sample_rate,
                           c.data.audio_ext, c.data.files, c.output.overwrite, c.output.channel,
                           c.output.write_empty, tag=f"[{ds}|{diar}|{cfg.asr.name}|{cfg.approach}]",
                           approach=cfg.approach, match=cfg.match)
            stm_dirs[os.path.basename(os.path.normpath(stm_dir))] = stm_dir
        if cfg.matrix.eval and stm_dirs:
            # score every system present for this dataset (also those from other ASR runs)
            all_dirs = {os.path.basename(p): p for p in glob.glob(os.path.join(c.output.root, "stm", "*")) if os.path.isdir(p)}
            score_systems(c, all_dirs, verbose=False)
    if cfg.matrix.eval:
        collect(cfg.matrix.out_root)


if __name__ == "__main__":
    main()
