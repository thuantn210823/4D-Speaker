#!/usr/bin/env python3
"""
Overlap-handling benchmark (see configs/overlap_bench.yaml).

For each dataset:
  1. ASR on the segments of rttm-<diar>                       -> stm/<model>/A1/*.stm
  2. find head/tail overlaps (on the raw RTTM and on the decoded segments) -> overlaps/
  3. A2 / A3 from A1 with fuzzy duplicate matching            -> stm/<model>/A2, A3
  4. cpWER and WER with S/I/D for every (method, model)       -> scores/<model>.json
  5. rich table per dataset: rows A1..A3, cols M1..M4         -> results/<dataset>.{txt,html,csv,json}
Models live in different envs: run once per model, then `bench.stage=report` (or any run) rebuilds tables.
"""
import csv
import glob
import json
import logging
import os
from collections import defaultdict

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict

from src.metrics import normalize, read_stm, stm_dir_to_ref_stm, write_stm
from src.overlap_bench import apply_methods, find_events, save_events
from src.pipeline import transcribe_set
from src.resolvers import register

register()
log = logging.getLogger("overlap_bench")


# --------------------------------------------------------------------------- helpers
def ds_cfg(cfg, ds):
    c = cfg.copy()
    with open_dict(c):
        c.benchmark.root, c.benchmark.dataset = cfg.bench.root, ds
        c.data.rttm_name = cfg.bench.diar
    return c


def rows_by_file(stm_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(stm_dir, "*.stm"))):
        fid = os.path.splitext(os.path.basename(p))[0]
        out[fid] = read_stm(p, file_id=fid)
    return out


def rttm_rows(rttm_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(rttm_dir, "*.rttm"))):
        fid = os.path.splitext(os.path.basename(p))[0]
        rows = []
        for line in open(p):
            q = line.split()
            if q and q[0] == "SPEAKER":
                s, d = float(q[3]), float(q[4])
                rows.append(dict(file=fid, channel="1", speaker=q[7], start=s, end=s + d, text=""))
        out[fid] = rows
    return out


def save_overlap_rttm(d, events_by_file):
    os.makedirs(d, exist_ok=True)
    for fid, evs in events_by_file.items():
        with open(os.path.join(d, fid + ".rttm"), "w") as f:
            for e in evs:
                f.write(f"SPEAKER {fid} 1 {e['ov_start']:.3f} {e['ov_dur']:.3f} <NA> <NA> "
                        f"OVL_{e['tail_spk']}>{e['head_spk']} <NA> <NA>\n")


# --------------------------------------------------------------------------- scoring
def score(ref_rows, hyp_rows, norm):
    import meeteval
    from decimal import Decimal  # noqa: F401  (meeteval needs it for tcp; kept for parity)

    def nrows(rows):
        return [{**r, "text": normalize(r["text"], **norm)} for r in rows if normalize(r["text"], **norm)]

    files = sorted({r["file"] for r in ref_rows})
    hyp_rows = [r for r in hyp_rows if r["file"] in set(files)]
    if not files:
        return None
    tmp = "/tmp/_ovb_%d" % os.getpid()
    os.makedirs(tmp, exist_ok=True)
    rp, hp = os.path.join(tmp, "ref.stm"), os.path.join(tmp, "hyp.stm")
    write_stm(nrows(ref_rows), rp)
    write_stm(nrows(hyp_rows), hp)
    cp = meeteval.wer.combine_error_rates(meeteval.wer.cpwer(rp, hp))
    acc = defaultdict(int)
    for f in files:  # speaker-agnostic WER: all words of the file in time order
        cat = lambda rows: " ".join(r["text"] for r in sorted(nrows([x for x in rows if x["file"] == f]),
                                                             key=lambda r: r["start"]))
        e = meeteval.wer.siso_word_error_rate(cat(ref_rows), cat(hyp_rows))
        for k in ("substitutions", "insertions", "deletions", "errors", "length"):
            acc[k] += getattr(e, k)
    def pack(S, I, D, N):
        pct = lambda x: round(100 * x / max(N, 1), 2)
        return dict(S=pct(S), I=pct(I), D=pct(D), WER=pct(S + I + D), N=int(N), S_n=int(S), I_n=int(I), D_n=int(D))
    return dict(cpWER=pack(cp.substitutions, cp.insertions, cp.deletions, cp.length),
                WER=pack(acc["substitutions"], acc["insertions"], acc["deletions"], acc["length"]),
                files=len(files))


def overlap_regions(ev_by_file, pad):
    return {f: [(e["ov_start"] - pad, e["ov_end"] + pad) for e in evs] for f, evs in ev_by_file.items()}


def in_regions(rows, regions):
    """rows (segments) that intersect any overlap region of their file."""
    out = []
    for r in rows:
        if any(r["start"] < b and r["end"] > a for a, b in regions.get(r["file"], [])):
            out.append(r)
    return out


# --------------------------------------------------------------------------- report
def report(cfg, ds, out_root):
    from rich.console import Console
    from rich.table import Table

    models, methods = dict(cfg.bench.models), dict(cfg.bench.methods)
    # any other model scored in this folder gets an extra column (M6, M7, ...)
    found = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(os.path.join(out_root, "scores", "*.json")))
    for name in found:
        if name not in models.values():
            models[f"M{len(models) + 1}"] = name
    log.info("[%s] scores found: %s", ds, found or "none")
    scores = {}
    for mid, name in models.items():
        p = os.path.join(out_root, "scores", f"{name}.json")
        if os.path.exists(p):
            scores[mid] = json.load(open(p))
    con = Console(record=True, width=60 + 36 * len(models))
    rows_csv = []
    scopes = [("all", "whole recordings"),
              ("overlap", "overlap regions only (segments touching a head/tail overlap of the system diarization)")]
    for scope, desc in scopes:
        t = Table(title=f"Overlap handling — {ds}  (diar: {cfg.bench.diar})\nscope: {desc}", show_lines=True)
        t.add_column("method", style="bold")
        for mid, name in models.items():
            t.add_column(f"{mid}\n{name}", justify="right")
        for aid, meth in methods.items():
            cells = []
            for mid, name in models.items():
                s = (scores.get(mid, {}).get(aid) or {}).get(scope)
                if not s:
                    cells.append("N/A"); continue
                c, w = s["cpWER"], s["WER"]
                cells.append(f"cpWER {c['S']:.1f}|{c['I']:.1f}|{c['D']:.1f}  [b]{c['WER']:.2f}[/b]\n"
                             f"WER   {w['S']:.1f}|{w['I']:.1f}|{w['D']:.1f}  [b]{w['WER']:.2f}[/b]")
                for kind in ("cpWER", "WER"):
                    x = s[kind]
                    rows_csv.append(dict(dataset=ds, scope=scope, method=aid, method_name=meth, model=mid,
                                         model_name=name, metric=kind, S_pct=x["S"], I_pct=x["I"], D_pct=x["D"],
                                         WER=x["WER"], ref_words=x["N"], S=x["S_n"], I=x["I_n"], D=x["D_n"]))
            t.add_row(f"{aid}\n{meth}", *cells)
        t.caption = ("cell = S%|I%|D%  WER%  (percent of reference words; cpWER = speaker-attributed)\n"
                     + "  ".join(f"{a}={m}" for a, m in methods.items()))
        con.print(t)
        con.print()
    res = os.path.join(cfg.bench.out_root, "results")
    os.makedirs(res, exist_ok=True)
    con.save_text(os.path.join(res, f"{ds}.txt"), clear=False)
    con.save_html(os.path.join(res, f"{ds}.html"))
    with open(os.path.join(res, f"{ds}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "scope", "method", "method_name", "model", "model_name", "metric",
                                          "S_pct", "I_pct", "D_pct", "WER", "ref_words", "S", "I", "D"])
        w.writeheader(); w.writerows(rows_csv)
    json.dump(dict(dataset=ds, diar=cfg.bench.diar, models=models, methods=methods, scores=scores,
                   match=OmegaConf.to_container(cfg.bench.match)),
              open(os.path.join(res, f"{ds}.json"), "w"), indent=2, ensure_ascii=False)
    log.info("tables -> %s/%s.{txt,html,csv,json}", res, ds)


# --------------------------------------------------------------------------- main
@hydra.main(version_base=None, config_path="configs", config_name="overlap_bench")
def main(cfg: DictConfig):
    match = OmegaConf.to_container(cfg.bench.match)
    norm = OmegaConf.to_container(cfg.eval.normalize)
    model = None
    if cfg.bench.stage == "all":
        model = instantiate(cfg.asr, _convert_="all")
        model.set_language(cfg.benchmark.get("language"))

    for ds in cfg.bench.datasets:
        c = ds_cfg(cfg, ds)
        out_root = c.output.root
        ovl_dir = os.path.join(out_root, "overlaps")

        # overlap events on the raw diarization labels (saved once per dataset)
        raw = rttm_rows(c.data.rttm_dir)
        ev_raw = {f: find_events(r)[1] for f, r in raw.items()}
        save_events(os.path.join(ovl_dir, "events_rttm.jsonl"), ev_raw)
        save_overlap_rttm(os.path.join(ovl_dir, "rttm"), ev_raw)
        n_ev = sum(len(v) for v in ev_raw.values())
        log.info("[%s] %d head/tail overlaps in rttm-%s -> %s", ds, n_ev, cfg.bench.diar, ovl_dir)

        if model is not None:
            name = cfg.asr.name
            a1_dir = c.output.stm_dir
            transcribe_set(model, c.data.audio_dir, c.data.rttm_dir, a1_dir, c.segment, c.data.sample_rate,
                           c.data.audio_ext, None, c.output.overwrite, c.output.channel, c.output.write_empty,
                           tag=f"[{ds}|{name}]")
            # overlap methods on the decoded segments
            per_method, ev_dec, decisions = defaultdict(list), {}, {}
            for fid, rows in rows_by_file(a1_dir).items():
                srt, ev = find_events(rows)
                outs, dec = apply_methods(srt, ev, match)
                ev_dec[fid], decisions[fid] = ev, dec
                for aid, meth in cfg.bench.methods.items():
                    per_method[aid] += outs["A1" if meth == "keep" else "A2" if meth == "drop_segment" else "A3"]
            save_events(os.path.join(ovl_dir, f"decisions__{name}.jsonl"), ev_dec, decisions)
            n_dup = sum(d["is_dup"] for v in decisions.values() for d in v)
            log.info("[%s|%s] %d overlaps on decoded segments, %d with duplicated content",
                     ds, name, sum(len(v) for v in ev_dec.values()), n_dup)
            ref_stm = os.path.join(out_root, "ref.stm")
            stm_dir_to_ref_stm(c.benchmark.ref_stm_dir, ref_stm)
            ref_rows = read_stm(ref_stm)
            sc = {}
            regions = overlap_regions(ev_dec, cfg.bench.get("overlap_pad", 0.0))
            ref_ov = in_regions(ref_rows, regions)
            for aid, rows in per_method.items():
                d = os.path.join(out_root, "stm", name, aid)
                os.makedirs(d, exist_ok=True)
                for fid in {r["file"] for r in rows} | set(decisions):
                    write_stm([r for r in rows if r["file"] == fid], os.path.join(d, fid + ".stm"))
                sc[aid] = {"all": score(ref_rows, rows, norm),
                           "overlap": score(ref_ov, in_regions(rows, regions), norm)}
                for scope in ("all", "overlap"):
                    if sc[aid][scope]:
                        log.info("[%s|%s|%s|%s] cpWER %.2f | WER %.2f", ds, name, aid, scope,
                                 sc[aid][scope]["cpWER"]["WER"], sc[aid][scope]["WER"]["WER"])
            sc["_meta"] = dict(n_overlaps=sum(len(v) for v in ev_dec.values()), n_duplicated=n_dup)
            os.makedirs(os.path.join(out_root, "scores"), exist_ok=True)
            json.dump(sc, open(os.path.join(out_root, "scores", f"{name}.json"), "w"), indent=2)
        report(cfg, ds, out_root)


if __name__ == "__main__":
    main()
