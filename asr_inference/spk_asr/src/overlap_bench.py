"""Overlap events (head / tail) and the three overlap-handling methods A1/A2/A3.

Event: two segments X (starts first) and Y of DIFFERENT speakers with  X.start < Y.start < X.end < Y.end
  -> for Y it is a HEAD overlap (Y comes in while X is still finishing),
     for X it is a TAIL overlap (X is still talking when Y comes in).
Segments fully inside another speaker's segment ("contained") are ignored, as requested.

A1 keep          : STM unchanged.
A2 drop_segment  : if the overlap content is duplicated, drop the whole segment of the speaker who talks
                   less there (= the shorter of the two segments); the longer one is kept.
A3 drop_words    : if duplicated, delete only the duplicated words from the shorter segment; its time
                   boundaries stay unchanged.
"""
import copy
import json
import os
from typing import Dict, List

from .fuzzy import local_align
from .metrics import normalize


def _tokens(text):
    """raw whitespace tokens + their normalized form (tokens that normalize to nothing are kept but unmatched)."""
    raw = text.split()
    norm = [normalize(t, remove_tags=True) for t in raw]
    return raw, norm


def find_events(rows: List[Dict], eps=1e-6):
    """rows: STM-like dicts (file, speaker, start, end, text) of ONE file. Returns head/tail events."""
    rows = sorted(rows, key=lambda r: (r["start"], r["end"]))
    ev = []
    for i, x in enumerate(rows):
        for j in range(i + 1, len(rows)):
            y = rows[j]
            if y["start"] >= x["end"] - eps:
                break
            if x["speaker"] == y["speaker"]:
                continue
            if x["start"] < y["start"] - eps and y["end"] > x["end"] + eps:   # partial: X tail / Y head
                ev.append(dict(file=x["file"], first=i, second=j,
                               tail_spk=x["speaker"], tail_seg=[x["start"], x["end"]],
                               head_spk=y["speaker"], head_seg=[y["start"], y["end"]],
                               ov_start=round(y["start"], 3), ov_end=round(x["end"], 3),
                               ov_dur=round(x["end"] - y["start"], 3)))
            # equal starts or containment -> "contained", ignored
    return rows, ev


def check_duplicate(x, y, ov, cfg):
    """x = first (tail side), y = second (head side). Returns dict with is_dup and the matched spans."""
    rx, nx = _tokens(x["text"])
    ry, ny = _tokens(y["text"])
    ix = [k for k, t in enumerate(nx) if t]            # indices of real words
    iy = [k for k, t in enumerate(ny) if t]
    if not ix or not iy:
        return dict(is_dup=False, matched=0)
    kx = min(len(ix), max(1, round(len(ix) * ov / max(x["end"] - x["start"], 1e-6))) + cfg["slack_words"])
    ky = min(len(iy), max(1, round(len(iy) * ov / max(y["end"] - y["start"], 1e-6))) + cfg["slack_words"])
    tail_idx, head_idx = ix[-kx:], iy[:ky]
    tail = [nx[k] for k in tail_idx]
    head = [ny[k] for k in head_idx]
    matched, (xs, xe), (ys, ye) = local_align(tail, head, max_edit=cfg["max_edit"], min_len=cfg["min_len"])
    need = max(cfg["min_matched"], cfg["threshold"] * min(len(tail), len(head)))
    if cfg.get("extend_to_edge", True):
        # the duplicate sits at the END of the first segment and the START of the second; also remove the
        # words between the matched run and that edge (ASR noise such as lắm / năm)
        xe, ys = len(tail_idx), 0
    return dict(is_dup=matched >= need, matched=matched, tail_words=" ".join(tail), head_words=" ".join(head),
                x_span=tail_idx[xs:xe], y_span=head_idx[ys:ye])


def apply_methods(rows, events, cfg):
    """Returns {"A1": rows, "A2": rows, "A3": rows} and per-event decisions."""
    a2_drop, a3 = set(), {i: copy.deepcopy(r) for i, r in enumerate(rows)}
    decisions = []
    for e in events:
        x, y = rows[e["first"]], rows[e["second"]]
        d = check_duplicate(x, y, e["ov_dur"], cfg)
        dx, dy = x["end"] - x["start"], y["end"] - y["start"]
        shorter = e["first"] if dx < dy else e["second"]           # tie -> the later one is "shorter"
        d.update(event=e, shorter=("tail" if shorter == e["first"] else "head"))
        if d["is_dup"]:
            a2_drop.add(shorter)
            span = d["x_span"] if shorter == e["first"] else d["y_span"]
            toks = a3[shorter]["text"].split()
            a3[shorter]["text"] = " ".join(t for k, t in enumerate(toks) if k not in set(span))
        decisions.append({k: v for k, v in d.items() if k not in ("x_span", "y_span")})
    out = {"A1": [dict(r) for r in rows],
           "A2": [dict(r) for i, r in enumerate(rows) if i not in a2_drop],
           "A3": [a3[i] for i in range(len(rows))]}
    return out, decisions


def save_events(path, events_by_file, decisions_by_file=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for fid, evs in sorted(events_by_file.items()):
            for k, e in enumerate(evs):
                rec = {k2: v for k2, v in e.items() if k2 not in ("first", "second")}
                if decisions_by_file:
                    d = decisions_by_file[fid][k]
                    rec.update(is_dup=d["is_dup"], matched=d["matched"], shorter=d["shorter"],
                               tail_words=d.get("tail_words", ""), head_words=d.get("head_words", ""))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
