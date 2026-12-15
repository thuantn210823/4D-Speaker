#!/usr/bin/env python
"""Fragmentation statistics of diarization outputs (read-only), to compare systems / settings side by side.

Each positional argument is ONE system: an .rttm file, a directory of .rttm files (recursive), or a list
file (.list/.txt/.scp/.lst) with one .rttm path per line. Recordings are taken from RTTM column 2.

Columns (summed over the recordings of a system, or per recording with --per_file):
  segs        number of segments (after merging touching/overlapping segments of the same speaker)
  <0.2s ...   segments shorter than 0.2 / 0.3 / 0.5 s
  spk         speakers (max over recordings)
  speech_min  speech time (union of all speakers), minutes
  ovl_%       overlapped speech (>= 2 speakers) as % of speech
  chg/min     speaker changes per minute of speech (one dominant speaker per 10 ms frame)
  busy3s      3 s windows (step 0.5 s) with >= 3 different speakers - "2-3 speakers in 2-3 s" symptom
  busy3s_noov the same, but windows without any overlapped frame (pure fragmentation)

Examples
  python speakerlab/bin/rttm_stats.py out_orig/ out_beta/ fused_vote/ fused_trust/
  python speakerlab/bin/rttm_stats.py out_orig/m1.rttm out_beta/m1.rttm --per_file
"""
import argparse
import glob
import os
import sys
from collections import defaultdict

import numpy as np

LIST_EXTS = ('.list', '.txt', '.scp', '.lst')
RES = 0.01  # 10 ms frames


def rttm_files(path):
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, '**', '*.rttm'), recursive=True))
    if os.path.isfile(path) and path.lower().endswith(LIST_EXTS):
        return [ln.strip() for ln in open(path) if ln.strip()]
    if os.path.isfile(path):
        return [path]
    sys.exit("[ERROR] not found: %s" % path)


def load(path):
    """-> {recording: {speaker: [(start, end), ...]}}"""
    recs = defaultdict(lambda: defaultdict(list))
    for f in rttm_files(path):
        for line in open(f):
            p = line.split()
            if len(p) >= 8 and p[0] == 'SPEAKER' and float(p[4]) > 0:
                recs[p[1]][p[7]].append((float(p[3]), float(p[3]) + float(p[4])))
    return recs


def merge(ivs):
    out = []
    for s, e in sorted(ivs):
        if out and s <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def stats(spk_ivs, win=3.0, hop=0.5):
    spk_ivs = {k: merge(v) for k, v in spk_ivs.items()}
    segs = [e - s for v in spk_ivs.values() for s, e in v]
    end = max((e for v in spk_ivs.values() for _, e in v), default=0.0)
    n = int(np.ceil(end / RES)) + 1
    spks = sorted(spk_ivs)
    act = np.zeros((n, len(spks)), dtype=bool)
    for j, k in enumerate(spks):
        for s, e in spk_ivs[k]:
            act[int(round(s / RES)):int(round(e / RES)), j] = True
    nact = act.sum(1)
    speech = nact > 0
    ovl = nact >= 2
    # one speaker per speech frame (in overlap: the first active speaker, deterministic) -> count changes
    dom = np.where(speech, act.argmax(1), -1)[speech]
    changes = int((dom[1:] != dom[:-1]).sum()) if len(dom) > 1 else 0
    busy = busy_noov = 0
    w, h = int(round(win / RES)), int(round(hop / RES))
    for st in range(0, max(1, n - w + 1), h):
        blk = act[st:st + w]
        if (blk.any(0)).sum() >= 3:
            busy += 1
            if not ovl[st:st + w].any():
                busy_noov += 1
    sp_min = speech.sum() * RES / 60
    return dict(segs=len(segs), lt02=sum(d < 0.2 for d in segs), lt03=sum(d < 0.3 for d in segs),
                lt05=sum(d < 0.5 for d in segs), spk=len(spks), speech_min=sp_min, ovl_s=ovl.sum() * RES,
                speech_s=speech.sum() * RES, changes=changes, busy=busy, busy_noov=busy_noov)


def row(name, st):
    ovl = 100 * st['ovl_s'] / st['speech_s'] if st['speech_s'] else 0.0
    chg = st['changes'] / st['speech_min'] if st['speech_min'] else 0.0
    return [name, st['segs'], st['lt02'], st['lt03'], st['lt05'], st['spk'], "%.1f" % st['speech_min'],
            "%.1f" % ovl, "%.1f" % chg, st['busy'], st['busy_noov']]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('systems', nargs='+', help='one entry per system: RTTM file, directory or list file')
    ap.add_argument('--names', nargs='+', help='display names (default: the paths)')
    ap.add_argument('--per_file', action='store_true', help='one row per recording and system')
    ap.add_argument('--window', type=float, default=3.0, help='window length for busy3s (default 3 s)')
    a = ap.parse_args()
    names = a.names or a.systems
    if len(names) != len(a.systems):
        sys.exit("[ERROR] --names needs one name per system")

    head = ['system', 'segs', '<0.2s', '<0.3s', '<0.5s', 'spk', 'speech_min', 'ovl_%', 'chg/min',
            'busy%ds' % a.window, 'busy%ds_noov' % a.window]
    rows = []
    for name, path in zip(names, a.systems):
        recs = load(path)
        if not recs:
            print("[WARN] no SPEAKER lines in %s" % path, file=sys.stderr)
            continue
        per = {r: stats(v, a.window) for r, v in sorted(recs.items())}
        if a.per_file:
            rows += [row("%s | %s" % (name, r), st) for r, st in per.items()]
        else:
            tot = {k: sum(st[k] for st in per.values()) for k in next(iter(per.values()))}
            tot['spk'] = max(st['spk'] for st in per.values())
            rows.append(row("%s (%d rec)" % (name, len(per)), tot))
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    for r in [head] + rows:
        print("  ".join(str(x).ljust(w) if i == 0 else str(x).rjust(w) for i, (x, w) in enumerate(zip(r, widths))))


if __name__ == '__main__':
    main()
