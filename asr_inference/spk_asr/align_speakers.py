#!/usr/bin/env python3
"""Rename the speakers of several hypotheses to the matching speakers of a reference, for visualization.

Each system names speakers differently (ref "Thuan", system A "spk02", system B "speaker_3"). This script maps
every hypothesis speaker to a reference speaker so the same person carries the same name in every track.
Times and text are not changed.

Matching: one-to-one, maximising overlapped speech time (Hungarian assignment, 10 ms frames; the same
mapping DER scoring uses). A hypothesis speaker with no reference counterpart (system found more speakers,
or zero overlap) keeps its own label with a "*" suffix, e.g. "spk05*".

Formats (by extension, can be mixed; reference can be ground truth or any hypothesis):
  .stm            <file> <chan> <speaker> <start> <end> [<label>] <text>
  .rttm           SPEAKER <file> <chan> <start> <dur> <NA> <NA> <speaker> <NA> <NA>
  .txt / .lab     Audacity labels: <start>\t<end>\t<speaker>: <text>   (or just <speaker>)

Outputs in --out_dir:
  <name>.<ext>    relabeled copy of each hypothesis, same format as its input (format kept line by line)
  <name>.txt      Audacity label track for each hypothesis and for the reference (import all into one project)
  mapping.tsv     hyp, hyp_speaker -> ref_speaker, overlap seconds, talk times

Examples:
  python align_speakers.py --ref gt/meeting1.rttm \
      --hyp out/dover/meeting1.stm out/nemotron/meeting1.txt diar/meeting1_redimnet2.rttm \
      --names dover nemotron redimnet2 --out_dir aligned/meeting1
  python align_speakers.py --ref ref.stm --file_id meeting1 --hyp hyp_all.stm --out_dir aligned

Directory mode (one folder per system, files shared by name: ref/m1.rttm, out/dover/m1.stm, ...):
  python align_speakers.py --ref_dir gt_rttm --hyp_dirs out/dover out/nemotron diar/redimnet2 \
      --names dover nemotron redimnet2 --out_dir aligned
  -> aligned/<recording>/{ref.txt, dover.stm, dover.txt, ..., mapping.tsv} and aligned/mapping.tsv (all)
  A folder holding several files of one recording (transcribe.py writes m1.stm AND m1.txt) is read in
  --ext priority order (default .stm .rttm .txt .lab).
"""
import argparse
import os
import sys
from collections import OrderedDict

import numpy as np

FRAME = 0.01
FLAG = "*"


# --------------------------------------------------------------------------- reading
class Seg:
    __slots__ = ("start", "end", "spk", "text", "fid", "line")

    def __init__(self, start, end, spk, text="", fid=None, line=None):
        self.start, self.end, self.spk, self.text, self.fid, self.line = start, end, spk, text, fid, line


def fmt_of(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".stm":
        return "stm"
    if ext == ".rttm":
        return "rttm"
    if ext in (".txt", ".lab", ".label"):
        return "label"
    raise ValueError(f"{path}: unknown format (use .stm, .rttm, or .txt/.lab for Audacity labels)")


def read_any(path):
    """Returns (format, list of lines, list of Seg with .line = index into lines)."""
    fmt = fmt_of(path)
    with open(path, encoding="utf-8-sig") as f:
        lines = f.read().split("\n")
    segs = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        if fmt == "stm":
            if line.startswith(";;"):
                continue
            p = line.split(maxsplit=5)
            if len(p) < 5:
                continue
            segs.append(Seg(float(p[3]), float(p[4]), p[2], p[5] if len(p) > 5 else "", p[0], i))
        elif fmt == "rttm":
            p = line.split()
            if len(p) < 8 or p[0] != "SPEAKER":
                continue
            s = float(p[3])
            segs.append(Seg(s, s + float(p[4]), p[7], "", p[1], i))
        else:
            if line.startswith("\\"):  # Audacity spectral-selection line
                continue
            p = line.split("\t", 2)
            if len(p) < 3:
                continue
            spk, _, text = p[2].partition(":")
            segs.append(Seg(float(p[0]), float(p[1]), spk.strip(), text.strip(), None, i))
    return fmt, lines, segs


def select_file(path, segs, file_id):
    """STM/RTTM can hold several recordings: keep one."""
    ids = list(OrderedDict.fromkeys(s.fid for s in segs if s.fid is not None))
    if len(ids) <= 1:
        return segs
    if not file_id:
        sys.exit(f"{path} holds {len(ids)} recordings ({', '.join(ids[:5])}...); choose one with --file_id")
    if file_id not in ids:
        sys.exit(f"{path}: --file_id {file_id} not found (has {', '.join(ids[:5])}...)")
    return [s for s in segs if s.fid == file_id]


# --------------------------------------------------------------------------- matching
def activity(segs, n_frames):
    """speaker -> boolean frame activity (overlapping segments of one speaker counted once)."""
    act = OrderedDict()
    for s in sorted(segs, key=lambda x: x.start):
        a = act.setdefault(s.spk, np.zeros(n_frames, bool))
        a[int(round(s.start / FRAME)):int(round(s.end / FRAME))] = True
    return act


def match(ref_segs, hyp_segs):
    """Returns (mapping hyp_spk -> ref_spk or None, rows for the table)."""
    from scipy.optimize import linear_sum_assignment
    end = max([s.end for s in ref_segs + hyp_segs] + [0.0])
    n = int(np.ceil(end / FRAME)) + 1
    R, H = activity(ref_segs, n), activity(hyp_segs, n)
    rk, hk = list(R), list(H)
    if not rk or not hk:
        return {h: None for h in hk}, []
    ov = np.array([[np.count_nonzero(R[r] & H[h]) for h in hk] for r in rk], dtype=np.int64)
    ri, hi = linear_sum_assignment(-ov)
    mapping = {h: None for h in hk}
    for i, j in zip(ri, hi):
        if ov[i, j] > 0:
            mapping[hk[j]] = rk[i]
    talk_r = {r: R[r].sum() * FRAME for r in rk}
    rows = []
    for j, h in enumerate(hk):
        r = mapping[h]
        o = ov[rk.index(r), j] * FRAME if r else 0.0
        best = rk[int(ov[:, j].argmax())]  # most-overlapping ref speaker, to explain unmatched ones
        rows.append(dict(hyp_speaker=h, ref_speaker=r or "-", new_label=r or h + FLAG,
                         overlap_s=round(o, 2), hyp_talk_s=round(H[h].sum() * FRAME, 2),
                         ref_talk_s=round(talk_r[r], 2) if r else "",
                         most_overlap_with=best if ov[:, j].max() > 0 else "-",
                         most_overlap_s=round(ov[:, j].max() * FRAME, 2)))
    return mapping, rows


# --------------------------------------------------------------------------- writing
def relabel_lines(fmt, lines, segs, new_name):
    out = list(lines)
    for s in segs:
        line = lines[s.line]
        if fmt == "stm":
            p = line.split(maxsplit=5)
            p[2] = new_name(s.spk)
            out[s.line] = " ".join(p)
        elif fmt == "rttm":
            p = line.split()
            p[7] = new_name(s.spk)
            out[s.line] = " ".join(p)
        else:
            p = line.split("\t", 2)
            label = new_name(s.spk) + (": " + s.text if s.text else "")
            out[s.line] = f"{p[0]}\t{p[1]}\t{label}"
    return out


def write_label_track(path, segs, new_name):
    with open(path, "w", encoding="utf-8") as f:
        for s in sorted(segs, key=lambda x: (x.start, x.end)):
            text = " ".join(s.text.split())
            f.write(f"{s.start:.3f}\t{s.end:.3f}\t{new_name(s.spk)}" + (f": {text}" if text else "") + "\n")


def unique_names(paths, given, what="hypotheses"):
    """Default name = file stem / directory name; add the parent folder when two are equal."""
    if given:
        if len(given) != len(paths):
            sys.exit(f"--names has {len(given)} names for {len(paths)} {what}")
        names = list(given)
    else:
        base = lambda p: os.path.splitext(os.path.basename(os.path.normpath(p)))[0]
        names = [base(p) for p in paths]
        if len(set(names)) < len(names):  # e.g. sysA/m1.stm + sysB/m1.stm, or dover/stm + nemo/stm
            names = [f"{os.path.basename(os.path.dirname(os.path.abspath(os.path.normpath(p))))}_{n}"
                     for p, n in zip(paths, names)]
    if len(set(names)) < len(names):
        sys.exit(f"{what} names are not unique: {names}; set --names")
    return names


def find_by_stem(d, stem, exts):
    """File <d>/<stem><ext> for the first ext in priority order, or None."""
    for e in exts:
        p = os.path.join(d, stem + e)
        if os.path.isfile(p):
            return p
    return None


def align_one(ref_path, hyp_paths, names, ref_name, file_id, out_dir, quiet=False):
    """Align the hypotheses of ONE recording to its reference. Returns mapping-table rows."""
    say = (lambda *x: None) if quiet else print
    os.makedirs(out_dir, exist_ok=True)
    _, _, ref = read_any(ref_path)
    ref = select_file(ref_path, ref, file_id)
    if not ref:
        print(f"[skip] {ref_path}: no segments", file=sys.stderr)
        return []
    write_label_track(os.path.join(out_dir, ref_name + ".txt"), ref, lambda s: s)
    ref_spk = list(OrderedDict.fromkeys(s.spk for s in sorted(ref, key=lambda x: x.start)))
    say(f"reference {ref_path}: {len(ref)} segments, {len(ref_spk)} speakers ({', '.join(ref_spk)})")

    table = []
    for path, name in zip(hyp_paths, names):
        fmt, lines, all_segs = read_any(path)
        segs = select_file(path, all_segs, file_id)
        mapping, rows = match(ref, segs)
        new_name = lambda s, m=mapping: m.get(s) or s + FLAG
        label_out = os.path.join(out_dir, name + ".txt")
        if fmt != "label":  # relabeled copy in the input format (an Audacity input is only the label track)
            # keep comments and the chosen recording; drop other recordings and blank lines
            drop = {s.line for s in all_segs} - {s.line for s in segs}
            rel = relabel_lines(fmt, lines, segs, new_name)
            with open(os.path.join(out_dir, name + os.path.splitext(path)[1]), "w", encoding="utf-8") as f:
                f.write("".join(l + "\n" for i, l in enumerate(rel) if i not in drop and l.strip()))
        write_label_track(label_out, segs, new_name)
        n_un = sum(1 for v in mapping.values() if v is None)
        say(f"{name} ({path}): {len(segs)} segments, {len(mapping)} speakers -> {len(mapping) - n_un} matched, "
            f"{n_un} unmatched{' (' + ', '.join(h + FLAG for h, v in mapping.items() if v is None) + ')' if n_un else ''}")
        for r in rows:
            say(f"    {r['hyp_speaker']:>14} -> {r['new_label']:<14} overlap {r['overlap_s']:8.2f}s "
                f"/ talk {r['hyp_talk_s']:8.2f}s" + ("" if r["ref_speaker"] != "-" else
                                                     f"   (mostly overlaps {r['most_overlap_with']}: {r['most_overlap_s']}s)"))
        unused = [r for r in ref_spk if r not in mapping.values()]
        if unused:
            say(f"    reference speakers with no match: {', '.join(unused)}")
        table += [dict(hyp=name, **r) for r in rows]
    write_table(os.path.join(out_dir, "mapping.tsv"), table)
    return table


COLS = ["hyp", "hyp_speaker", "ref_speaker", "new_label", "overlap_s", "hyp_talk_s", "ref_talk_s",
        "most_overlap_with", "most_overlap_s"]


def write_table(path, rows, cols=COLS):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("single recording")
    g.add_argument("--ref", help="reference file (.stm / .rttm / Audacity .txt)")
    g.add_argument("--hyp", nargs="+", help="hypothesis files (.stm / .rttm / Audacity .txt, mixed)")
    g.add_argument("--file_id", help="recording to use when an STM/RTTM holds several")
    d = ap.add_argument_group("directories (one folder per system, files paired by name)")
    d.add_argument("--ref_dir", help="reference folder: <ref_dir>/<recording>.<ext>")
    d.add_argument("--hyp_dirs", nargs="+", help="one folder per system: <dir>/<recording>.<ext>")
    d.add_argument("--files", nargs="+", help="only these recordings (default: every recording in --ref_dir)")
    d.add_argument("--ext", nargs="+", default=[".stm", ".rttm", ".txt", ".lab"],
                   help="extensions to look for, in priority order when a folder has several files of one "
                        "recording (default: .stm .rttm .txt .lab)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--names", nargs="+", help="name per hypothesis/system (default: file or folder name)")
    ap.add_argument("--ref_name", default="ref", help="name of the reference label track (default ref)")
    a = ap.parse_args()

    single, dirs = bool(a.ref or a.hyp), bool(a.ref_dir or a.hyp_dirs)
    if single == dirs:
        ap.error("give either --ref + --hyp (single recording) or --ref_dir + --hyp_dirs (directories)")
    if single and not (a.ref and a.hyp):
        ap.error("single-recording mode needs --ref and --hyp")
    if dirs and not (a.ref_dir and a.hyp_dirs):
        ap.error("directory mode needs --ref_dir and --hyp_dirs")
    exts = [e if e.startswith(".") else "." + e for e in a.ext]
    for e in exts:
        fmt_of("x" + e)  # unknown extension -> error now

    if single:
        for p in [a.ref] + a.hyp:
            if not os.path.isfile(p):
                sys.exit(f"not found: {p}")
        names = unique_names(a.hyp, a.names)
        if a.ref_name in names:
            sys.exit(f"--ref_name {a.ref_name!r} clashes with a hypothesis name")
        align_one(a.ref, a.hyp, names, a.ref_name, a.file_id, a.out_dir)
        print(f"-> {os.path.abspath(a.out_dir)}: {a.ref_name}.txt, {', '.join(n + '.*' for n in names)}, mapping.tsv")
        return

    for p in [a.ref_dir] + a.hyp_dirs:
        if not os.path.isdir(p):
            sys.exit(f"not a directory: {p}")
    names = unique_names(a.hyp_dirs, a.names, "system")
    if a.ref_name in names:
        sys.exit(f"--ref_name {a.ref_name!r} clashes with a system name")
    recs = sorted({os.path.splitext(f)[0] for f in os.listdir(a.ref_dir)
                   if os.path.splitext(f)[1].lower() in exts and os.path.isfile(os.path.join(a.ref_dir, f))})
    if a.files:
        missing = sorted(set(a.files) - set(recs))
        if missing:
            print(f"[warn] not in --ref_dir: {', '.join(missing)}", file=sys.stderr)
        recs = [r for r in recs if r in set(a.files)]
    if not recs:
        sys.exit(f"no reference file ({'/'.join(exts)}) in {a.ref_dir}")

    total, done = [], 0
    for rec in recs:
        ref_path = find_by_stem(a.ref_dir, rec, exts)
        found = [(find_by_stem(dd, rec, exts), n) for dd, n in zip(a.hyp_dirs, names)]
        absent = [n for p, n in found if p is None]
        found = [(p, n) for p, n in found if p]
        if absent:
            print(f"[warn] {rec}: no file in system(s) {', '.join(absent)}", file=sys.stderr)
        if not found:
            print(f"[skip] {rec}: no hypothesis found", file=sys.stderr)
            continue
        print(f"\n=== {rec}")
        rows = align_one(ref_path, [p for p, _ in found], [n for _, n in found], a.ref_name, rec,
                         os.path.join(a.out_dir, rec))
        total += [dict(recording=rec, **r) for r in rows]
        done += 1
    write_table(os.path.join(a.out_dir, "mapping.tsv"), total, ["recording"] + COLS)
    print(f"\n-> {os.path.abspath(a.out_dir)}: {done}/{len(recs)} recordings, one folder each "
          f"({a.ref_name}.txt, {', '.join(n + '.*' for n in names)}, mapping.tsv) + mapping.tsv for all")


if __name__ == "__main__":
    main()
