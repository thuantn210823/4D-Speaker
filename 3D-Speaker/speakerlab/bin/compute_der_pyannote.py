#!/usr/bin/env python
"""Diarization error rate with pyannote.metrics, reported with its components:
DER = MS (missed detection) + FA (false alarm) + SC (speaker confusion), all as % of reference speech.

--ref and --hyp each accept a single .rttm file, a directory of .rttm files (searched recursively),
or a list file (.list/.txt/.scp/.lst) with one .rttm path per line.

Recordings are matched by URI: the file id in RTTM column 2 (default), or the RTTM file name without
extension with --uri_from filename (useful if hypotheses were written with a placeholder id like "default").

Examples
    python speakerlab/bin/compute_der_pyannote.py --ref ref/a.rttm --hyp out/a.rttm
    python speakerlab/bin/compute_der_pyannote.py --ref ref_dir/ --hyp out/ --collar 0.25
    python speakerlab/bin/compute_der_pyannote.py --ref ref_dir/ --hyp out/ --uri_from filename \
        --skip_overlap --csv der.csv
"""

import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

LIST_EXTS = ('.list', '.txt', '.scp', '.lst')
COMPONENTS = ('missed detection', 'false alarm', 'confusion')


def collect_rttm_files(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '**', '*.rttm'), recursive=True))
    elif os.path.isfile(path) and path.lower().endswith(LIST_EXTS):
        with open(path) as f:
            files = [line.strip() for line in f if line.strip()]
    elif os.path.isfile(path):
        files = [path]
    else:
        sys.exit("[ERROR] not found: %s" % path)
    if not files:
        sys.exit("[ERROR] no .rttm files in: %s" % path)
    return files


def load_rttms(path, uri_from):
    """Return {uri: Annotation}."""
    annotations = {}
    for rttm in collect_rttm_files(path):
        file_uri = os.path.splitext(os.path.basename(rttm))[0]
        if uri_from == 'filename':
            annotations.setdefault(file_uri, Annotation(uri=file_uri))  # empty file = no speech
        with open(rttm) as f:
            for lineno, line in enumerate(f, 1):
                parts = line.split()
                if not parts or parts[0] != 'SPEAKER':
                    continue
                if len(parts) < 8:
                    sys.exit("[ERROR] %s:%d: malformed RTTM line" % (rttm, lineno))
                uri = file_uri if uri_from == 'filename' else parts[1]
                start, dur, spk = float(parts[3]), float(parts[4]), parts[7]
                if dur <= 0:
                    continue
                ann = annotations.setdefault(uri, Annotation(uri=uri))
                seg = Segment(start, start + dur)
                ann[seg, ann.new_track(seg)] = spk
    return annotations


def load_uem(path):
    """UEM lines: <uri> <channel> <start> <end>. Return {uri: Timeline}."""
    uems = defaultdict(list)
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                uems[parts[0]].append(Segment(float(parts[2]), float(parts[3])))
    return {uri: Timeline(segs, uri=uri) for uri, segs in uems.items()}


def default_uem(ref, hyp, uri):
    """Union of the reference and hypothesis extents (pyannote's own default, without its warning)."""
    segs = [a.get_timeline().extent() for a in (ref, hyp) if len(a)]
    if not segs:
        return None
    return Timeline([Segment(min(s.start for s in segs), max(s.end for s in segs))], uri=uri)


def pct(x, total):
    return 100.0 * x / total if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ref', required=True, help='reference RTTM file, directory or list')
    parser.add_argument('--hyp', required=True, help='hypothesis RTTM file, directory or list')
    parser.add_argument('--collar', type=float, default=0.0,
                        help='forgiveness collar in seconds, total width around each reference boundary (default 0)')
    parser.add_argument('--skip_overlap', action='store_true', help='do not score overlapping speech regions')
    parser.add_argument('--uri_from', choices=['rttm', 'filename'], default='rttm',
                        help='recording id from RTTM column 2 (default) or from the RTTM file name')
    parser.add_argument('--uem', default=None, help='optional UEM file restricting the scored regions')
    parser.add_argument('--csv', default=None, help='optional path to save the per-file results as CSV')
    args = parser.parse_args()

    refs = load_rttms(args.ref, args.uri_from)
    hyps = load_rttms(args.hyp, args.uri_from)

    # one recording on each side but different ids (e.g. hypothesis written as "default"): pair them
    if len(refs) == 1 and len(hyps) == 1 and set(refs) != set(hyps):
        (ref_uri,), (hyp_uri,) = refs.keys(), hyps.keys()
        print("[WARN] single recordings with different ids ('%s' vs '%s'); scoring them together." % (ref_uri, hyp_uri))
        hyp = hyps.pop(hyp_uri)
        renamed = Annotation(uri=ref_uri)
        for seg, track, label in hyp.itertracks(yield_label=True):
            renamed[seg, track] = label
        hyps[ref_uri] = renamed

    missing = sorted(set(refs) - set(hyps))
    extra = sorted(set(hyps) - set(refs))
    if missing:
        print("[WARN] %d reference recording(s) without hypothesis (scored as all missed): %s"
              % (len(missing), ', '.join(missing[:10]) + (' ...' if len(missing) > 10 else '')))
    if extra:
        print("[WARN] %d hypothesis recording(s) without reference (ignored): %s"
              % (len(extra), ', '.join(extra[:10]) + (' ...' if len(extra) > 10 else '')))

    uems = load_uem(args.uem) if args.uem else {}
    metric = DiarizationErrorRate(collar=args.collar, skip_overlap=args.skip_overlap)

    rows = []
    sums = defaultdict(float)
    for uri in sorted(refs):
        ref = refs[uri]
        hyp = hyps.get(uri, Annotation(uri=uri))
        uem = uems.get(uri) or default_uem(ref, hyp, uri)
        if uem is None:
            print("[WARN] %s: empty reference and hypothesis, skipped" % uri)
            continue
        d = metric(ref, hyp, uem=uem, detailed=True)
        total = d['total']
        for k in ('total',) + COMPONENTS:
            sums[k] += d[k]
        rows.append({
            'uri': uri,
            'ref_speech_s': total,
            'MS%': pct(d['missed detection'], total),
            'FA%': pct(d['false alarm'], total),
            'SC%': pct(d['confusion'], total),
            'DER%': pct(d['missed detection'] + d['false alarm'] + d['confusion'], total),
        })

    head = "%-40s %10s %8s %8s %8s %8s" % ('File', 'Speech(s)', 'MS%', 'FA%', 'SC%', 'DER%')
    print(head)
    print('-' * len(head))
    for r in rows:
        print("%-40s %10.2f %8.2f %8.2f %8.2f %8.2f"
              % (r['uri'][:40], r['ref_speech_s'], r['MS%'], r['FA%'], r['SC%'], r['DER%']))
    print('-' * len(head))
    T = sums['total']
    overall = {
        'uri': 'OVERALL',
        'ref_speech_s': T,
        'MS%': pct(sums['missed detection'], T),
        'FA%': pct(sums['false alarm'], T),
        'SC%': pct(sums['confusion'], T),
        'DER%': pct(sums['missed detection'] + sums['false alarm'] + sums['confusion'], T),
    }
    print("%-40s %10.2f %8.2f %8.2f %8.2f %8.2f"
          % ('OVERALL', T, overall['MS%'], overall['FA%'], overall['SC%'], overall['DER%']))
    print("\ncollar=%.2fs  skip_overlap=%s  files=%d  (overall = time-weighted over all files; "
          "pyannote abs(metric) = %.2f%%)" % (args.collar, args.skip_overlap, len(rows), 100 * abs(metric)))

    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(overall))
            w.writeheader()
            w.writerows(rows + [overall])
        print("Saved to %s" % args.csv)


if __name__ == '__main__':
    main()
