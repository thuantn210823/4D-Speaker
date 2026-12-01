#!/usr/bin/env python
"""Combine the RTTM outputs of several diarization systems with DOVER-Lap.

DOVER-Lap (Raj et al., SLT 2021) maps the speaker labels of all systems to a common label space and then
votes per region, so it can produce overlapping speech in the output. The implementation is copied from
https://github.com/desh2608/dover-lap into speakerlab/dover_lap (MIT license).

Each --hyps entry is ONE system, given as:
  * a single .rttm file (one or more recordings),
  * a directory of .rttm files (searched recursively), or
  * a list file (.list/.txt/.scp/.lst) with one .rttm path per line.

Recordings are matched across systems by URI: RTTM column 2 (default), or the RTTM file name without the
extension with --uri_from filename (use this if a system wrote a placeholder id such as "default").

Output (--out):
  * a path ending in .rttm  -> one RTTM with all recordings;
  * anything else           -> a directory with one <uri>.rttm per recording.

Examples
  # one recording, three systems
  python speakerlab/bin/dover_lap_fusion.py --hyps sysA/a.rttm sysB/a.rttm sysC/a.rttm --out fused/a.rttm

  # directories of recordings, three systems, one RTTM per recording
  python speakerlab/bin/dover_lap_fusion.py --hyps out_spectral/ out_vbx/ out_ahc/ --out out_fused/
"""

import argparse
import glob
import os
import random
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 3D-Speaker/
from speakerlab.dover_lap.libs.rttm import write_rttm
from speakerlab.dover_lap.libs.turn import Turn, merge_turns, trim_turns
from speakerlab.dover_lap.libs.uem import load_uem
from speakerlab.dover_lap.src.doverlap import DOVERLap

LIST_EXTS = ('.list', '.txt', '.scp', '.lst')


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


def load_system(path, uri_from):
    """Return {uri: [Turn, ...]} for one system."""
    out = OrderedDict()
    for rttm in collect_rttm_files(path):
        file_uri = os.path.splitext(os.path.basename(rttm))[0]
        if uri_from == 'filename':
            out.setdefault(file_uri, [])
        with open(rttm) as f:
            for lineno, line in enumerate(f, 1):
                parts = line.split()
                if not parts or parts[0] != 'SPEAKER':
                    continue
                if len(parts) < 8:
                    sys.exit("[ERROR] %s:%d: malformed RTTM line" % (rttm, lineno))
                onset, dur = float(parts[3]), float(parts[4])
                if dur <= 0:
                    continue
                uri = file_uri if uri_from == 'filename' else parts[1]
                out.setdefault(uri, []).append(
                    Turn(max(onset, 0.0), dur=dur, speaker_id=parts[7], file_id=uri))
    return out


def combine_recording(turns_list, weights, uri, args):
    """turns_list: one list of turns per system (systems that have this recording)."""
    order = list(range(len(turns_list)))
    random.shuffle(order)  # as upstream: randomise the system order (ties); weights follow the systems
    turns_list = [turns_list[i] for i in order]
    kwargs = dict(
        label_mapping=args.label_mapping,
        second_maximal=args.second_maximal,
        voting_method='average',
        weight_type=args.weight_type,
        dover_weight=args.dover_weight,
        gaussian_filter_std=args.gaussian_filter_std,
    )
    if args.weight_type == 'custom':
        # Voting counts speakers per region as round(sum of weights), so weights must sum to 1.
        # Normalise here (also when a recording is missing from some systems).
        w = np.array([weights[i] for i in order], dtype=float)
        kwargs['custom_weight'] = list(w / w.sum())
    return DOVERLap.combine_turns_list(turns_list, uri, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hyps', nargs='+', required=True,
                        help='one entry per system: RTTM file, directory of RTTMs, or list file')
    parser.add_argument('--out', required=True, help='output .rttm file, or output directory')
    parser.add_argument('--uri_from', choices=['rttm', 'filename'], default='rttm',
                        help='recording id from RTTM column 2 (default) or from the RTTM file name')
    parser.add_argument('--uem', default=None, help='optional UEM file; turns are trimmed to it')
    parser.add_argument('--label_mapping', choices=['greedy', 'hungarian'], default='greedy',
                        help='label mapping (default greedy). With exactly 2 systems DOVER-Lap uses '
                             'hungarian, which needs `pip install spy-der`; without it greedy is used')
    parser.add_argument('--second_maximal', action='store_true',
                        help='run a second maximal-matching pass in greedy mapping')
    parser.add_argument('--weight_type', choices=['rank', 'custom', 'norm'], default='rank',
                        help='system weights: rank (default), custom (--custom_weight) or norm')
    parser.add_argument('--dover_weight', type=float, default=0.1, help='DOVER rank weighting factor (default 0.1)')
    parser.add_argument('--custom_weight', type=float, nargs='+', default=None,
                        help='one weight per --hyps entry, same order (with --weight_type custom)')
    parser.add_argument('--gaussian_filter_std', type=float, default=0.5,
                        help='std of the Gaussian smoothing before voting (default 0.5; ~0.1 for fast '
                             'turn-taking; 0.01 = almost none)')
    parser.add_argument('--channel', type=int, default=1, help='channel id written in the output RTTM')
    parser.add_argument('--random_seed', type=int, default=0)
    args = parser.parse_args()

    if len(args.hyps) < 2:
        sys.exit("[ERROR] give at least 2 systems in --hyps")
    if args.weight_type == 'custom':
        if not args.custom_weight or len(args.custom_weight) != len(args.hyps):
            sys.exit("[ERROR] --weight_type custom needs one --custom_weight per --hyps entry")
        if any(w <= 0 for w in args.custom_weight):
            sys.exit("[ERROR] --custom_weight values must be > 0")
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    systems = [load_system(h, args.uri_from) for h in args.hyps]

    # one recording per system but different ids (e.g. "default" vs "meeting"): treat as the same recording
    if all(len(s) == 1 for s in systems) and len({next(iter(s)) for s in systems}) > 1:
        ids = [next(iter(s)) for s in systems]
        real = [i for i in ids if i != 'default'] or ids
        uri = max(real, key=real.count)  # most common id, ignoring the "default" placeholder
        print("[WARN] each system has one recording but the ids differ (%s); fusing them as '%s'."
              % (', '.join(next(iter(s)) for s in systems), uri), file=sys.stderr)
        systems = [OrderedDict([(uri, [Turn(t.onset, t.offset, speaker_id=t.speaker_id, file_id=uri)
                                       for t in next(iter(s.values()))])]) for s in systems]

    uem = load_uem(args.uem) if args.uem else None
    all_uris = sorted(set().union(*[s.keys() for s in systems]))

    fused = OrderedDict()
    for uri in all_uris:
        turns_list, weights, names = [], [], []
        for k, s in enumerate(systems):
            turns = s.get(uri)
            if not turns:
                continue
            if uem is not None:
                turns = trim_turns(turns, uem)
            turns = merge_turns(turns)
            if turns:
                turns_list.append(turns)
                weights.append(args.custom_weight[k] if args.custom_weight else None)
                names.append(args.hyps[k])
        if not turns_list:
            print("[WARN] %s: no speech in any system, skipped" % uri, file=sys.stderr)
            continue
        if len(turns_list) < len(systems):
            print("[WARN] %s: only in %d of %d systems" % (uri, len(turns_list), len(systems)), file=sys.stderr)
        if len(turns_list) == 1:
            fused[uri] = turns_list[0]  # nothing to combine
            continue
        print("Combining %s (%d systems)" % (uri, len(turns_list)), file=sys.stderr)
        fused[uri] = combine_recording(turns_list, weights, uri, args)

    if args.out.endswith('.rttm'):
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        write_rttm(args.out, [t for turns in fused.values() for t in turns], channel=args.channel)
        print("Wrote %d recording(s) to %s" % (len(fused), args.out))
    else:
        os.makedirs(args.out, exist_ok=True)
        for uri, turns in fused.items():
            write_rttm(os.path.join(args.out, uri + '.rttm'), turns, channel=args.channel)
        print("Wrote %d RTTM file(s) to %s" % (len(fused), args.out))


if __name__ == '__main__':
    main()
