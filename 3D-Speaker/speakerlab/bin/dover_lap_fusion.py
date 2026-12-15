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

  # BETA: after label mapping, in single-speaker regions where ALL systems name different speakers
  # (e.g. 0 / 1 / 2), follow nemotron's speaker (all other regions, incl. 2-vs-1: original vote); with --trust, output turns < 0.1 s are removed (--min_dur)
  python speakerlab/bin/dover_lap_fusion.py --hyps eres/ redimnet/ nemotron/ --names eres2netv2 redimnet2 nemotron \
      --weight_type custom --custom_weight 0.2 0.3 0.5 --trust nemotron --out fused/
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


def combine_recording(turns_list, weights, uri, args, trust_pos=None):
    """turns_list: one list of turns per system (systems that have this recording).
    trust_pos: BETA, position in turns_list of the trusted system (None = off)."""
    order = list(range(len(turns_list)))
    random.shuffle(order)  # as upstream: randomise the system order (ties); weights follow the systems
    turns_list = [turns_list[i] for i in order]
    stats = {}
    kwargs = dict(
        label_mapping=args.label_mapping,
        second_maximal=args.second_maximal,
        voting_method='average',
        weight_type=args.weight_type,
        dover_weight=args.dover_weight,
        gaussian_filter_std=args.gaussian_filter_std,
    )
    if trust_pos is not None:
        kwargs.update(trust_index=order.index(trust_pos), trust_min_dur=args.trust_min_dur, stats=stats)
    if args.weight_type == 'custom':
        # Voting counts speakers per region as round(sum of weights), so weights must sum to 1.
        # Normalise here (also when a recording is missing from some systems).
        w = np.array([weights[i] for i in order], dtype=float)
        kwargs['custom_weight'] = list(w / w.sum())
    turns = DOVERLap.combine_turns_list(turns_list, uri, **kwargs)
    if trust_pos is not None:
        print("  trust=%s: %d single-speaker region(s) (%.1f s) where all systems name different speakers "
              "(after label mapping) -> trusted speaker; %d region(s) left to the original vote%s"
              % (args.trust_name, stats.get('trust_regions', 0), stats.get('trust_dur', 0.0),
                 stats.get('vote_regions', 0),
                 ' (%d disagreement(s) shorter than --trust_min_dur)' % stats['short_regions']
                 if stats.get('short_regions') else ''), file=sys.stderr)
    return drop_short(turns, args.min_dur, uri)


def drop_short(turns, min_dur, uri):
    """Remove output turns shorter than min_dur seconds, then join turns of the same speaker separated by a
    gap shorter than min_dur (so removing a tiny piece does not leave a hole inside a turn). 0 = keep all."""
    if min_dur <= 0:
        return turns
    kept = [t for t in turns if t.offset - t.onset >= min_dur]
    removed = sum(t.offset - t.onset for t in turns) - sum(t.offset - t.onset for t in kept)
    out, n_join = [], 0
    for t in sorted(kept, key=lambda t: (t.file_id, str(t.speaker_id), t.onset)):
        p = out[-1] if out else None
        if p is not None and p.file_id == t.file_id and p.speaker_id == t.speaker_id \
                and t.onset - p.offset < min_dur:
            out[-1] = Turn(p.onset, max(p.offset, t.offset), speaker_id=p.speaker_id, file_id=p.file_id)
            n_join += 1
        else:
            out.append(t)
    if len(kept) < len(turns) or n_join:
        print("  min_dur=%.2fs: removed %d turn(s) (%.2f s), joined %d same-speaker gap(s)"
              % (min_dur, len(turns) - len(kept), removed, n_join), file=sys.stderr)
    return sorted(out, key=lambda t: (t.onset, t.offset))


def default_names(hyps):
    """Folder name for a directory, file name without extension for a file; the parent folder name
    instead when files share a name (sysA/m1.rttm, sysB/m1.rttm -> sysA, sysB)."""
    names = [os.path.basename(os.path.normpath(h)) if os.path.isdir(h)
             else os.path.splitext(os.path.basename(h))[0] for h in hyps]
    if len(set(names)) < len(names):
        names = [os.path.basename(os.path.dirname(os.path.abspath(h))) if not os.path.isdir(h) else n
                 for h, n in zip(hyps, names)]
    return names


def resolve_trust(trust, names):
    """--trust: 1-based index into --hyps, or a name from --names (default names = --hyps base names)."""
    if trust is None:
        return None
    if trust.isdigit():
        k = int(trust) - 1
        if not 0 <= k < len(names):
            sys.exit("[ERROR] --trust %s: give 1..%d" % (trust, len(names)))
        return k
    if trust in names:
        return names.index(trust)
    sys.exit("[ERROR] --trust %s: not a system name (%s) or index 1..%d" % (trust, ', '.join(names), len(names)))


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
    parser.add_argument('--names', nargs='+', default=None,
                        help='one name per --hyps entry, same order (default: base name of each entry); used by --trust')
    parser.add_argument('--trust', default=None,
                        help='BETA: system to trust (name or 1-based index). After label mapping, in regions where '
                             'every system has exactly one speaker and ALL name different speakers (e.g. 0/1/2), the '
                             'output is the trusted system\'s speaker; all other regions (incl. 2-vs-1) use the '
                             'original weighted vote. Independent of the weights. Default: off (original DOVER-Lap)')
    parser.add_argument('--trust_min_dur', type=float, default=0.0,
                        help='BETA: only regions at least this long (s) are decided by --trust (default 0 = all)')
    parser.add_argument('--min_dur', type=float, default=None,
                        help='remove output turns shorter than this (s), then join same-speaker turns separated by a '
                             'shorter gap. Default: 0.1 with --trust, otherwise 0 (keep all, as upstream)')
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
    names = args.names or default_names(args.hyps)
    if len(names) != len(args.hyps):
        sys.exit("[ERROR] --names needs one name per --hyps entry")
    if len(set(names)) != len(names) and args.trust and not args.trust.isdigit():
        sys.exit("[ERROR] system names are not unique (%s): pass --names" % ', '.join(names))
    trust_k = resolve_trust(args.trust, names)
    if args.min_dur is None:
        args.min_dur = 0.1 if trust_k is not None else 0.0
    if args.min_dur < 0:
        sys.exit("[ERROR] --min_dur must be >= 0")
    args.trust_name = names[trust_k] if trust_k is not None else None
    if trust_k is not None:
        print("[BETA] trust mode: %s decides single-speaker regions where all mapped speakers differ; "
              "other regions: vote; output turns < %.2f s removed" % (args.trust_name, args.min_dur),
              file=sys.stderr)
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
        turns_list, weights, sys_idx = [], [], []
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
                sys_idx.append(k)
        if not turns_list:
            print("[WARN] %s: no speech in any system, skipped" % uri, file=sys.stderr)
            continue
        if len(turns_list) < len(systems):
            print("[WARN] %s: only in %d of %d systems" % (uri, len(turns_list), len(systems)), file=sys.stderr)
        if len(turns_list) == 1:
            fused[uri] = drop_short(turns_list[0], args.min_dur, uri)  # nothing to combine
            continue
        print("Combining %s (%d systems)" % (uri, len(turns_list)), file=sys.stderr)
        trust_pos = None
        if trust_k is not None:
            if trust_k in sys_idx:
                trust_pos = sys_idx.index(trust_k)
            else:
                print("[WARN] %s: trusted system %s has no speech here; plain vote" % (uri, args.trust_name),
                      file=sys.stderr)
        fused[uri] = combine_recording(turns_list, weights, uri, args, trust_pos)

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
