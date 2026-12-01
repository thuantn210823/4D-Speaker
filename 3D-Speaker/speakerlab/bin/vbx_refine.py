#!/usr/bin/env python
"""Refine a diarization result (RTTM) with VB-HMM (VBx).

The input RTTM (from any system: spectral, vbx, DOVER-Lap, ...) gives the speech regions and the initial
speaker labels. Speaker embeddings are extracted on short sliding windows inside the speech regions, and
VBx (Landini et al., 2022) re-estimates the speaker models and re-assigns every window, with an HMM that
penalises speaker changes (--loopP). VBx can drop speakers (--Fb) but never adds new ones. It assigns one
speaker per window; overlapped speech of the input is put back afterwards (--keep_overlap, default on).

Embedding / PLDA back-ends (--xvector):
  wespeaker_resnet34 (default)  WeSpeaker ResNet34 + PLDA of pyannote/speaker-diarization-community-1.
                                --emb_checkpoint <community-1 dir> --emb_subfolder embedding
                                --plda_dir <community-1 dir>/plda           (16 kHz; audio is resampled)
  but_resnet101                 BUT ResNet101 x-vectors + BUT PLDA (code in speakerlab/vbhmm, models from the
                                VBx repo). --model_dir .../ResNet101_16kHz or .../ResNet101_8kHz, or the parent
                                folder holding both (picked from the audio sample rate).

Inputs: --wav and --init_rttm each take a file, a directory (searched recursively) or a list file.
Recordings are matched by id: the wav file name without extension, and RTTM column 2
(or the RTTM file name with --uri_from filename).

Examples
  python speakerlab/bin/vbx_refine.py --wav a.wav --init_rttm sys/a.rttm --out refined/a.rttm \\
      --emb_checkpoint /models/community-1 --plda_dir /models/community-1/plda

  python speakerlab/bin/vbx_refine.py --wav wavs/ --init_rttm out_fused/ --out out_refined/ \\
      --xvector but_resnet101 --model_dir /path/VBHMM/VBx/models
"""

import argparse
import glob
import os
import sys
from collections import OrderedDict, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 3D-Speaker/

WAV_EXTS = ('.wav', '.flac')
LIST_EXTS = ('.list', '.txt', '.scp', '.lst')
EPS = 1e-6

# per back-end defaults: (Fa, Fb, loopP)
DEFAULTS = {
    'wespeaker_resnet34': (0.07, 0.8, 0.9),   # Fa/Fb of pyannote community-1; loopP > 0 enables the HMM
    'but_resnet101': (0.3, 17.0, 0.99),       # BUT VBx run_example.sh
}


# ----------------------------------------------------------------------------- I/O

def _expand(path, exts):
    if os.path.isdir(path):
        files = []
        for e in exts:
            files += glob.glob(os.path.join(path, '**', '*' + e), recursive=True)
        files = sorted(files)
    elif os.path.isfile(path) and path.lower().endswith(LIST_EXTS) and not path.lower().endswith(exts):
        with open(path) as f:
            files = [line.split()[-1] for line in f if line.strip()]
    elif os.path.isfile(path):
        files = [path]
    else:
        sys.exit("[ERROR] not found: %s" % path)
    if not files:
        sys.exit("[ERROR] no %s files in: %s" % ('/'.join(exts), path))
    return files


def load_wavs(path):
    out = OrderedDict()
    for f in _expand(path, WAV_EXTS):
        out[os.path.splitext(os.path.basename(f))[0]] = f
    return out


def load_rttms(path, uri_from):
    """{uri: [(start, end, speaker), ...]}"""
    out = OrderedDict()
    for rttm in _expand(path, ('.rttm',)):
        file_uri = os.path.splitext(os.path.basename(rttm))[0]
        with open(rttm) as f:
            for lineno, line in enumerate(f, 1):
                p = line.split()
                if not p or p[0] != 'SPEAKER':
                    continue
                if len(p) < 8:
                    sys.exit("[ERROR] %s:%d: malformed RTTM line" % (rttm, lineno))
                st, dur = float(p[3]), float(p[4])
                if dur <= 0:
                    continue
                uri = file_uri if uri_from == 'filename' else p[1]
                out.setdefault(uri, []).append((max(st, 0.0), st + dur, p[7]))
    return out


def write_rttm(path, uri, turns, channel=1):
    with open(path, 'a') as f:
        for st, ed, spk in sorted(turns):
            if ed - st > EPS:
                f.write("SPEAKER %s %d %.3f %.3f <NA> <NA> %s <NA> <NA>\n" % (uri, channel, st, ed - st, spk))


# ----------------------------------------------------------------------------- interval helpers

def merge_intervals(iv, gap=EPS):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def intersect(a, b):
    """a, b: sorted, non-overlapping lists of [s, e]."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e - s > EPS:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract(a, b):
    out = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e:
                continue
            if bs - cur > EPS:
                out.append([cur, bs])
            cur = max(cur, be)
        if e - cur > EPS:
            out.append([cur, e])
    return out


def overlap_regions(turns):
    """Regions where >= 2 speakers of `turns` are active."""
    ev = []
    for spk, iv in turns.items():
        for s, e in iv:
            ev += [(s, 1), (e, -1)]
    ev.sort(key=lambda x: (x[0], x[1]))
    out, n, start = [], 0, None
    for t, d in ev:
        n += d
        if n >= 2 and start is None:
            start = t
        elif n < 2 and start is not None:
            if t - start > EPS:
                out.append([start, t])
            start = None
    return merge_intervals(out)


def merge_adjacent_labels(starts, ends, labels):
    """From BUT VBx diarization_lib.py: merge adjacent windows with the same label; overlapping windows with
    different labels are split in the middle of their overlap."""
    adjacent_or_overlap = np.logical_or(np.isclose(ends[:-1], starts[1:]), ends[:-1] > starts[1:])
    to_split = np.nonzero(np.logical_or(~adjacent_or_overlap, labels[1:] != labels[:-1]))[0]
    starts = starts[np.r_[0, to_split + 1]]
    ends = ends[np.r_[to_split, -1]]
    labels = labels[np.r_[0, to_split + 1]]
    overlapping = np.nonzero(starts[1:] < ends[:-1])[0]
    ends[overlapping] = starts[overlapping + 1] = (ends[overlapping] + starts[overlapping + 1]) / 2.0
    return starts, ends, labels


# ----------------------------------------------------------------------------- embeddings

def sliding_windows(regions, win, step):
    wins = []
    for s, e in regions:
        if e - s <= win:
            wins.append((s, e))
            continue
        t = s
        while t + win < e - EPS:
            wins.append((t, t + win))
            t += step
        wins.append((e - win, e))
    return wins


class WeSpeakerBackend:
    sample_rate = 16000

    def __init__(self, args, device):
        import torch
        from speakerlab.diar_backends.embedding import build_embedder
        from speakerlab.diar_backends.vbx_core import vbx_setup
        if not args.emb_checkpoint or not args.plda_dir:
            sys.exit("[ERROR] --xvector wespeaker_resnet34 needs --emb_checkpoint and --plda_dir "
                     "(e.g. <community-1>/ with --emb_subfolder embedding, and <community-1>/plda)")
        self.torch = torch
        self.device = device
        self.embedder = build_embedder({'name': 'wespeaker_resnet34', 'checkpoint': args.emb_checkpoint,
                                        'subfolder': args.emb_subfolder or None}, device)
        self.xvec_tf, self.plda_tf, self.plda_psi = vbx_setup(args.plda_dir)
        self.emb_dim = int(np.load(os.path.join(args.plda_dir, 'xvec_transform.npz'))['mean1'].shape[0])
        self.win, self.step, self.batch = args.win, args.step, args.batch_size

    def embed(self, wav_path, regions):
        from speakerlab.utils.fileio import load_audio
        from speakerlab.utils.utils import circle_pad
        torch = self.torch
        fs = self.sample_rate
        wav = load_audio(wav_path, obj_fs=fs)[0]
        wins = [(s, min(e, wav.shape[0] / fs)) for s, e in sliding_windows(regions, self.win, self.step)]
        wins = [w for w in wins if w[1] - w[0] > 0.01]
        if not wins:
            return np.zeros((0, self.emb_dim)), np.zeros(0), np.zeros(0)
        n = int(round(self.win * fs))
        chunks = []
        for s, e in wins:
            x = wav[int(s * fs):int(e * fs)]
            chunks.append(circle_pad(x, n) if x.shape[0] < n else x[:n])
        out = []
        with torch.no_grad():
            for i in range(0, len(chunks), self.batch):
                b = torch.stack(chunks[i:i + self.batch]).unsqueeze(1).to(self.device)
                out.append(self.embedder(b).float().cpu().numpy())
        X = np.concatenate(out)
        if X.shape[1] != self.emb_dim:
            sys.exit("[ERROR] embeddings are %d-d but the PLDA expects %d-d" % (X.shape[1], self.emb_dim))
        return X, np.array([w[0] for w in wins]), np.array([w[1] for w in wins])

    def features(self, X, lda_dim):
        return self.plda_tf(self.xvec_tf(X), lda_dim=lda_dim), self.plda_psi[:lda_dim]


class BUTBackend:
    def __init__(self, args, device):
        self.args, self.device = args, device
        self.cache = {}

    def _get(self, fs):
        from speakerlab.vbhmm.xvector import BUTXvectorExtractor, model_sample_rate
        from speakerlab.vbhmm.plda import but_plda_setup
        md = self.args.model_dir
        if not md:
            sys.exit("[ERROR] --xvector but_resnet101 needs --model_dir")
        if model_sample_rate(md) is None:  # parent folder: pick the 8 kHz model for <= 8 kHz audio
            name = 'ResNet101_8kHz' if fs <= 8000 else 'ResNet101_16kHz'
            md = os.path.join(md, name)
        if not os.path.isdir(md):
            sys.exit("[ERROR] BUT model folder not found: %s" % md)
        if md not in self.cache:
            ext = BUTXvectorExtractor(md, backend=self.args.but_backend, device=self.device)
            self.cache[md] = (ext, but_plda_setup(md))
        return self.cache[md]

    def embed(self, wav_path, regions):
        import soundfile as sf
        info = sf.info(wav_path)
        ext, plda = self._get(info.samplerate)
        sig, fs = sf.read(wav_path, dtype='float64', always_2d=True)
        sig = sig.mean(axis=1)
        if fs != ext.sample_rate:
            import torch
            import torchaudio
            sig = torchaudio.functional.resample(torch.from_numpy(sig).float(), fs, ext.sample_rate).double().numpy()
        self.plda = plda
        return ext.extract(sig, regions)

    def features(self, X, lda_dim):
        xvec_tf, plda_tf, psi = self.plda
        return plda_tf(xvec_tf(X), lda_dim=lda_dim), psi[:lda_dim]


# ----------------------------------------------------------------------------- refinement

def refine_recording(init_turns, backend, wav_path, args):
    from speakerlab.diar_backends.vbx_core import VBx
    from scipy.special import softmax

    by_spk = defaultdict(list)
    for s, e, spk in init_turns:
        by_spk[spk].append([s, e])
    by_spk = {k: merge_intervals(v) for k, v in by_spk.items()}
    names = sorted(by_spk)
    if len(names) < 2:
        return init_turns, 'single speaker, copied'
    regions = merge_intervals([iv for v in by_spk.values() for iv in v])

    X, starts, ends = backend.embed(wav_path, regions)
    if len(X) < 2:
        return init_turns, 'fewer than 2 windows, copied'

    # initial labels: the init speaker with most time inside each window (nearest speaker if none)
    init = np.zeros(len(X), dtype=int)
    for i, (s, e) in enumerate(zip(starts, ends)):
        cover = [sum(max(0.0, min(e, b) - max(s, a)) for a, b in by_spk[n]) for n in names]
        if max(cover) > 0:
            init[i] = int(np.argmax(cover))
        else:
            c = (s + e) / 2
            dist = [min(min(abs(c - a), abs(c - b)) for a, b in by_spk[n]) for n in names]
            init[i] = int(np.argmin(dist))

    fea, phi = backend.features(X, args.lda_dim)
    qinit = np.zeros((len(init), len(names)))
    qinit[np.arange(len(init)), init] = 1.0
    qinit = softmax(qinit * args.init_smoothing, axis=1)
    gamma, pi, _ = VBx(fea, phi, loopProb=args.loopP, Fa=args.Fa, Fb=args.Fb, pi=qinit.shape[1],
                       gamma=qinit, maxIters=args.max_iters, epsilon=1e-6)
    # column k of gamma is still init speaker k; speakers whose prior collapsed are dropped
    alive = np.nonzero(pi > 1e-7)[0]
    labels = alive[np.argmax(gamma[:, alive], axis=1)]

    order = np.argsort(starts, kind='stable')
    st, ed, lab = merge_adjacent_labels(starts[order].astype(float).copy(), ends[order].astype(float).copy(),
                                        labels[order])
    refined = defaultdict(list)
    for s, e, l in zip(st, ed, lab):
        refined[names[l]].append([s, e])
    refined = {k: intersect(merge_intervals(v), regions) for k, v in refined.items()}

    if args.keep_overlap:
        ov = overlap_regions(by_spk)
        if ov:
            # map each init speaker to its refined speaker (itself, or where its windows went if it was dropped)
            mapping = {}
            for k, n in enumerate(names):
                if k in alive:
                    mapping[n] = n
                else:
                    moved = labels[init == k]
                    if len(moved):
                        mapping[n] = names[np.bincount(moved).argmax()]
            out = defaultdict(list)
            for spk, iv in refined.items():
                out[spk] += subtract(iv, ov)
            for spk, iv in by_spk.items():
                if spk in mapping:
                    out[mapping[spk]] += intersect(iv, ov)
            refined = {k: merge_intervals(v) for k, v in out.items()}

    turns = [(s, e, spk) for spk, iv in refined.items() for s, e in iv]
    return turns, '%d windows, %d -> %d speakers' % (len(X), len(names), len(alive))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--wav', required=True, help='wav file, directory, or list file')
    parser.add_argument('--init_rttm', required=True, help='RTTM file, directory, or list file (initial result)')
    parser.add_argument('--out', required=True, help='output .rttm file, or output directory')
    parser.add_argument('--uri_from', choices=['rttm', 'filename'], default='rttm')
    parser.add_argument('--xvector', choices=sorted(DEFAULTS), default='wespeaker_resnet34')
    # wespeaker_resnet34
    parser.add_argument('--emb_checkpoint', default=None, help='WeSpeaker ResNet34 (pyannote format): local dir')
    parser.add_argument('--emb_subfolder', default='embedding', help="subfolder of --emb_checkpoint ('' for none)")
    parser.add_argument('--plda_dir', default=None, help='dir with xvec_transform.npz and plda.npz')
    parser.add_argument('--win', type=float, default=1.5, help='window length in s (wespeaker)')
    parser.add_argument('--step', type=float, default=0.25, help='window step in s (wespeaker)')
    parser.add_argument('--batch_size', type=int, default=32)
    # but_resnet101
    parser.add_argument('--model_dir', default=None,
                        help='BUT ResNet101_16kHz / ResNet101_8kHz folder, or the parent folder holding both')
    parser.add_argument('--but_backend', choices=['onnx', 'pytorch'], default='onnx')
    # VBx
    parser.add_argument('--Fa', type=float, default=None, help='statistics scale (default per --xvector)')
    parser.add_argument('--Fb', type=float, default=None, help='speaker regularisation; larger = fewer speakers')
    parser.add_argument('--loopP', type=float, default=None, help='probability of staying with the same speaker')
    parser.add_argument('--init_smoothing', type=float, default=7.0)
    parser.add_argument('--lda_dim', type=int, default=128)
    parser.add_argument('--max_iters', type=int, default=40)
    parser.add_argument('--keep_overlap', dest='keep_overlap', action='store_true', default=True,
                        help='put back the overlapped speech of the input (default)')
    parser.add_argument('--no_keep_overlap', dest='keep_overlap', action='store_false')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--channel', type=int, default=1)
    args = parser.parse_args()

    fa, fb, lp = DEFAULTS[args.xvector]
    args.Fa = fa if args.Fa is None else args.Fa
    args.Fb = fb if args.Fb is None else args.Fb
    args.loopP = lp if args.loopP is None else args.loopP
    if not 0 <= args.loopP < 1:
        sys.exit("[ERROR] --loopP must be in [0, 1)")

    wavs = load_wavs(args.wav)
    rttms = load_rttms(args.init_rttm, args.uri_from)
    if len(wavs) == 1 and len(rttms) == 1 and next(iter(wavs)) not in rttms:
        uri = next(iter(wavs))
        print("[WARN] one wav and one RTTM with different ids (%s, %s); using '%s'"
              % (uri, next(iter(rttms)), uri), file=sys.stderr)
        rttms = OrderedDict([(uri, next(iter(rttms.values())))])
    missing = [u for u in rttms if u not in wavs]
    if missing:
        print("[WARN] %d RTTM recording(s) without audio, skipped: %s" % (len(missing), missing[:5]), file=sys.stderr)
    uris = [u for u in rttms if u in wavs]
    if not uris:
        sys.exit("[ERROR] no recording found in both --wav and --init_rttm")

    import torch
    device = torch.device(args.device)
    backend = WeSpeakerBackend(args, device) if args.xvector == 'wespeaker_resnet34' else BUTBackend(args, device)
    print("VBx refinement: %s, Fa=%g Fb=%g loopP=%g lda_dim=%d" % (args.xvector, args.Fa, args.Fb, args.loopP,
                                                                   args.lda_dim), file=sys.stderr)

    single = args.out.endswith('.rttm')
    if single:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, 'w').close()
    else:
        os.makedirs(args.out, exist_ok=True)
    for uri in uris:
        turns, info = refine_recording(rttms[uri], backend, wavs[uri], args)
        print("%s: %s" % (uri, info), file=sys.stderr)
        path = args.out if single else os.path.join(args.out, uri + '.rttm')
        if not single:
            open(path, 'w').close()
        write_rttm(path, uri, turns, args.channel)
    print("Wrote %d recording(s) to %s" % (len(uris), args.out))


if __name__ == '__main__':
    main()
