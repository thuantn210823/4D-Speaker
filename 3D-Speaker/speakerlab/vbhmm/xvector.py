# Licensed under the Apache License, Version 2.0 (see LICENSE in this folder).
#
# BUT ResNet101 x-vector extraction, adapted from BUTSpeechFIT/VBx VBx/predict.py.
# Same features (64 mel HTK fbank, dither, floating CMN) and the same windowing
# (seg_len 144 frames = 1.44 s, seg_jump 24 frames = 0.24 s, plus a tail window per speech segment).
#
# model_dir layout (as in the VBx repo, e.g. VBx/models/ResNet101_16kHz):
#   nnet/final.onnx        ONNX model                   (backend='onnx', needs onnxruntime)
#   nnet/raw_81.pth        PyTorch checkpoint (16 kHz)  (backend='pytorch'; join+unzip raw_81.pth.zip.part*)
#   nnet/raw_195.pth       PyTorch checkpoint (8 kHz)
#   transform.h5, plda     back-end (see plda.py)

import glob
import os

import numpy as np

from speakerlab.vbhmm import features

# fbank settings per sample rate (predict.py)
_FEAT_CONF = {
    8000: dict(noverlap=120, winlen=200, hifreq=3700),
    16000: dict(noverlap=240, winlen=400, hifreq=7600),
}


def model_sample_rate(model_dir):
    name = os.path.basename(os.path.normpath(model_dir)).lower()
    if '8k' in name:
        return 8000
    if '16k' in name:
        return 16000
    return None


class BUTXvectorExtractor:
    """BUT ResNet101 x-vectors (256-d) for VBx with the BUT PLDA."""

    def __init__(self, model_dir, backend='onnx', device='cpu', sample_rate=None,
                 seg_len=144, seg_jump=24, ndim=64, embed_dim=256, weights=None):
        self.model_dir = model_dir
        self.sample_rate = sample_rate or model_sample_rate(model_dir) or 16000
        if self.sample_rate not in _FEAT_CONF:
            raise ValueError('BUT x-vectors support 8000 or 16000 Hz, got %s' % self.sample_rate)
        self.seg_len, self.seg_jump = seg_len, seg_jump
        self.backend = backend
        nnet = os.path.join(model_dir, 'nnet')
        if backend == 'onnx':
            try:
                import onnxruntime
            except ImportError:
                raise ImportError('Package "onnxruntime" is needed for the BUT ONNX model '
                                  '("pip install onnxruntime", or use backend pytorch).')
            path = weights or os.path.join(nnet, 'final.onnx')
            if not os.path.isfile(path):
                raise FileNotFoundError('BUT ONNX model not found: %s' % path)
            providers = ['CPUExecutionProvider']
            if str(device).startswith('cuda') and 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
                providers.insert(0, 'CUDAExecutionProvider')
            so = onnxruntime.SessionOptions()
            so.log_severity_level = 3  # hide "Removing initializer ..." warnings of the exported model
            self.session = onnxruntime.InferenceSession(path, sess_options=so, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.label_name = self.session.get_outputs()[0].name
        elif backend == 'pytorch':
            import torch
            from speakerlab.vbhmm.resnet import ResNet101
            path = weights
            if path is None:
                found = sorted(glob.glob(os.path.join(nnet, 'raw_*.pth')))
                if not found:
                    parts = sorted(glob.glob(os.path.join(nnet, 'raw_*.pth.zip.part*')))
                    hint = ''
                    if parts:
                        stem = os.path.basename(parts[0]).split('.zip.part')[0]
                        hint = (' The checkpoint is split; join and unzip it first:\n  cd %s && cat %s.zip.part* > %s.zip '
                                '&& unzip %s.zip' % (nnet, stem, stem, stem))
                    raise FileNotFoundError('No raw_*.pth checkpoint in %s.%s' % (nnet, hint))
                path = found[0]
            self.torch = torch
            self.device = torch.device(device)
            model = ResNet101(feat_dim=ndim, embed_dim=embed_dim)
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            sd = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
            res = model.load_state_dict(sd, strict=False)  # as predict.py (extra training-only keys)
            if res.missing_keys:
                raise RuntimeError('BUT ResNet101 checkpoint %s is missing %d keys, e.g. %s'
                                   % (path, len(res.missing_keys), res.missing_keys[:3]))
            self.model = model.to(self.device).eval()
        else:
            raise ValueError("backend must be 'onnx' or 'pytorch'")

        c = _FEAT_CONF[self.sample_rate]
        self.noverlap, self.winlen = c['noverlap'], c['winlen']
        self.window = features.povey_window(self.winlen)
        self.fbank_mx = features.mel_fbank_mx(self.winlen, self.sample_rate, NUMCHANS=ndim, LOFREQ=20.0,
                                              HIFREQ=c['hifreq'], htk_bug=False)

    def _embed(self, fea):
        if self.backend == 'onnx':
            return self.session.run([self.label_name],
                                    {self.input_name: fea.astype(np.float32).T[np.newaxis, :, :]})[0].squeeze()
        with self.torch.no_grad():
            data = self.torch.from_numpy(fea).to(self.device)[None, :, :].transpose(1, 2)
            return self.model(data).cpu().numpy()[0]

    def extract(self, signal, speech_segments):
        """signal: 1-D float array in [-1, 1] at self.sample_rate.
        speech_segments: [[start_s, end_s], ...].
        Returns xvecs [N, 256], starts [N], ends [N] (seconds)."""
        fs = self.sample_rate
        labs = (np.atleast_2d(np.asarray(speech_segments, dtype=float)) * fs).astype(int)
        np.random.seed(3)  # for reproducibility, as predict.py
        signal = features.add_dither((np.asarray(signal) * 2 ** 15).astype(int))
        seg_len, seg_jump, noverlap, winlen = self.seg_len, self.seg_jump, self.noverlap, self.winlen
        xvecs, starts, ends = [], [], []

        def add(x, st, ed):
            if np.isnan(x).any():
                return
            xvecs.append(x)
            starts.append(st)
            ends.append(ed)

        for segnum in range(len(labs)):
            seg = signal[labs[segnum, 0]:labs[segnum, 1]]
            if seg.shape[0] <= 0.01 * fs:
                continue
            seg = np.r_[seg[noverlap // 2 - 1::-1], seg, seg[-1:-winlen // 2 - 1:-1]]
            fea = features.fbank_htk(seg, self.window, noverlap, self.fbank_mx, USEPOWER=True, ZMEANSOURCE=True)
            fea = features.cmvn_floating_kaldi(fea, 150, 149, norm_vars=False).astype(np.float32)
            slen = len(fea)
            off = labs[segnum, 0] / float(fs)
            start = -seg_jump
            for start in range(0, slen - seg_len, seg_jump):
                add(self._embed(fea[start:start + seg_len]),
                    round(off + start / 100.0, 3), round(off + (start + seg_len) / 100.0, 3))
            if slen - start - seg_jump >= 10:
                add(self._embed(fea[start + seg_jump:slen]),
                    round(off + (start + seg_jump) / 100.0, 3), round(labs[segnum, 1] / float(fs), 3))
        if not xvecs:
            return np.zeros((0, 256), dtype=np.float32), np.zeros(0), np.zeros(0)
        return np.stack(xvecs), np.array(starts), np.array(ends)
