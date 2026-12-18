"""Shared code for the speaker-embedding ONNX export / int8 quantization / evaluation scripts.

Model registry, front-ends, data loading and the CAM++ export fix. See README.md.
"""
import contextlib
import csv
import glob
import importlib
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
CASCADE = os.path.dirname(HERE)
SPEAKERLAB_DIR = os.environ.get("SPEAKERLAB_DIR", os.path.join(CASCADE, "3D-Speaker"))
REDIMNET_DIR = os.environ.get("REDIMNET_DIR", os.path.join(CASCADE, "redimnet2"))
CACHE = os.environ.get("MODEL_CACHE", os.path.join(CASCADE, "cache"))
for p in (SPEAKERLAB_DIR, REDIMNET_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

SR = 16000
CAM = "speakerlab.models.campplus.DTDNN.CAMPPlus"

# key -> (kind, folder in cache/, checkpoint file, class, constructor args)
# kind "fbank": 3D-Speaker model, input [B, T, 80] fbank;  kind "redim": ReDimNet2, input [B, F, T] spectrogram.
# The `name` column is what to put in diar_backends.yaml (embedding.name) when using the ONNX file.
MODELS = {
    "campplus_cn_common": ("fbank", "speech_campplus_sv_zh-cn_16k-common", "campplus_cn_common.bin",
                           CAM, dict(feat_dim=80, embedding_size=192)),
    "campplus_cn_en_common": ("fbank", "speech_campplus_sv_zh_en_16k-common_advanced", "campplus_cn_en_common.pt",
                              CAM, dict(feat_dim=80, embedding_size=192)),
    "campplus_cn_3dspeaker": ("fbank", "speech_campplus_sv_zh-cn_3dspeaker_16k", "campplus_cn_3dspeaker.bin",
                              CAM, dict(feat_dim=80, embedding_size=512)),
    "eres2netv2_common": ("fbank", "speech_eres2netv2_sv_zh-cn_16k-common", "pretrained_eres2netv2.ckpt",
                          "speakerlab.models.eres2net.ERes2NetV2.ERes2NetV2",
                          dict(feat_dim=80, embedding_size=192, baseWidth=26, scale=2, expansion=2)),
    "eres2net_large_3dspeaker": ("fbank", "speech_eres2net_large_sv_zh-cn_3dspeaker_16k", "eres2net_large_model.ckpt",
                                 "speakerlab.models.eres2net.ERes2Net.ERes2Net",
                                 dict(feat_dim=80, embedding_size=512, m_channels=64)),
    "redimnet2_b6_cnc2_lm": ("redim", "redimnet2/b6-vb2-vox2-cnc2-lm", "b6-vb2+vox2+cnc2_v0-lm.pt", None, None),
    "redimnet2_b3_cnc2_lm": ("redim", "redimnet2/b3-vb2-vox2-cnc2-lm", "b3-vb2+vox2+cnc2_v0-lm.pt", None, None),
    "redimnet2_b2_vox2_lm": ("redim", "redimnet2/b2-vox2-lm", "b2-vox2-lm.pt", None, None),
}
# embedding.name for diar_backends.yaml
PIPELINE_NAME = {
    "campplus_cn_common": "campplus", "campplus_cn_en_common": "campplus", "campplus_cn_3dspeaker": "campplus_3dspeaker",
    "eres2netv2_common": "eres2netv2", "eres2net_large_3dspeaker": "eres2net_large_3dspeaker",
    "redimnet2_b6_cnc2_lm": "redimnet2", "redimnet2_b3_cnc2_lm": "redimnet2", "redimnet2_b2_vox2_lm": "redimnet2",
}


def default_checkpoint(key):
    _, cdir, ck, _, _ = MODELS[key]
    return os.path.join(CACHE, cdir, ck)


def onnx_dir(key):
    return os.path.join(CACHE, MODELS[key][1], "onnx")


def onnx_path(key, variant):
    return os.path.join(onnx_dir(key), "%s_%s.onnx" % (key, variant))


class Bundle:
    """core: nn.Module features -> embedding (what goes into ONNX); frontend: wav [B, L] -> features."""

    def __init__(self, key, kind, core, frontend, input_name, dynamic_axes):
        self.key, self.kind, self.core, self.frontend = key, kind, core, frontend
        self.input_name, self.dynamic_axes = input_name, dynamic_axes


def _load_state_dict(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)   # only load checkpoints you trust
    for k in ("state_dict", "model"):
        if isinstance(sd, dict) and isinstance(sd.get(k), dict):
            sd = sd[k]
    for prefix in ("embedding_model.", "module.", "backbone."):
        if any(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    return sd


def load_model(key, checkpoint=None):
    if key not in MODELS:
        raise SystemExit("unknown model '%s'; choose from: %s" % (key, ", ".join(MODELS)))
    kind, _, _, obj, args = MODELS[key]
    ckpt = checkpoint or default_checkpoint(key)
    if not os.path.isfile(ckpt):
        raise SystemExit("checkpoint not found: %s (download it first, see README)" % ckpt)

    if kind == "fbank":
        from speakerlab.process.processor import FBank
        mod, cls = obj.rsplit(".", 1)
        model = getattr(importlib.import_module(mod), cls)(**args)
        model.load_state_dict(_load_state_dict(ckpt))
        model.eval()
        fb = FBank(80, SR, mean_nor=True)          # same front-end as the diarization pipeline

        def frontend(w):                           # [B, L] -> [B, T, 80]
            with torch.no_grad():
                return torch.vmap(fb)(w.unsqueeze(1)).float()
        return Bundle(key, kind, model, frontend, "fbank", {"fbank": {0: "B", 1: "T"}, "emb": {0: "B"}})

    from redimnet2.redimnet2 import ReDimNet2Wrap
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = ReDimNet2Wrap(**ck["model_config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    class Core(nn.Module):
        """ReDimNet2Wrap.forward without the front-end: spec [B, F, T] -> embedding."""

        def __init__(self, w):
            super().__init__()
            self.w = w

        def forward(self, spec):
            w = self.w
            out = w.backbone(spec.unsqueeze(1))
            if out.ndim == 4:
                b, c, f, t = out.size()
                out = out.reshape(b, c * f, t)
            if w.before_pool_offset is not None:
                out = out[:, :, w.before_pool_offset:]
            out = w.linear(w.bn(w.pool(out)))
            return w.bn2(out) if w.bn2 is not None else out

    if model.pad_right_samples is not None:
        raise SystemExit("%s uses pad_right_samples; not supported by this exporter" % key)

    def frontend(w):                               # [B, L] -> [B, F, T]
        with torch.no_grad():
            return model.spec(w).float()
    return Bundle(key, kind, Core(model).eval(), frontend, "spec", {"spec": {0: "B", 2: "T"}, "emb": {0: "B"}})


@contextlib.contextmanager
def export_fixes(bundle):
    """CAM++: ONNX AveragePool(ceil_mode=True) divides the last partial window by the kernel size, PyTorch by the
    number of real frames, so the plain export gives different embeddings. During export, replace the segment
    pooling by an exactly equivalent pad + sum / real-count version."""
    if not isinstance(bundle.core, importlib.import_module("speakerlab.models.campplus.DTDNN").CAMPPlus):
        yield
        return
    from speakerlab.models.campplus import layers
    orig = layers.CAMLayer.seg_pooling

    def seg_pooling(self, x, seg_len=100, stype="avg"):
        if stype != "avg":
            return orig(self, x, seg_len, stype)
        T = x.shape[-1]
        n = (T + seg_len - 1) // seg_len
        xp = torch.nn.functional.pad(x, (0, n * seg_len - T))
        s = xp.reshape(x.shape[0], x.shape[1], -1, seg_len).sum(-1)
        cnt = torch.clamp(T - torch.arange(s.shape[-1], dtype=x.dtype) * seg_len, max=seg_len)
        seg = s / cnt
        shape = seg.shape
        seg = seg.unsqueeze(-1).expand(*shape, seg_len).reshape(*shape[:-1], -1)
        return seg[..., :T]

    layers.CAMLayer.seg_pooling = seg_pooling
    try:
        yield
    finally:
        layers.CAMLayer.seg_pooling = orig


# ---------------------------------------------------------------- data
def read_dataset(path):
    """Returns [{'utt', 'spk', 'wav'}].
    path = CSV manifest with columns utt_id, speaker_id and rel_path (relative to the CSV folder) or path;
         or a folder laid out as <folder>/<speaker_id>/<utt>.wav."""
    items = []
    if os.path.isfile(path):
        base = os.path.dirname(os.path.abspath(path))
        for r in csv.DictReader(open(path, newline="")):
            wav = r.get("path") or os.path.join(base, r["rel_path"])
            items.append({"utt": r.get("utt_id") or os.path.splitext(os.path.basename(wav))[0],
                          "spk": r["speaker_id"], "wav": wav})
    elif os.path.isdir(path):
        for wav in sorted(glob.glob(os.path.join(path, "*", "*.wav"))):
            spk = os.path.basename(os.path.dirname(wav))
            items.append({"utt": spk + "_" + os.path.splitext(os.path.basename(wav))[0], "spk": spk, "wav": wav})
    if not items:
        raise SystemExit("no audio found in %s (CSV manifest or <dir>/<speaker>/*.wav)" % path)
    return items


def split(items, n_calib_per_spk):
    """First n utterances (sorted by id) of every speaker -> calibration; the rest -> evaluation."""
    by = {}
    for it in items:
        by.setdefault(it["spk"], []).append(it)
    calib, ev = [], []
    for spk in sorted(by):
        utts = sorted(by[spk], key=lambda x: x["utt"])
        calib += utts[:n_calib_per_spk]
        ev += utts[n_calib_per_spk:]
    return calib, ev


def load_wav(path):
    import soundfile as sf
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit("%s: %d Hz; resample to 16 kHz first" % (path, sr))
    return w[:, 0]


def make_chunks(items, dur=1.5, step=0.75, max_per_utt=None):
    """Fixed-length chunks (like the diarization windows). Returns tensor [N, L] and [(spk, utt)]."""
    L, S = int(dur * SR), int(step * SR)
    X, meta = [], []
    for it in items:
        w = load_wav(it["wav"])
        n = 0
        for s in range(0, len(w) - L + 1, S):
            X.append(w[s:s + L])
            meta.append((it["spk"], it["utt"]))
            n += 1
            if max_per_utt and n >= max_per_utt:
                break
    if not X:
        raise SystemExit("no chunk of %.1f s could be cut (utterances too short?)" % dur)
    return torch.from_numpy(np.stack(X)), meta


def get_metadata(path):
    import onnx
    return {p.key: p.value for p in onnx.load(path, load_external_data=False).metadata_props}


def set_metadata(path, meta):
    """Store key/value strings in the ONNX file (the diarization pipeline warns on a checkpoint mismatch)."""
    import onnx
    m = onnx.load(path)
    old = {p.key: p for p in m.metadata_props}
    for k, v in meta.items():
        if k in old:
            old[k].value = str(v)
        else:
            e = m.metadata_props.add()
            e.key, e.value = k, str(v)
    onnx.save(m, path)


def batched(fn, x, bs):
    return torch.cat([torch.as_tensor(fn(x[i:i + bs])) for i in range(0, len(x), bs)])
