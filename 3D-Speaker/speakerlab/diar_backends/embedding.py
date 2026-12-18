# Pluggable speaker-embedding backends for the cascaded diarization pipeline.
#
# Every backend is an `Embedder`: a callable mapping a batch of equal-length
# waveforms [B, 1, L] (float, `sample_rate` Hz) to embeddings [B, D].
#
# Config (YAML, see conf/diar_backends.yaml):
#   embedding:
#     name: campplus | campplus_vox | campplus_3dspeaker | eres2net | eres2netv2 | eres2net_large_3dspeaker
#           | redimnet2 | wespeaker_resnet34
#     checkpoint: /local/path          # model-specific, see below
#     args: {...}                      # optional overrides
#     onnx_model: /local/model.onnx    # optional (fbank models and redimnet2): run the network with ONNX Runtime,
#                                      # e.g. an int8 model made with cascade/quantization. Unset = PyTorch (as before).

import importlib
import os
import sys

import numpy as np
import torch

from speakerlab.utils.builder import build
from speakerlab.utils.config import Config

DEFAULT_NAME = 'campplus'

_FBANK = {
    'obj': 'speakerlab.process.processor.FBank',
    'args': {'n_mels': 80, 'sample_rate': 16000, 'mean_nor': True},
}

# name -> (model config, modelscope id, revision, ckpt file inside the modelscope dir)
_FBANK_MODELS = {
    'campplus': (
        {'obj': 'speakerlab.models.campplus.DTDNN.CAMPPlus',
         'args': {'feat_dim': 80, 'embedding_size': 192}},
        'iic/speech_campplus_sv_zh_en_16k-common_advanced', 'v1.0.0', 'campplus_cn_en_common.pt'),
    'campplus_vox': (
        {'obj': 'speakerlab.models.campplus.DTDNN.CAMPPlus',
         'args': {'feat_dim': 80, 'embedding_size': 512}},
        'damo/speech_campplus_sv_en_voxceleb_16k', 'v1.0.2', 'campplus_voxceleb.bin'),
    'eres2netv2': (
        {'obj': 'speakerlab.models.eres2net.ERes2NetV2.ERes2NetV2',
         'args': {'feat_dim': 80, 'embedding_size': 192, 'baseWidth': 26, 'scale': 2, 'expansion': 2}},
        'iic/speech_eres2netv2_sv_zh-cn_16k-common', None, 'pretrained_eres2netv2.ckpt'),
    'eres2net': (
        {'obj': 'speakerlab.models.eres2net.ERes2Net_huge.ERes2Net',
         'args': {'feat_dim': 80, 'embedding_size': 192}},
        'damo/speech_eres2net_sv_zh-cn_16k-common', 'v1.0.5', 'pretrained_eres2net_aug.ckpt'),
    'campplus_3dspeaker': (
        {'obj': 'speakerlab.models.campplus.DTDNN.CAMPPlus',
         'args': {'feat_dim': 80, 'embedding_size': 512}},
        'iic/speech_campplus_sv_zh-cn_3dspeaker_16k', None, 'campplus_cn_3dspeaker.bin'),
    'eres2net_large_3dspeaker': (
        {'obj': 'speakerlab.models.eres2net.ERes2Net.ERes2Net',
         'args': {'feat_dim': 80, 'embedding_size': 512, 'm_channels': 64}},
        'iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k', None, 'eres2net_large_model.ckpt'),
}


class Embedder:
    sample_rate = 16000

    def to(self, device):
        raise NotImplementedError

    def __call__(self, wavs):
        raise NotImplementedError


class FbankEmbedder(Embedder):
    """fbank front-end + 3D-Speaker model (CAM++, ERes2Net, ...). Same maths as before."""

    def __init__(self, feature_extractor, model, device=None):
        self.feature_extractor = feature_extractor
        self.model = model.eval()
        self.sample_rate = feature_extractor.sample_rate
        if device is not None:
            self.to(device)

    def to(self, device):
        self.model.to(device)
        self.device = device
        return self

    @torch.no_grad()
    def __call__(self, wavs):
        feats = torch.vmap(self.feature_extractor)(wavs)
        return self.model(feats)


class WaveformEmbedder(Embedder):
    """Wraps a model that takes raw waveforms ([B, L] or [B, 1, L]) and returns [B, D]."""

    def __init__(self, model, device=None, squeeze_channel=True, l2_normalize=False, sample_rate=16000):
        self.model = model.eval()
        self.squeeze_channel = squeeze_channel
        self.l2_normalize = l2_normalize
        self.sample_rate = sample_rate
        if device is not None:
            self.to(device)

    def to(self, device):
        self.model.to(device)
        self.device = device
        return self

    @torch.no_grad()
    def __call__(self, wavs):
        x = wavs.squeeze(1) if self.squeeze_channel else wavs
        emb = self.model(x)
        if isinstance(emb, (tuple, list)):
            emb = emb[-1]
        if self.l2_normalize:
            emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb


class OnnxEmbedder(Embedder):
    """Front-end in PyTorch (fp32, CPU) + network in ONNX Runtime (fp32 or int8 model).

    The ONNX model holds only the network: input = features ([B, T, 80] fbank for CAM++/ERes2Net,
    [B, F, T] spectrogram for ReDimNet2), output = embedding [B, D]. Export/quantize it with
    cascade/quantization. Embeddings are returned as fp32 on the device of the input."""

    def __init__(self, frontend, session, l2_normalize=False, sample_rate=16000, device=None, batch=8):
        self.frontend = frontend
        self.session = session
        # the pipeline sends 64 windows at once; ONNX Runtime memory grows with the batch (int8 ReDimNet2 b6 at 64
        # windows needs > 7 GB), so run the network on sub-batches of `batch` (same result, bounded memory)
        self.batch = max(1, int(batch))
        self.input_name = session.get_inputs()[0].name
        self.l2_normalize = l2_normalize
        self.sample_rate = sample_rate
        self.device = device

    def to(self, device):
        # ONNX Runtime picks its own device from the providers; the front-end runs on CPU.
        self.device = device
        return self

    @torch.no_grad()
    def __call__(self, wavs):
        feats = self.frontend(wavs.detach().float().cpu()).numpy().astype('float32', copy=False)
        emb = np.concatenate([self.session.run(None, {self.input_name: feats[i:i + self.batch]})[0]
                              for i in range(0, len(feats), self.batch)])
        emb = torch.from_numpy(emb).float().to(wavs.device)
        if self.l2_normalize:
            emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb


def _onnx_session(conf):
    path = os.path.expanduser(conf['onnx_model'])
    if not os.path.isfile(path):
        raise FileNotFoundError("embedding.onnx_model not found: %s" % path)
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise ImportError("embedding.onnx_model needs onnxruntime: pip install onnxruntime") from e
    so = ort.SessionOptions()
    if conf.get('onnx_threads'):
        so.intra_op_num_threads = int(conf['onnx_threads'])
    providers = list(conf.get('onnx_providers') or ['CPUExecutionProvider'])
    return ort.InferenceSession(path, so, providers=providers), path


def _check_onnx_input(session, path, name, axis, size, what):
    inp = session.get_inputs()[0]
    shape = inp.shape
    # cascade/quantization names the input 'fbank' (CAM++/ERes2Net) or 'spec' (ReDimNet2)
    wrong_name = inp.name in ('fbank', 'spec') and inp.name != name
    if wrong_name or len(shape) != 3 or (isinstance(shape[axis], int) and shape[axis] != size):
        raise ValueError("embedding.onnx_model=%s expects input '%s' %s, but this embedding needs %s "
                         "(wrong model for embedding.name?)" % (path, inp.name, shape, what))


def _build_onnx_fbank_embedder(name, conf, device):
    """CAM++ / ERes2Net family: same fbank front-end as FbankEmbedder, network from the ONNX file.
    No checkpoint is needed (the weights are inside the ONNX model)."""
    session, path = _onnx_session(conf)
    _check_onnx_input(session, path, 'fbank', 2, _FBANK['args']['n_mels'], "[B, T, 80] fbank")
    feature_extractor = build('feature_extractor', Config({'feature_extractor': _FBANK}))
    frontend = lambda w: torch.vmap(feature_extractor)(w)       # [B, 1, L] -> [B, T, 80], as FbankEmbedder
    return OnnxEmbedder(frontend, session, l2_normalize=False, sample_rate=feature_extractor.sample_rate,
                        device=device, batch=conf.get('onnx_batch', 8))


def _resolve_token(conf, token):
    return token or conf.get('hf_token') or os.environ.get('HF_TOKEN')


_CKPT_PREFIXES = ('embedding_model.', 'module.', 'backbone.')


def _load_state_dict(path):
    """Load model weights from a plain state_dict (.pt/.bin, as released by 3D-Speaker) or from a
    wrapped training checkpoint, e.g. a PyTorch Lightning .ckpt:
    {'state_dict': {'embedding_model.*', 'classifier.*'}, 'hyper_parameters': ...}.
    Keys with a known prefix are kept and the prefix is stripped; the rest (e.g. classifier) is dropped."""
    try:
        sd = torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        # Lightning checkpoints may pickle config objects; only load files you trust.
        print("[INFO] %s: not a plain weights file, loading it with weights_only=False" % path)
        sd = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('state_dict', 'model'):
        if isinstance(sd, dict) and isinstance(sd.get(key), dict):
            sd = sd[key]
    for prefix in _CKPT_PREFIXES:
        if any(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    return sd


def _build_fbank_embedder(name, conf, device, cache_dir):
    model_conf, model_id, revision, ckpt_name = _FBANK_MODELS[name]
    model_conf = {'obj': model_conf['obj'], 'args': {**model_conf['args'], **conf.get('args', {})}}
    ckpt = conf.get('checkpoint')
    if ckpt is None:
        from speakerlab.utils.utils import download_model_from_modelscope
        ckpt = os.path.join(download_model_from_modelscope(model_id, revision, cache_dir), ckpt_name)
    cfg = Config({'feature_extractor': _FBANK, 'embedding_model': model_conf})
    feature_extractor = build('feature_extractor', cfg)
    model = build('embedding_model', cfg)
    model.load_state_dict(_load_state_dict(ckpt))  # strict: a wrong architecture/size still fails
    return FbankEmbedder(feature_extractor, model, device)


def _build_redimnet2(conf, device):
    """ReDimNet2 (raw waveform in, 192-d out).

    conf keys:
      repo_dir:   path to the local redimnet2 repo (the folder containing hubconf.py). Required.
      checkpoint: local .pt file ({'model_config', 'state_dict'}) as released by ReDimNet2.
                  If omitted, the weights are downloaded by redimnet2 from GitHub Releases.
      model_name / train_type / dataset: e.g. b2 / lm / vox2 (used when checkpoint is omitted).
      l2_normalize: default True.
      onnx_model: optional ONNX file of this checkpoint (fp32 or int8, from cascade/quantization). The
                  checkpoint is still loaded for the front-end (model.spec); the network runs in ONNX Runtime.
      onnx_threads / onnx_providers / onnx_batch: optional ONNX Runtime settings (default: all cores /
                  CPUExecutionProvider / 8 windows per run).
    """
    repo_dir = conf.get('repo_dir')
    if not repo_dir:
        raise ValueError("embedding.repo_dir is required for redimnet2 (the cloned redimnet2 repo).")
    repo_dir = os.path.abspath(os.path.expanduser(repo_dir))
    # accept the repo root (contains redimnet2/redimnet2.py) or the inner package folder itself
    if os.path.isfile(os.path.join(repo_dir, 'redimnet2', 'redimnet2.py')):
        root = repo_dir
    elif os.path.isfile(os.path.join(repo_dir, 'redimnet2.py')) and os.path.basename(repo_dir) == 'redimnet2':
        root = os.path.dirname(repo_dir)
    else:
        found = sorted(os.listdir(repo_dir)) if os.path.isdir(repo_dir) else 'directory does not exist'
        raise ValueError(
            "embedding.repo_dir=%s is not the redimnet2 repo: expected <repo_dir>/redimnet2/redimnet2.py. "
            "Found: %s" % (repo_dir, found))
    if root not in sys.path:
        sys.path.insert(0, root)
    importlib.invalidate_caches()
    loaded = sys.modules.get('redimnet2')
    if loaded is not None and not os.path.abspath(getattr(loaded, '__file__', '') or '').startswith(root):
        raise ImportError("Another module named 'redimnet2' is already imported from %s"
                          % getattr(loaded, '__file__', loaded))

    ckpt = conf.get('checkpoint')
    if ckpt:
        ckpt = os.path.expanduser(ckpt)
        if not os.path.isfile(ckpt):
            raise FileNotFoundError("embedding.checkpoint not found: %s" % ckpt)
        wrap = importlib.import_module('redimnet2.redimnet2').ReDimNet2Wrap
        full = torch.load(ckpt, map_location='cpu', weights_only=False)
        model = wrap(**full['model_config'])
        model.load_state_dict(full['state_dict'])
    else:
        load_custom = importlib.import_module('redimnet2').load_custom
        model = load_custom(
            model_name=conf.get('model_name', 'b2'),
            train_type=conf.get('train_type', 'lm'),
            dataset=conf.get('dataset', 'vox2'),
        )
    if conf.get('onnx_model'):
        # front-end (model.spec) from the checkpoint in PyTorch; backbone + pooling + projection from ONNX
        model.eval()
        session, path = _onnx_session(conf)
        with torch.no_grad():
            n_freq = model.spec(torch.zeros(1, 16000)).shape[1]
        _check_onnx_input(session, path, 'spec', 1, n_freq, "[B, %d, T] ReDimNet2 spectrogram (same checkpoint)" % n_freq)
        made_from = session.get_modelmeta().custom_metadata_map.get('checkpoint')
        if made_from and ckpt and os.path.basename(ckpt) != made_from:
            print("[WARNING] embedding.onnx_model was exported from %s, but embedding.checkpoint is %s: the front-end "
                  "must come from the same checkpoint" % (made_from, os.path.basename(ckpt)))
        spec = model.spec
        frontend = lambda w: spec(w.squeeze(1) if w.ndim == 3 else w).float()
        return OnnxEmbedder(frontend, session, l2_normalize=conf.get('l2_normalize', True), device=device,
                            batch=conf.get('onnx_batch', 8))
    return WaveformEmbedder(model, device, squeeze_channel=True, l2_normalize=conf.get('l2_normalize', True))


def _build_wespeaker_resnet34(conf, device, token):
    """WeSpeaker ResNet34 in pyannote format (what VBx's PLDA was trained for).

    conf keys:
      checkpoint: local dir or file. For the community-1 repo use its local copy plus `subfolder: embedding`;
                  for pyannote/wespeaker-voxceleb-resnet34-LM use the folder holding pytorch_model.bin.
      subfolder:  optional.
    """
    from pyannote.audio import Model
    if not conf.get('checkpoint'):
        raise ValueError("embedding.checkpoint is required for wespeaker_resnet34.")
    model = Model.from_pretrained(conf['checkpoint'], subfolder=conf.get('subfolder'),
                                  token=_resolve_token(conf, token), strict=False)
    # pyannote embedding models take [B, 1, L]
    return WaveformEmbedder(model, device, squeeze_channel=False, l2_normalize=conf.get('l2_normalize', False))


def build_embedder(conf=None, device=None, cache_dir=None, hf_token=None):
    conf = dict(conf or {})
    name = conf.get('name', DEFAULT_NAME)
    if conf.get('onnx_model') and name not in _FBANK_MODELS and name != 'redimnet2':
        raise ValueError("embedding.onnx_model is supported for %s and redimnet2, not '%s'"
                         % (sorted(_FBANK_MODELS), name))
    if name in _FBANK_MODELS:
        if conf.get('onnx_model'):
            return _build_onnx_fbank_embedder(name, conf, device)
        return _build_fbank_embedder(name, conf, device, cache_dir)
    if name == 'redimnet2':
        return _build_redimnet2(conf, device)
    if name == 'wespeaker_resnet34':
        return _build_wespeaker_resnet34(conf, device, hf_token)
    raise ValueError("Unknown embedding backend '%s'. Supported: %s" %
                     (name, sorted(list(_FBANK_MODELS) + ['redimnet2', 'wespeaker_resnet34'])))
