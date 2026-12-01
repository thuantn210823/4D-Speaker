# Pluggable overlap-detection (segmentation) backends.
#
# A backend returns a pyannote `Inference` configured with skip_aggregation=True, whose output
# on {'waveform': [1, T], 'sample_rate': fs} is a SlidingWindowFeature [chunks, frames, K]
# of binary/soft local-speaker activity. `post_process` / `count` in the pipeline consume that.
#
# Config:
#   overlap:
#     name: segmentation3 | pyannote
#     model: /local/path/or/hf-id       # optional (defaults below)
#     subfolder: segmentation           # optional
#
#   segmentation3 (default, legacy): pyannote/segmentation-3.0
#   pyannote: pyannote/speaker-diarization-community-1, subfolder "segmentation"
#             (use a local copy of that repo via `model:` to run offline)

import os

DEFAULTS = {
    'segmentation3': {'model': 'pyannote/segmentation-3.0', 'subfolder': None},
    'pyannote': {'model': 'pyannote/speaker-diarization-community-1', 'subfolder': 'segmentation'},
}
DEFAULT_NAME = 'segmentation3'


def build_overlap_detector(conf=None, device=None, hf_token=None, batch_size=32):
    from pyannote.audio import Inference, Model

    conf = dict(conf or {})
    name = conf.get('name', DEFAULT_NAME)
    if name not in DEFAULTS:
        raise ValueError("Unknown overlap backend '%s'. Supported: %s" % (name, sorted(DEFAULTS)))
    model_id = conf.get('model', DEFAULTS[name]['model'])
    subfolder = conf.get('subfolder', DEFAULTS[name]['subfolder'])
    token = hf_token or conf.get('hf_token') or os.environ.get('HF_TOKEN')

    model = Model.from_pretrained(model_id, subfolder=subfolder, token=token, strict=False)
    duration = model.specifications.duration
    return Inference(
        model,
        duration=duration,
        step=conf.get('step_ratio', 0.1) * duration,
        skip_aggregation=True,
        batch_size=conf.get('batch_size', batch_size),
        device=device,
    )


def needs_hf_token(conf=None):
    """True when the configured model is not a local path (so a token may be needed)."""
    conf = dict(conf or {})
    name = conf.get('name', DEFAULT_NAME)
    model_id = conf.get('model', DEFAULTS.get(name, DEFAULTS[DEFAULT_NAME])['model'])
    return not os.path.exists(model_id)
