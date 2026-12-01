# Pluggable voice-activity-detection backends.
#
# A VAD is callable as  vad(wav[1, T] float tensor @16 kHz) -> [[start_s, end_s], ...]
# and also offers vad.from_file(path) (used by the staged recipe).
#
# Config:
#   vad:
#     name: fsmn | silero
#     model_dir: /local/fsmn_vad_dir     # fsmn: local modelscope dir (omit to download)
#     onnx: false                        # silero: load_silero_vad(onnx=...)
#     threshold, min_speech_duration_ms, max_speech_duration_s,
#     min_silence_duration_ms, speech_pad_ms     # silero: passed to get_speech_timestamps

import torch

from speakerlab.utils.utils import silent_print, download_model_from_modelscope
from speakerlab.utils.fileio import load_audio

DEFAULT_NAME = 'fsmn'
FS = 16000

_FSMN_ID = 'iic/speech_fsmn_vad_zh-cn-16k-common-pytorch'
_FSMN_REV = 'v2.0.4'

_SILERO_KEYS = ('threshold', 'min_speech_duration_ms', 'max_speech_duration_s',
                'min_silence_duration_ms', 'speech_pad_ms')


class VAD:
    sample_rate = FS

    def __call__(self, wav):
        raise NotImplementedError

    def from_file(self, path):
        return self(load_audio(path, obj_fs=FS))


class FsmnVAD(VAD):
    """FSMN VAD from modelscope (original 3D-Speaker behaviour)."""

    def __init__(self, device=None, cache_dir=None, model_dir=None):
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
        if model_dir is None:
            model_dir = download_model_from_modelscope(_FSMN_ID, _FSMN_REV, cache_dir)
        if device is None:
            dev = 'cpu'
        else:
            dev = '%s:%s' % (device.type, device.index) if device.index else device.type
        with silent_print():
            self.pipeline = pipeline(task=Tasks.voice_activity_detection, model=model_dir,
                                     device=dev, disable_pbar=True, disable_update=True)

    @staticmethod
    def _to_seconds(result):
        return [[t[0] / 1000, t[1] / 1000] for t in result[0]['value']]

    def __call__(self, wav):
        return self._to_seconds(self.pipeline(wav[0]))

    def from_file(self, path):
        # 16 kHz files: pass the path as the original recipe did. Other rates (e.g. 8 kHz): resample first.
        try:
            import soundfile as sf
            fs = sf.info(path).samplerate
        except Exception:
            fs = None
        if fs is not None and fs != FS:
            return self(load_audio(path, obj_fs=FS))
        return self._to_seconds(self.pipeline(path))


class SileroVAD(VAD):
    """Silero VAD via the `silero-vad` package: load_silero_vad + get_speech_timestamps."""

    def __init__(self, onnx=False, **kwargs):
        try:
            from silero_vad import load_silero_vad, get_speech_timestamps
        except ImportError:
            raise ImportError('Package "silero-vad" not found. Install it with "pip install silero-vad".')
        unknown = set(kwargs) - set(_SILERO_KEYS)
        if unknown:
            raise ValueError('Unknown silero vad options: %s (supported: %s)' % (sorted(unknown), _SILERO_KEYS))
        self._get_speech_timestamps = get_speech_timestamps
        self.model = load_silero_vad(onnx=onnx)
        self.kwargs = kwargs

    def __call__(self, wav):
        ts = self._get_speech_timestamps(wav[0].float().cpu(), self.model, sampling_rate=FS,
                                         return_seconds=True, **self.kwargs)
        return [[t['start'], t['end']] for t in ts]


def build_vad(conf=None, device=None, cache_dir=None):
    conf = dict(conf or {})
    name = conf.pop('name', DEFAULT_NAME)
    if name == 'fsmn':
        return FsmnVAD(device, cache_dir, conf.get('model_dir'))
    if name == 'silero':
        onnx = conf.pop('onnx', False)
        return SileroVAD(onnx=onnx, **conf)
    raise ValueError("Unknown VAD backend '%s'. Supported: ['fsmn', 'silero']" % name)
