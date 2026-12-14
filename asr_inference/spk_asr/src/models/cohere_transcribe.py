"""Cohere Transcribe 2.0 (model_type cohere_asr_v2, transformers >= 5.27), called exactly like
Qwen_omni_speech/tools/infer_cohere.py:

    proc  = AutoProcessor.from_pretrained(path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16).to(device)
    inputs = proc.apply_transcription_request(audios, language=lang, transcript_mode="verbatim")   # CPU
    idx = inputs["audio_chunk_index"]
    out = model.generate(**inputs.to(device, dtype=bf16), max_new_tokens=448, do_sample=False)
    texts = proc.decode(out, skip_special_tokens=True, audio_chunk_index=idx)

Mel features are computed on CPU (the extractor's cuda path is broken in transformers 5.27, and some
containers ship a stub cuFFT anyway).
"""
import logging
import sys
from typing import List

import numpy as np
import torch

from .base import BaseASR

log = logging.getLogger(__name__)
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def _guard_torchaudio():
    """transformers imports torchaudio.functional at module level when torchaudio is installed; a broken
    torchaudio (libtorchaudio.so not matching torch) would kill the processor import. Hide it: not needed here."""
    try:
        from torchaudio.functional import forced_align
        forced_align(torch.zeros(1, 2, 3).log_softmax(-1), torch.tensor([[1]], dtype=torch.int32), blank=0)
    except Exception as e:  # noqa: BLE001
        for k in [k for k in sys.modules if k == "torchaudio" or k.startswith("torchaudio.")]:
            del sys.modules[k]
        sys.modules["torchaudio"] = None
        log.warning("torchaudio unusable, hidden (%s: %s)", type(e).__name__, str(e)[:120])


class CohereTranscribe(BaseASR):
    def __init__(self, name, model_path, language="vi", transcript_mode="verbatim", device="cuda:0",
                 dtype="bfloat16", batch_size=32, max_new_tokens=448, **kwargs):
        super().__init__(name, batch_size)
        _guard_torchaudio()                       # before transformers is imported
        import transformers
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device, dtype = "cpu", "float32"
        self.processor = AutoProcessor.from_pretrained(model_path)
        if not hasattr(self.processor, "apply_transcription_request"):
            raise RuntimeError(f"transformers {transformers.__version__} has no cohere_asr_v2 processor "
                               "(apply_transcription_request); Cohere Transcribe 2.0 needs transformers >= 5.27")
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path, dtype=DTYPES[dtype]).to(device).eval()
        self.language = None if str(language).lower() == "none" else language
        self.mode, self.max_new_tokens = transcript_mode, max_new_tokens
        log.info("[%s] %s | transformers %s | language=%s mode=%s", name, type(self.model).__name__,
                 transformers.__version__, self.language, self.mode)

    def set_language(self, lang):
        if lang:
            self.language = lang

    @torch.inference_mode()
    def transcribe(self, audios: List[np.ndarray], sample_rate: int) -> List[str]:
        assert sample_rate == 16000, "Cohere Transcribe expects 16 kHz"
        audios = [np.ascontiguousarray(a, dtype=np.float32) for a in audios]
        inputs = self.processor.apply_transcription_request(audios, language=self.language,
                                                            transcript_mode=self.mode)
        idx = inputs["audio_chunk_index"]
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        texts = self.processor.decode(out, skip_special_tokens=True, audio_chunk_index=idx)
        if isinstance(texts, str):
            texts = [texts]
        return [t.strip() for t in texts]
