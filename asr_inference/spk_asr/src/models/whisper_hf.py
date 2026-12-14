import logging
from typing import List, Optional, Sequence

import numpy as np
import torch

from .base import BaseASR

log = logging.getLogger(__name__)
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "module"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def _match_prefix(sd, model_keys, prefixes: Sequence[str]):
    """Strip the prefix (or repeated prefixes) that gives the largest overlap with the model's keys."""
    best, best_hit = sd, len(set(sd) & model_keys)
    for p in prefixes:
        cand = sd
        for _ in range(3):  # handle e.g. "model.model.encoder..." from Lightning wrappers
            if not any(k.startswith(p) for k in cand):
                break
            cand = {(k[len(p):] if k.startswith(p) else k): v for k, v in cand.items()}
            hit = len(set(cand) & model_keys)
            if hit > best_hit:
                best, best_hit = cand, hit
    return best, best_hit


class WhisperHF(BaseASR):
    def __init__(self, name, pretrained_dir, ckpt_path: Optional[str] = None,
                 ckpt_strip_prefixes=("model.",), strict=False, device="cuda", dtype="float16",
                 batch_size=16, generate=None, **kwargs):
        super().__init__(name, batch_size)
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if device.startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA not available, falling back to CPU/float32")
            device, dtype = "cpu", "float32"
        self.device, self.dtype = torch.device(device), DTYPES[dtype]

        self.processor = WhisperProcessor.from_pretrained(pretrained_dir)
        self.model = WhisperForConditionalGeneration.from_pretrained(pretrained_dir, torch_dtype=torch.float32)

        if ckpt_path:
            log.info("loading fine-tuned weights: %s", ckpt_path)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = _extract_state_dict(ckpt)
            model_keys = set(self.model.state_dict())
            sd, hit = _match_prefix(sd, model_keys, list(ckpt_strip_prefixes) + [""])
            if hit == 0:
                raise RuntimeError(f"No key of {ckpt_path} matches the model. Sample keys: {list(sd)[:5]}")
            res = self.model.load_state_dict(sd, strict=strict)
            log.info("ckpt keys matched %d/%d | missing=%d unexpected=%d",
                     hit, len(model_keys), len(res.missing_keys), len(res.unexpected_keys))
            if res.missing_keys:
                log.warning("missing (first 10): %s", res.missing_keys[:10])
            if res.unexpected_keys:
                log.warning("unexpected (first 10): %s", res.unexpected_keys[:10])

        self.model.to(self.device, dtype=self.dtype).eval()
        self.gen_kwargs = dict(generate or {})

    def set_language(self, lang):
        if lang:
            self.gen_kwargs["language"] = lang
            log.info("[%s] language=%s", self.name, lang)

    @torch.inference_mode()
    def transcribe(self, audios: List[np.ndarray], sample_rate: int) -> List[str]:
        feats = self.processor.feature_extractor(
            audios, sampling_rate=sample_rate, return_tensors="pt", return_attention_mask=True)
        out = self.model.generate(
            input_features=feats.input_features.to(self.device, self.dtype),
            attention_mask=feats.attention_mask.to(self.device),
            **self.gen_kwargs,
        )
        return [t.strip() for t in self.processor.batch_decode(out, skip_special_tokens=True)]
