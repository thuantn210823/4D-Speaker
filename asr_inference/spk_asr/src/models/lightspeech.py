"""LightSpeech offline ASR (datbt7/LightSpeech), called exactly like scripts/run-ASR-GPUs.py:

    model    = instantiate(config.model)                  # lightspeech.models.recognition.LightningASR
    greedy:    hypos = model.transcribe(speeches, sample_rates)
    beam+LM:   emissions, lengths = model(speeches, sample_rates)
               hypos = searcher.transcript_offline(emissions.cpu(), lengths.cpu())
    hypo = (text, score, ...) ; text.replace("_", " ")

speeches = list of float tensors shaped (1, T) (torchaudio.load layout), sample_rates = list of ints.
"""
import copy
import logging
import os
import sys
from typing import List

import numpy as np
import torch

from .base import BaseASR

log = logging.getLogger(__name__)
PATH_KEYS = ("filepath", "lexicon", "lm", "tokenizer", "vocab")


def _abs_paths(d, root):
    if isinstance(d, dict):
        return {k: (os.path.join(root, v) if k in PATH_KEYS and isinstance(v, str) and v and not os.path.isabs(v)
                    else _abs_paths(v, root)) for k, v in d.items()}
    return d


class LightSpeechASR(BaseASR):
    def __init__(self, name, repo_dir, model, searcher=None, use_searcher=False, batch_size=8, **kwargs):
        super().__init__(name, batch_size)
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        if repo_dir not in sys.path:  # works whether lightspeech is pip-installed (-e) or only present in the repo
            sys.path.insert(0, repo_dir)
        to_dict = lambda c: OmegaConf.to_container(c) if c is not None and not isinstance(c, dict) else c
        mcfg = _abs_paths(copy.deepcopy(to_dict(model)), repo_dir)
        log.info("[%s] loading %s (%s)", name, mcfg.get("_target_"), mcfg.get("filepath"))
        self.model = instantiate(mcfg)
        if hasattr(self.model, "eval"):
            self.model.eval()
        self.searcher = None
        if use_searcher and searcher:
            self.searcher = instantiate(_abs_paths(copy.deepcopy(to_dict(searcher)), repo_dir))
            log.info("[%s] beam search + LM: %s", name, type(self.searcher).__name__)
        else:
            log.info("[%s] greedy decoding", name)

    @torch.inference_mode()
    def transcribe(self, audios: List[np.ndarray], sample_rate: int) -> List[str]:
        speeches = [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0) for a in audios]
        rates = [sample_rate] * len(speeches)
        if self.searcher is not None:
            emissions, lengths = self.model(speeches, rates)
            hypos = self.searcher.transcript_offline(emissions.to("cpu"), lengths.to("cpu"))
        else:
            hypos = self.model.transcribe(speeches, rates)
        return [str(h[0]).replace("_", " ").strip() for h in hypos]
