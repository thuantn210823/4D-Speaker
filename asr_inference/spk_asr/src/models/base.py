from abc import ABC, abstractmethod
from typing import List

import numpy as np


class BaseASR(ABC):
    """Every ASR backend implements this. Add a new model = new class + new yaml in configs/asr-models/."""

    def __init__(self, name: str, batch_size: int = 8, **kwargs):
        self.name = name
        self.batch_size = batch_size

    def set_language(self, lang):
        """Called once per dataset. Default: ignore (model decides / prompt fixed)."""
        self.language = lang

    @abstractmethod
    def transcribe(self, audios: List[np.ndarray], sample_rate: int) -> List[str]:
        """audios: list of mono float32 arrays at `sample_rate`. Returns one string per input."""
