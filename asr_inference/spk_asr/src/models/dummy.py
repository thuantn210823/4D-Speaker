from .base import BaseASR


class DummyASR(BaseASR):
    def transcribe(self, audios, sample_rate):
        return [f"dummy {len(a) / sample_rate:.2f}s" for a in audios]
