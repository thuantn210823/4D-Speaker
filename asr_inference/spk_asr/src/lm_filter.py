"""KenLM perplexity filter for very short ASR segments.

Runs last (after short-segment handling and overlap de-duplication). A segment whose normalized text has
fewer than `min_words` words is scored with a KenLM n-gram LM; if its perplexity is above `threshold` it is
dropped (likely a hallucination / mis-recognition of noise, laughter, crosstalk). Longer segments, empty
text and tag-only text (e.g. the "[tiếng nói ngắn]" placeholder) are never touched.

kenlm is imported only when the filter is enabled:  pip install https://github.com/kpu/kenlm/archive/master.zip
"""
import csv
import logging
import os

from .metrics import normalize

log = logging.getLogger("spk_asr")
_MODELS = {}  # path -> kenlm.Model (load once per process)


def _load(path):
    if path not in _MODELS:
        try:
            import kenlm
        except ImportError as e:
            raise ImportError("segment.lm_filter.enabled=true needs the kenlm package "
                              "(pip install https://github.com/kpu/kenlm/archive/master.zip)") from e
        if not os.path.isfile(path):
            raise FileNotFoundError(f"segment.lm_filter.model not found: {path}")
        log.info("loading KenLM %s", path)
        _MODELS[path] = kenlm.Model(path)
    return _MODELS[path]


class LMFilter:
    def __init__(self, model, min_words=3, threshold=1000.0, dry_run=False, lowercase=True, remove_punct=True,
                 tone_style="none", bos=True, eos=True, **_):
        if not model:
            raise ValueError("segment.lm_filter.model must be set to a KenLM .arpa/.bin file")
        self.lm = _load(str(model))
        self.min_words, self.threshold, self.dry_run = int(min_words), float(threshold), bool(dry_run)
        self.norm = dict(lowercase=lowercase, remove_punct=remove_punct, unicode_nfc=True, remove_tags=True,
                         tone_style=tone_style)
        self.bos, self.eos = bool(bos), bool(eos)

    @classmethod
    def from_cfg(cls, cfg):
        """cfg = segment.lm_filter (dict/DictConfig) or None -> LMFilter or None."""
        if not cfg or not cfg.get("enabled", False):
            return None
        return cls(**{k: v for k, v in dict(cfg).items() if k != "enabled"})

    def perplexity(self, norm_text):
        """Per-token perplexity incl. </s> (same definition as kenlm.Model.perplexity)."""
        n = len(norm_text.split()) + int(self.eos)
        logp10 = self.lm.score(norm_text, bos=self.bos, eos=self.eos)
        return 10.0 ** (-logp10 / max(n, 1))

    def __call__(self, items, get=lambda x: x["text"], describe=None):
        """items: STM rows (dicts) or Segment objects. Returns (kept items, score records)."""
        kept, recs = [], []
        for x in items:
            norm = normalize(get(x) or "", **self.norm)
            n = len(norm.split())
            if n == 0 or n >= self.min_words:
                kept.append(x)
                continue
            ppl = self.perplexity(norm)
            drop = ppl > self.threshold
            recs.append(dict(**(describe(x) if describe else {}), n_words=n, ppl=round(ppl, 2),
                             dropped=int(drop and not self.dry_run), text=get(x)))
            if not drop or self.dry_run:
                kept.append(x)
        return kept, recs


def save_scores(recs, path):
    """TSV of every scored (short) segment -> use it to tune the threshold (sort by ppl)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cols = ["start", "end", "speaker", "n_words", "ppl", "dropped", "text"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in sorted(recs, key=lambda r: r.get("start", 0)):
            w.writerow(r)
