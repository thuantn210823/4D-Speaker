"""Repetition (looping) hallucination filter: "dạ dạ dạ dạ dạ", "đáo đáo đáo đáo", "cảm ơn cảm ơn cảm ơn ...".

A loop = the same n-gram (n = 1..max_ngram words) repeated back-to-back at least min_repeats times
(min_repeats_ngram for n >= 2). Words are compared after normalization (case, punctuation, tags ignored).

action (per segment that has at least one loop):
  auto      the whole sentence is loops (fewer than min_other_words words outside them) -> drop the segment;
            the loop is only part of the sentence -> remove just the hallucinated part (collapse)
  drop      drop any segment with a loop
  collapse  never drop; only remove the hallucinated parts
Collapse keeps keep_copies copies of the repeated unit: 1 (default) "nhé, cảm ơn cảm ơn cảm ơn cảm ơn" ->
"nhé, cảm ơn" (one copy is usually real speech); 0 removes the whole loop -> "nhé,".
Whole original tokens are removed, so the remaining text keeps its case and punctuation.
"""
import csv
import os

from .metrics import normalize

ACTIONS = ("auto", "drop", "collapse")


class RepeatFilter:
    def __init__(self, max_ngram=4, min_repeats=4, min_repeats_ngram=3, action="auto", min_other_words=1,
                 keep_copies=1, **_):
        if action not in ACTIONS:
            raise ValueError(f"segment.repeat_filter.action must be one of {ACTIONS}, got {action!r}")
        self.max_ngram, self.min1, self.minn = int(max_ngram), int(min_repeats), int(min_repeats_ngram)
        self.action, self.min_other, self.keep_copies = action, int(min_other_words), max(0, int(keep_copies))

    @classmethod
    def from_cfg(cls, cfg):
        if not cfg or not cfg.get("enabled", False):
            return None
        return cls(**{k: v for k, v in dict(cfg).items() if k != "enabled"})

    def find_loops(self, words):
        """-> list of (start, n, k): words[start:start+n] repeated k times. Greedy left to right; at each
        position the n covering the most words wins (smallest n on ties, so 'dạ dạ dạ dạ' is n=1, k=4)."""
        loops, i, L = [], 0, len(words)
        while i < L:
            best = None
            for n in range(1, self.max_ngram + 1):
                if i + 2 * n > L:
                    break
                k = 1
                while i + (k + 1) * n <= L and words[i + k * n:i + (k + 1) * n] == words[i:i + n]:
                    k += 1
                if k >= (self.min1 if n == 1 else self.minn) and (best is None or k * n > best[1] * best[2]):
                    best = (i, n, k)
            if best:
                loops.append(best)
                i += best[1] * best[2]
            else:
                i += 1
        return loops

    def process(self, text):
        """-> (new_text or None if the segment is dropped, record dict or None if no loop)."""
        toks = (text or "").split()
        words, owner = [], []  # normalized words and the original token each comes from
        for t_i, t in enumerate(toks):
            for w in normalize(t).split():
                words.append(w)
                owner.append(t_i)
        loops = self.find_loops(words)
        if not loops:
            return text, None
        covered = sum(n * k for _, n, k in loops)
        other = len(words) - covered  # words outside every loop
        drop = self.action == "drop" or (self.action == "auto" and other < self.min_other)
        rec = dict(n_words=len(words), loop_words=covered, other_words=other,
                   loops=" | ".join(f"{' '.join(words[s:s + n])} x{k}" for s, n, k in loops),
                   action="drop" if drop else "collapse", text=text)
        if drop:
            return None, rec
        removed = set()
        for s, n, k in loops:  # drop the extra copies
            removed.update(range(s + self.keep_copies * n, s + k * n))
        gone_tok = {owner[j] for j in removed} - {owner[j] for j in range(len(words)) if j not in removed}
        new = " ".join(t for t_i, t in enumerate(toks) if t_i not in gone_tok)
        if not normalize(new):  # nothing left (keep_copies=0 on a pure loop)
            rec["action"] = "drop"
            return None, rec
        rec["new_text"] = new
        return new, rec

    def __call__(self, items, get=lambda x: x["text"], set_=None, describe=None):
        """items: STM rows (dicts) or Segment objects. Returns (kept items, records of changed ones)."""
        set_ = set_ or (lambda x, t: x.__setitem__("text", t))
        kept, recs = [], []
        for x in items:
            new, rec = self.process(get(x))
            if rec is None:
                kept.append(x)
                continue
            recs.append(dict(**(describe(x) if describe else {}), **rec))
            if new is not None:
                set_(x, new)
                kept.append(x)
        return kept, recs


def stats(recs):
    d = sum(r["action"] == "drop" for r in recs)
    return f"repeat: -{d} dropped, {len(recs) - d} collapsed"


def save_report(recs, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cols = ["start", "end", "speaker", "n_words", "loop_words", "other_words", "loops", "action", "text", "new_text"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in sorted(recs, key=lambda r: r.get("start", 0)):
            w.writerow(r)
