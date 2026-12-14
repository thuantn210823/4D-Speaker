"""Pre-decode overlap resolution on diarization segments.

Goal: no stretch of audio is decoded for two speakers (which makes ASR emit the same sentence twice).
For every pair of segments of DIFFERENT speakers that overlap:
  * dominant = the longer of the two segments (dominance="local"), or the speaker with more total
    talk time in the file (dominance="global"); ties -> the one that starts first.
  * the minor segment is dropped as a backchannel if it is short (<= backchannel_max_dur) and mostly
    covered by the dominant one (overlap / own length >= backchannel_cover);
  * otherwise the overlapping part is cut out of the minor segment (it can only lose its head or tail,
    or disappear when fully covered); leftover pieces shorter than min_keep are dropped.
Repeated until no cross-speaker overlap remains.
"""
from collections import defaultdict
from typing import List

from .segments import Segment


def resolve_overlaps(segs: List[Segment], dominance="local", backchannel_max_dur=1.0, backchannel_cover=0.8,
                     min_keep=0.3, partial="text_check", eps=1e-6):
    """partial: what to do with a PARTIAL overlap (e.g. A[1,3], B[2,4]) before decoding:
         "trim"       -> cut the overlap out of the minor segment now
         "text_check" -> keep both; decide after ASR with dedup_partial_overlaps() (same words -> drop)."""
    segs = sorted((Segment(s.start, s.end, s.speaker) for s in segs), key=lambda x: (x.start, x.end))
    total = defaultdict(float)
    for s in segs:
        total[s.speaker] += s.dur
    stats = dict(backchannel=0, covered=0, trimmed=0, dropped_short=0)

    def weight(s):
        return s.dur if dominance == "local" else total[s.speaker]

    changed, guard = True, 0
    while changed and guard < 100000:
        changed, guard = False, guard + 1
        for i, a in enumerate(segs):
            for b in segs[i + 1:]:
                if b.start >= a.end - eps:
                    break
                if a.speaker == b.speaker or min(a.end, b.end) - max(a.start, b.start) <= eps:
                    continue
                wa, wb = weight(a), weight(b)
                major, minor = (a, b) if (wa > wb + eps or (abs(wa - wb) <= eps and a.start <= b.start)) else (b, a)
                ov = min(a.end, b.end) - max(a.start, b.start)
                if minor.dur <= backchannel_max_dur + eps and ov / max(minor.dur, eps) >= backchannel_cover - eps:
                    segs.remove(minor); stats["backchannel"] += 1
                elif major.start <= minor.start + eps and major.end >= minor.end - eps:
                    segs.remove(minor); stats["covered"] += 1
                elif partial == "text_check":
                    continue                      # handled after decoding
                else:
                    pieces = [p for p in ((minor.start, major.start), (major.end, minor.end)) if p[1] - p[0] > eps]
                    segs.remove(minor)
                    for st, en in pieces:
                        if en - st >= min_keep - eps:
                            segs.append(Segment(st, en, minor.speaker))
                        else:
                            stats["dropped_short"] += 1
                    stats["trimmed"] += 1
                segs.sort(key=lambda x: (x.start, x.end))
                changed = True
                break
            if changed:
                break
    return segs, stats


# --------------------------------------------------------------------------- after decoding
def _words(text):
    from .metrics import normalize
    return normalize(text, remove_tags=True).split()


def _dup_words(tail, head, threshold):
    """Longest run of words shared by the end of `tail` and the start of `head` (difflib, contiguous).
    Returns (is_duplicate, n_matched)."""
    import difflib
    if not tail or not head:
        return False, 0
    m = difflib.SequenceMatcher(None, tail, head, autojunk=False).find_longest_match(0, len(tail), 0, len(head))
    ratio = m.size / max(1, min(len(tail), len(head)))
    return ratio >= threshold and m.size >= 1, m.size


def dedup_partial_overlaps(segs: List[Segment], dominance="local", threshold=0.5, slack_words=2,
                           action="drop_segment", eps=1e-6):
    """For A[1,3] / B[2,4]-style partial overlaps of different speakers (after ASR):
    compare the words A said in the overlap (end of A) with the words B said there (start of B).
    The number of words in the overlap is estimated from the overlap share of each segment (+ slack).
    Same content  -> the minor speaker's segment is dropped (action="drop_segment") or only its
                     duplicated words are removed (action="drop_words").
    Different     -> both kept (real simultaneous speech)."""
    segs = sorted(segs, key=lambda x: (x.start, x.end))
    total = defaultdict(float)
    for s in segs:
        total[s.speaker] += s.dur
    weight = (lambda s: s.dur) if dominance == "local" else (lambda s: total[s.speaker])
    drop, stats = set(), dict(dup_dropped=0, dup_words_removed=0, kept_different=0)
    for i, a in enumerate(segs):
        for j in range(i + 1, len(segs)):
            b = segs[j]
            if b.start >= a.end - eps:
                break
            if a.speaker == b.speaker or i in drop or j in drop:
                continue
            ov = min(a.end, b.end) - max(a.start, b.start)
            if ov <= eps:
                continue
            wa, wb = _words(a.text), _words(b.text)
            ka = min(len(wa), max(1, round(len(wa) * ov / max(a.dur, eps))) + slack_words)
            kb = min(len(wb), max(1, round(len(wb) * ov / max(b.dur, eps))) + slack_words)
            # earlier-starting segment contributes its tail, the other its head
            first, second, kf, ks = (a, b, ka, kb) if a.start <= b.start else (b, a, kb, ka)
            tail, head = _words(first.text)[-kf:], _words(second.text)[:ks]
            dup, n = _dup_words(tail, head, threshold)
            if not dup:
                stats["kept_different"] += 1
                continue
            minor_idx = j if (weight(a) > weight(b) + eps or (abs(weight(a) - weight(b)) <= eps)) else i
            minor = segs[minor_idx]
            if action == "drop_words":
                w = minor.text.split()
                minor.text = " ".join(w[:-n] if minor is first else w[n:])  # remove duplicated edge words
                stats["dup_words_removed"] += n
                if not minor.text.strip():
                    drop.add(minor_idx)
            else:
                drop.add(minor_idx)
                stats["dup_dropped"] += 1
    return [s for k, s in enumerate(segs) if k not in drop], stats
