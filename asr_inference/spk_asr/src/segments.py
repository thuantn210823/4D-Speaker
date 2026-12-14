from dataclasses import dataclass
from typing import List


@dataclass
class Segment:
    start: float
    end: float
    speaker: str
    text: str = ""

    @property
    def dur(self):
        return self.end - self.start


def read_rttm(path) -> List[Segment]:
    segs = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                s, d = float(p[3]), float(p[4])
                segs.append(Segment(s, s + d, p[7]))
    return sorted(segs, key=lambda x: (x.start, x.end))


def merge_same_speaker(segs: List[Segment], gap: float, max_dur: float, across_others: bool = False) -> List[Segment]:
    """Merge segments of the same speaker when the silence between them is < gap and the merged
    segment stays <= max_dur. With across_others=False (default) a merge is skipped if another
    speaker talks inside that gap (otherwise the crop would contain the other person's turn)."""
    if gap <= 0:
        return segs
    segs = sorted(segs, key=lambda x: (x.start, x.end))
    out, last = [], {}
    for s in segs:
        prev = last.get(s.speaker)
        ok = prev is not None and s.start - prev.end < gap and max(prev.end, s.end) - prev.start <= max_dur
        if ok and not across_others:
            ok = not any(o.speaker != s.speaker and o.start < s.start and o.end > prev.end for o in segs)
        if ok:
            prev.end = max(prev.end, s.end)
        else:
            prev = Segment(s.start, s.end, s.speaker)
            out.append(prev)
            last[s.speaker] = prev
    return sorted(out, key=lambda x: (x.start, x.end))


def split_long(segs: List[Segment], max_dur: float) -> List[Segment]:
    out = []
    for s in segs:
        if s.dur <= max_dur:
            out.append(s)
            continue
        n = int(-(-s.dur // max_dur))  # ceil
        step = s.dur / n
        out += [Segment(s.start + i * step, s.start + (i + 1) * step, s.speaker) for i in range(n)]
    return out
