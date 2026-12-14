"""Fuzzy Vietnamese syllable matching + local alignment, used to detect content repeated in two
overlapping segments (ASR hears the same words on both speakers' crops).

Two syllables "match" when:
  * identical after normalization, or
  * identical after removing diacritics (năm = nam, tám = tam), or
  * diacritic-free forms differ by at most `max_edit` characters, share the first character and both
    have >= `min_len` characters (tám ~ tán, nghiệp ~ nghiệm) — catches typical ASR near-misses.
"""
import unicodedata
from functools import lru_cache


@lru_cache(maxsize=200000)
def strip_diacritics(s: str) -> str:
    s = unicodedata.normalize("NFD", s).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower()


def _lev(a, b, cap):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


@lru_cache(maxsize=200000)
def syllable_match(a: str, b: str, max_edit: int = 1, min_len: int = 3) -> bool:
    if a == b:
        return True
    sa, sb = strip_diacritics(a), strip_diacritics(b)
    if sa == sb:
        return True
    if max_edit > 0 and min(len(sa), len(sb)) >= min_len and sa[:1] == sb[:1]:
        return _lev(sa, sb, max_edit) <= max_edit
    return False


def local_align(x, y, match=2.0, mismatch=-1.0, gap=-1.0, **kw):
    """Smith-Waterman on syllable lists with fuzzy equality.
    Returns (n_matched, (x_start, x_end), (y_start, y_end)) of the best local alignment (end exclusive)."""
    n, m = len(x), len(y)
    if not n or not m:
        return 0, (0, 0), (0, 0)
    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    best, bi, bj = 0.0, 0, 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if syllable_match(x[i - 1], y[j - 1], **kw) else mismatch
            H[i][j] = max(0.0, H[i - 1][j - 1] + s, H[i - 1][j] + gap, H[i][j - 1] + gap)
            if H[i][j] > best:
                best, bi, bj = H[i][j], i, j
    # traceback
    i, j, matched = bi, bj, 0
    while i > 0 and j > 0 and H[i][j] > 0:
        s = match if syllable_match(x[i - 1], y[j - 1], **kw) else mismatch
        if abs(H[i][j] - (H[i - 1][j - 1] + s)) < 1e-9:
            matched += s == match
            i, j = i - 1, j - 1
        elif abs(H[i][j] - (H[i - 1][j] + gap)) < 1e-9:
            i -= 1
        else:
            j -= 1
    return matched, (i, bi), (j, bj)
