"""Metrics: DER (speaker segments), cpWER and tcpWER (MeetEval), plus speaker-agnostic WER/CER."""
import glob
import os
import re
import unicodedata
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

LABEL_LINE = re.compile(r"^\s*([\d.]+)\s+([\d.]+)\s+([^:\t]+?)\s*:\s*(.*)$")


# --------------------------------------------------------------------------- reference
def labels_to_ref_stm(labels_dir, pattern, suffix, out_path, channel="1"):
    """Label txt ("<start>\t<end>\t<SPK>: <text>") -> one reference STM for the whole benchmark."""
    n_files = n_seg = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for p in sorted(glob.glob(os.path.join(labels_dir, pattern))):
            uttid = os.path.splitext(os.path.basename(p))[0]
            if suffix and uttid.endswith(suffix):
                uttid = uttid[: -len(suffix)]
            n_files += 1
            for line in open(p, encoding="utf-8-sig"):
                m = LABEL_LINE.match(line)
                if not m:
                    continue
                s, e, spk, text = float(m[1]), float(m[2]), m[3].strip(), " ".join(m[4].split())
                if e > s:
                    out.write(f"{uttid} {channel} {spk} {s:.3f} {e:.3f} {text}\n")
                    n_seg += 1
    return n_files, n_seg


def read_stm(path, file_id=None):
    """STM: <file> <channel> <speaker> <start> <end> [<label>] <text>. file_id overrides column 1."""
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith(";;"):
            continue
        p = line.rstrip("\n").split(maxsplit=5)
        if len(p) < 5:
            continue
        text = p[5] if len(p) > 5 else ""
        if text.startswith("<") and ">" in text.split(maxsplit=1)[0]:   # optional <label> column, e.g. <O>
            text = text.split(maxsplit=1)[1] if len(text.split(maxsplit=1)) > 1 else ""
        rows.append(dict(file=file_id or p[0], channel=p[1], speaker=p[2], start=float(p[3]), end=float(p[4]),
                         text=text))
    return rows


def stm_dir_to_ref_stm(stm_dir, out_path):
    """Per-file reference STMs (e.g. <dataset>/stm/*.stm) -> one STM; file id = file name stem."""
    n_files = n_seg = 0
    rows = []
    for p in sorted(glob.glob(os.path.join(stm_dir, "*.stm"))):
        r = read_stm(p, file_id=os.path.splitext(os.path.basename(p))[0])
        n_files += 1
        n_seg += len(r)
        rows += r
    write_stm(rows, out_path)
    return n_files, n_seg


def write_stm(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['file']} {r['channel']} {r['speaker']} {r['start']:.3f} {r['end']:.3f} {r['text']}\n")


# --------------------------------------------------------------------------- normalization
_TONES = ["\u0300", "\u0301", "\u0309", "\u0303", "\u0323"]  # huyền sắc hỏi ngã nặng (combining)


def _tone_maps():
    """old style (hòa, khỏe, thủy) <-> new style (hoà, khoẻ, thuỷ) for oa/oe/uy at the END of a syllable."""
    old2new, new2old = {}, {}
    for v1, v2 in (("o", "a"), ("o", "e"), ("u", "y")):
        for up in (False, True):
            a, b = (v1.upper(), v2.upper()) if up else (v1, v2)
            for t in _TONES:
                old = unicodedata.normalize("NFC", a + t) + b
                new = a + unicodedata.normalize("NFC", b + t)
                old2new[old], new2old[new] = new, old
    return old2new, new2old


_OLD2NEW, _NEW2OLD = _tone_maps()


def _retone(text, mapping):
    pat = re.compile("(" + "|".join(map(re.escape, mapping)) + r")(?![^\W\d_])")  # not followed by a letter
    return pat.sub(lambda m: mapping[m.group(1)], text)


def strip_diacritics(text):
    text = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


_CJK = re.compile(r"([\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])")


def normalize(text, lowercase=True, remove_punct=True, unicode_nfc=True, remove_tags=True,
              tone_style="old", remove_diacritics=False, char_level=False):
    """Vietnamese ASR scoring normalization (applied identically to ref and hyp).
    tone_style: 'old' (hòa/khỏe/thủy) | 'new' (hoà/khoẻ/thuỷ) | 'none' — unifies tone-mark placement.
    remove_diacritics: also drop tone marks + đ->d (rarely wanted; off by default)."""
    if unicode_nfc:
        text = unicodedata.normalize("NFC", text)
    if remove_tags:
        text = re.sub(r"\[[^\]]*\]|<[^>]*>|\([^)]*\)", " ", text)
    if lowercase:
        text = text.lower()
    if tone_style == "old":
        text = _retone(text, _NEW2OLD)
    elif tone_style == "new":
        text = _retone(text, _OLD2NEW)
    if remove_diacritics:
        text = strip_diacritics(text)
    if remove_punct:  # keep letters (incl. Vietnamese diacritics), digits, spaces
        text = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    if char_level:  # Mandarin/Japanese: every CJK character is a token -> cpWER becomes cpCER
        text = _CJK.sub(r" \1 ", text)
    return " ".join(text.split())


def normalized_copy(rows, norm_cfg):
    out = []
    for r in rows:
        t = normalize(r["text"], **norm_cfg)
        if t:
            out.append({**r, "text": t})
    return out


# --------------------------------------------------------------------------- DER
FRAME = 0.01


def der_components(ref, hyp, collar=0.0):
    """ref/hyp: list of (start, end, speaker). Returns seconds: total, miss, fa, conf (md-eval style, overlap scored)."""
    end = max([e for _, e, _ in ref + hyp] + [0.0])
    n = int(np.ceil(end / FRAME)) + 1

    def mat(segs):
        spk = sorted({s[2] for s in segs}) or ["_"]
        idx = {k: i for i, k in enumerate(spk)}
        m = np.zeros((n, len(spk)), bool)
        for s, e, k in segs:
            m[int(round(s / FRAME)):int(round(e / FRAME)), idx[k]] = True
        return m

    R, H = mat(ref), mat(hyp)
    mask = np.ones(n, bool)
    if collar > 0:
        c = int(round(collar / FRAME))
        for s, e, _ in ref:
            for t in (int(round(s / FRAME)), int(round(e / FRAME))):
                mask[max(0, t - c):t + c] = False
    R, H = R[mask], H[mask]
    nr, nh = R.sum(1), H.sum(1)
    ri, hi = linear_sum_assignment(-(R.T.astype(np.int64) @ H.astype(np.int64)))
    corr = sum((R[:, i] & H[:, j]).astype(np.int64) for i, j in zip(ri, hi)) if len(ri) else np.zeros(len(R), np.int64)
    return np.array([nr.sum(), np.maximum(nr - nh, 0).sum(), np.maximum(nh - nr, 0).sum(),
                     (np.minimum(nr, nh) - corr).sum()]) * FRAME


# --------------------------------------------------------------------------- main entry
def _er(e):
    return dict(errors=int(e.errors), length=int(e.length), ins=int(e.insertions), dels=int(e.deletions),
                subs=int(e.substitutions))


def evaluate(ref_stm, hyp_stm, norm_cfg, tcp_collar=5.0, der_collar=0.0, der_ref_rttm_dir=None, tmp_dir=None,
             der_hyp_rttm_dir=None):
    """Returns (summary_dict, per_file_list)."""
    import meeteval

    ref_rows, hyp_rows = read_stm(ref_stm), read_stm(hyp_stm)
    files = sorted({r["file"] for r in hyp_rows})
    ref_rows = [r for r in ref_rows if r["file"] in set(files)]  # score only files the system produced
    missing = sorted({r["file"] for r in read_stm(ref_stm)} - set(files))

    tmp_dir = tmp_dir or os.path.dirname(hyp_stm)
    rn, hn = os.path.join(tmp_dir, "_ref_norm.stm"), os.path.join(tmp_dir, "_hyp_norm.stm")
    write_stm(normalized_copy(ref_rows, norm_cfg), rn)
    write_stm(normalized_copy(read_stm(ref_stm), norm_cfg), os.path.splitext(ref_stm)[0] + "_norm.stm")
    write_stm(normalized_copy(hyp_rows, norm_cfg), hn)

    cp = meeteval.wer.cpwer(rn, hn)
    from decimal import Decimal
    tcp = meeteval.wer.tcpwer(rn, hn, collar=Decimal(str(tcp_collar)))

    # speaker-agnostic WER/CER: all words of a file in time order, ignoring who said them
    by_file = lambda rows: {f: " ".join(r["text"] for r in sorted((x for x in rows if x["file"] == f), key=lambda x: x["start"]))
                            for f in files}
    rt, ht = by_file(read_stm(rn)), by_file(read_stm(hn))

    # DER from segment boundaries (reference = GT diarization RTTM if given, else ref STM segments)
    def rttm_segs(d, f):
        out = []
        for line in open(os.path.join(d, f + ".rttm")):
            q = line.split()
            if q and q[0] == "SPEAKER":
                out.append((float(q[3]), float(q[3]) + float(q[4]), q[7]))
        return out

    def hyp_segs(f):  # DER of the diarization system itself (its RTTM), not of the STM after ASR filtering
        if der_hyp_rttm_dir and os.path.exists(os.path.join(der_hyp_rttm_dir, f + ".rttm")):
            return rttm_segs(der_hyp_rttm_dir, f)
        return [(r["start"], r["end"], r["speaker"]) for r in hyp_rows if r["file"] == f]

    def ref_segs(f):
        if der_ref_rttm_dir:
            p = os.path.join(der_ref_rttm_dir, f + ".rttm")
            if os.path.exists(p):
                out = []
                for line in open(p):
                    q = line.split()
                    if q and q[0] == "SPEAKER":
                        out.append((float(q[3]), float(q[3]) + float(q[4]), q[7]))
                return out
        return [(r["start"], r["end"], r["speaker"]) for r in ref_rows if r["file"] == f]

    per_file, der_acc = [], np.zeros(4)
    wer_acc, cer_acc = defaultdict(int), defaultdict(int)
    for f in files:
        d = der_components(ref_segs(f), hyp_segs(f), der_collar)
        der_acc += d
        w = meeteval.wer.siso_word_error_rate(rt.get(f, ""), ht.get(f, ""))
        c = meeteval.wer.siso_character_error_rate(rt.get(f, "").replace(" ", ""), ht.get(f, "").replace(" ", "")) \
            if hasattr(meeteval.wer, "siso_character_error_rate") else None
        for acc, e in ((wer_acc, w), (cer_acc, c)):
            if e is not None:
                acc["errors"] += e.errors; acc["length"] += e.length
        pf = dict(file=f, DER=100 * d[1:].sum() / d[0] if d[0] else None,
                  cpWER=100 * cp[f].error_rate if f in cp else None,
                  tcpWER=100 * tcp[f].error_rate if f in tcp else None,
                  WER=100 * w.error_rate if w.length else None,
                  ref_words=int(cp[f].length) if f in cp else 0)
        per_file.append(pf)

    cpa, tcpa = meeteval.wer.combine_error_rates(cp), meeteval.wer.combine_error_rates(tcp)
    t, ms, fa, cs = der_acc
    summary = dict(
        files=len(files), missing_files=len(missing),
        DER=100 * (ms + fa + cs) / t, MS=100 * ms / t, FA=100 * fa / t, CS=100 * cs / t,
        cpWER=100 * cpa.error_rate, tcpWER=100 * tcpa.error_rate,
        WER=100 * wer_acc["errors"] / max(wer_acc["length"], 1),
        CER=100 * cer_acc["errors"] / max(cer_acc["length"], 1) if cer_acc else None,
        ref_words=int(cpa.length),
        cp_ins=int(cpa.insertions), cp_del=int(cpa.deletions), cp_sub=int(cpa.substitutions),
        missed_speaker=int(getattr(cpa, "missed_speaker", 0)), falarm_speaker=int(getattr(cpa, "falarm_speaker", 0)),
    )
    for p in (rn, hn):
        os.remove(p)
    return summary, per_file, missing
