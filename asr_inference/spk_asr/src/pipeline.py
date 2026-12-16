"""Shared ASR loop: (wav, RTTM) pairs -> per-file STM. Used by run_asr.py and run_matrix.py."""
import glob
import logging
import os
import time

import numpy as np
import soundfile as sf

from .overlap import dedup_partial_overlaps, resolve_overlaps
from .segments import merge_same_speaker, read_rttm, split_long
from .stm import write_stm
from .lm_filter import LMFilter, save_scores
from .repeat_filter import RepeatFilter, save_report as save_rep_report, stats as rep_stats
from .script_filter import ScriptFilter, save_report as save_sc_report, stats as sc_stats

log = logging.getLogger("spk_asr")
DIAR_SIDECAR = "_diar_rttm_dir.txt"   # remembers which RTTM dir produced the segments (used for DER)


def load_audio(path, sr):
    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:  # scipy instead of torchaudio (torchaudio may be broken on custom torch builds)
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, file_sr)
        wav = resample_poly(wav, sr // g, file_sr // g).astype("float32")
    return wav


def pair_files(audio_dir, rttm_dir, audio_ext=".wav", files=None):
    """Directory mode: pair <audio_dir>/<id><audio_ext> with <rttm_dir>/<id>.rttm.
    Single-file mode: audio_dir and rttm_dir are both files -> one pair, id = audio file stem
    (the RTTM file name does not matter)."""
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    if os.path.isfile(audio_dir) or os.path.isfile(rttm_dir):
        for p, what in ((audio_dir, "audio"), (rttm_dir, "rttm")):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"single-file mode: {what} file not found: {p} "
                                        "(give both data.wav and data.rttm as files)")
        uttid = stem(audio_dir)
        return [uttid], {uttid: audio_dir}, {uttid: rttm_dir}
    def existing(pattern):  # glob also returns broken symlinks -> report and skip them
        out = {}
        for p in glob.glob(pattern):
            if os.path.exists(p):
                out[stem(p)] = p
            else:
                log.error("broken symlink / unreadable, skipped: %s -> %s", p, os.path.realpath(p))
        return out

    wavs = existing(os.path.join(audio_dir, "*" + audio_ext))
    rttms = existing(os.path.join(rttm_dir, "*.rttm"))
    ids = sorted(set(wavs) & set(rttms))
    if files:
        ids = [i for i in ids if i in set(files)]
    for miss, what in ((set(wavs) - set(rttms), "wav without rttm"), (set(rttms) - set(wavs), "rttm without wav")):
        if miss:
            log.warning("%d %s (skipped): %s", len(miss), what, sorted(miss)[:10])
    return ids, wavs, rttms


APPROACHES = ("A1", "A2", "A3")
SHORT_ACTIONS = ("placeholder", "drop", "decode")


def transcribe_set(model, audio_dir, rttm_dir, stm_dir, seg, sr=16000, audio_ext=".wav", files=None,
                   overwrite=False, channel="1", write_empty=False, tag="", approach="custom", match=None,
                   write_sidecar=True):
    """seg: object/dict with merge_gap, max_dur, min_dur, pad. Returns number of files transcribed.
    approach: A1 keep | A2 drop the shorter segment of a duplicated head/tail overlap | A3 delete only the
    duplicated words (same code as run_overlap_bench.py) | custom = the segment.overlap.* settings."""
    ids, wavs, rttms = pair_files(audio_dir, rttm_dir, audio_ext, files)
    if not ids:
        log.warning("%s no (wav, rttm) pair in %s / %s", tag, audio_dir, rttm_dir)
        return 0
    os.makedirs(stm_dir, exist_ok=True)
    sidecar = os.path.join(stm_dir, DIAR_SIDECAR)
    if not write_sidecar:  # plain output dir (transcribe.py): only <id>.stm / <id>.txt
        pass
    elif os.path.isdir(rttm_dir):
        with open(sidecar, "w") as f:
            f.write(os.path.abspath(rttm_dir) + "\n")
    elif os.path.exists(sidecar):  # single-file mode: DER falls back to the STM segments
        os.remove(sidecar)
    short_action = seg.get("short_action", "placeholder")
    if short_action not in SHORT_ACTIONS:
        raise ValueError(f"segment.short_action must be one of {SHORT_ACTIONS}, got {short_action!r}")
    lm_cfg = seg.get("lm_filter") or {}
    lm = LMFilter.from_cfg(lm_cfg)  # KenLM perplexity filter for < min_words segments (runs last), or None
    rep_cfg = seg.get("repeat_filter") or {}
    rep = RepeatFilter.from_cfg(rep_cfg)  # looping hallucinations ("dạ dạ dạ dạ"), right after ASR, or None
    sc_cfg = seg.get("script_filter") or {}
    sc = ScriptFilter.from_cfg(sc_cfg)  # non-Vietnamese/English text (e.g. Chinese), first after ASR, or None
    todo_ids = [u for u in ids if overwrite or not os.path.exists(os.path.join(stm_dir, u + ".stm"))]
    log.info("%s %d files (%d already done) -> %s", tag, len(ids), len(ids) - len(todo_ids), stm_dir)
    bs = model.batch_size
    for k, uttid in enumerate(todo_ids, 1):
        t0 = time.time()
        audio = load_audio(wavs[uttid], sr)
        segs = read_rttm(rttms[uttid])
        n_raw = len(segs)
        ov = (seg.get("overlap") or {}) if approach not in APPROACHES else {}   # A1/A2/A3: no pre-decode resolution
        ov_msg = ""
        if ov.get("enabled", False):
            segs, st = resolve_overlaps(segs, ov.get("dominance", "local"), ov.get("backchannel_max_dur", 1.0),
                                        ov.get("backchannel_cover", 0.8), ov.get("min_keep", 0.3),
                                        ov.get("partial", "text_check"))
            ov_msg = f" | overlap: bc -{st['backchannel']}, covered -{st['covered']}, trimmed {st['trimmed']}"
            if ov.get("save_rttm", True):  # resolved diarization actually used for decoding (for inspection)
                d = os.path.join(stm_dir, "_rttm_resolved")
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, uttid + ".rttm"), "w") as f:
                    for x in segs:
                        f.write(f"SPEAKER {uttid} 1 {x.start:.3f} {x.dur:.3f} <NA> <NA> {x.speaker} <NA> <NA>\n")
        segs = merge_same_speaker(segs, seg["merge_gap"], seg.get("merge_max_dur", seg["max_dur"]),
                                  seg.get("merge_across_others", False))
        segs = split_long(segs, seg["max_dur"])
        # segments shorter than min_dur: placeholder text | dropped from the output | decoded anyway
        is_short = lambda s: s.dur < seg["min_dur"] - 1e-6
        n_short = sum(map(is_short, segs))
        if short_action == "drop":
            segs = [s for s in segs if not is_short(s)]
        if short_action == "decode":
            todo = list(segs)
        else:
            todo = [s for s in segs if not is_short(s)]
        if short_action == "placeholder":
            short_text = seg.get("short_text") or ""
            for s in segs:  # fixed placeholder (removed by remove_tags when scoring)
                if is_short(s):
                    s.text = short_text
        pad = seg["pad"]
        crops = [audio[max(0, int((s.start - pad) * sr)):int((s.end + pad) * sr)] for s in todo]
        order = np.argsort([len(c) for c in crops])  # similar lengths per batch
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            for i, t in zip(idx, model.transcribe([crops[i] for i in idx], sr)):
                todo[i].text = t
        rep_msg = ""
        if sc:
            segs, srecs = sc(segs, get=lambda x: x.text, set_=lambda x, t: setattr(x, "text", t),
                             describe=lambda x: dict(start=x.start, end=x.end, speaker=x.speaker))
            rep_msg += " | " + sc_stats(srecs)
            if sc_cfg.get("save_report", False):
                save_sc_report(srecs, os.path.join(stm_dir, "_script_filter", uttid + ".tsv"))
        if rep:
            segs, rrecs = rep(segs, get=lambda x: x.text, set_=lambda x, t: setattr(x, "text", t),
                              describe=lambda x: dict(start=x.start, end=x.end, speaker=x.speaker))
            rep_msg += " | " + rep_stats(rrecs)
            if rep_cfg.get("save_report", False):
                save_rep_report(rrecs, os.path.join(stm_dir, "_repeat_filter", uttid + ".tsv"))
        if ov.get("enabled", False) and ov.get("partial", "text_check") == "text_check":
            segs, st = dedup_partial_overlaps(segs, ov.get("dominance", "local"), ov.get("dup_threshold", 0.5),
                                              ov.get("dup_slack_words", 2), ov.get("dup_action", "drop_segment"))
            ov_msg += f", partial-dup -{st['dup_dropped']} (words -{st['dup_words_removed']}), kept {st['kept_different']}"
        if approach in APPROACHES:
            from .metrics import write_stm as write_rows
            from .overlap_bench import apply_methods, find_events
            rows = [dict(file=uttid, channel=channel, speaker=x.speaker, start=x.start, end=x.end, text=x.text)
                    for x in segs]
            srt, ev = find_events(rows)
            outs, dec = apply_methods(srt, ev, dict(match))
            rows = [r for r in outs[approach] if write_empty or r["text"].strip()]
            if lm:
                rows, recs = lm(rows, describe=lambda r: dict(start=r["start"], end=r["end"], speaker=r["speaker"]))
            write_rows(rows, os.path.join(stm_dir, uttid + ".stm"))
            ov_msg = f" | {approach}: {len(ev)} head/tail overlaps, {sum(d['is_dup'] for d in dec)} duplicated"
        else:
            if lm:
                segs, recs = lm(segs, get=lambda x: x.text,
                                describe=lambda x: dict(start=x.start, end=x.end, speaker=x.speaker))
            write_stm(os.path.join(stm_dir, uttid + ".stm"), uttid, segs, channel, write_empty)
        ov_msg += rep_msg
        if lm:
            n_drop = sum(r["dropped"] for r in recs)
            ov_msg += (f" | LM: {len(recs)} scored (<{lm.min_words} words), "
                       f"{sum(r['ppl'] > lm.threshold for r in recs)} ppl>{lm.threshold:g} "
                    f"({sum(r['ppl'] > lm.threshold and r['keep_list'] for r in recs)} on keep list), -{n_drop}"
                       + (" (dry run)" if lm.dry_run else ""))
            if lm_cfg.get("save_scores", False):
                save_scores(recs, os.path.join(stm_dir, "_lm_filter", uttid + ".tsv"))
        log.info("%s [%d/%d] %s: %d -> %d segs (%d decoded, %d short: %s)%s, %.1fs audio, %.1fs", tag, k,
                 len(todo_ids), uttid, n_raw, len(segs), len(todo), n_short, short_action, ov_msg,
                 len(audio) / sr, time.time() - t0)
    return len(todo_ids)
