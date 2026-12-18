#!/usr/bin/env python
"""Step 3: compare PyTorch fp32 with ONNX models (fp32 / int8) on labelled speech.

    python evaluate.py --model redimnet2_b6_cnc2_lm --data ../data/Vietnam-Celeb-eval-smoke/manifest.csv \
        --onnx fp32 int8_minmax int8_pct --out_json results/redimnet2_b6_cnc2_lm.json

--onnx takes variant tags (looked up in cache/<model>/onnx/<model>_<tag>.onnx) or paths to .onnx files.
Evaluation uses the utterances NOT used for calibration (same --n_calib_per_spk split as quantize_onnx.py):
  - chunk trials: non-overlapping 1.5 s chunks (<= --max_chunks_per_utt per utterance), all pairs from
    different utterances (what diarization clustering compares);
  - utterance trials: one embedding per full utterance, all pairs.
Metrics: EER (%), minDCF (p_target 0.01), mean same-speaker minus different-speaker score ("gap"), cosine of every
chunk embedding to the PyTorch fp32 one (mean / min), seconds per 1.5 s chunk (front-end included) and file size.
"""
import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch

import common


def eer_mindcf(scores, labels, p=0.01):
    o = np.argsort(-scores)
    lab = labels[o]
    P, N = lab.sum(), (~lab).sum()
    frr = np.concatenate([[1.0], 1 - np.cumsum(lab) / P])
    far = np.concatenate([[0.0], np.cumsum(~lab) / N])
    i = np.argmin(np.abs(frr - far))
    return 100 * (frr[i] + far[i]) / 2, float((p * frr + (1 - p) * far).min() / min(p, 1 - p))


def trial_mask(meta):
    spk = np.array([m[0] for m in meta])
    utt = np.array([m[1] for m in meta])
    iu = np.triu_indices(len(meta), 1)
    keep = (utt[:, None] != utt[None, :])[iu]
    return iu, keep, (spk[:, None] == spk[None, :])[iu][keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(common.MODELS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--onnx", nargs="+", default=["fp32"], help="variant tags or .onnx paths")
    ap.add_argument("--checkpoint")
    ap.add_argument("--n_calib_per_spk", type=int, default=3)
    ap.add_argument("--max_chunks_per_utt", type=int, default=3)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no_torch", action="store_true",
                    help="skip PyTorch (slow for ReDimNet2 b6); the first --onnx model becomes the reference")
    ap.add_argument("--out_json")
    a = ap.parse_args()

    import onnxruntime as ort
    torch.set_num_threads(a.threads)
    b = common.load_model(a.model, a.checkpoint)
    _, ev = common.split(common.read_dataset(a.data), a.n_calib_per_spk)
    Xc, mc = common.make_chunks(ev, 1.5, 1.5, a.max_chunks_per_utt)
    utts = [(it["spk"], it["utt"], torch.from_numpy(common.load_wav(it["wav"]))[None]) for it in ev]
    t = time.time()
    Fc = b.frontend(Xc)
    t_front = (time.time() - t) / len(Xc)
    Fu = [b.frontend(w) for _, _, w in utts]
    iu_c, keep_c, lab_c = trial_mask(mc)
    iu_u, keep_u, lab_u = trial_mask([(s, u) for s, u, _ in utts])
    print("%s: %d eval utterances, %d chunks; chunk trials %d target / %d non-target, utterance trials %d / %d"
          % (a.model, len(utts), len(Xc), lab_c.sum(), (~lab_c).sum(), lab_u.sum(), (~lab_u).sum()))
    norm = lambda e: torch.nn.functional.normalize(torch.as_tensor(np.asarray(e)).float(), dim=-1)

    systems = []
    if not a.no_torch:
        def torch_run(x):
            with torch.no_grad():
                return b.core(x)
        systems.append(("pytorch_fp32", torch_run, None))
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    for v in a.onnx:
        path = v if v.endswith(".onnx") else common.onnx_path(a.model, v)
        if not os.path.isfile(path):
            raise SystemExit("%s not found" % path)
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        systems.append((os.path.basename(path)[:-5].replace(a.model + "_", "onnx_"),
                        (lambda s_: lambda x: s_.run(None, {b.input_name: x.numpy()})[0])(s), path))

    res = {"model": a.model, "data": a.data, "n_eval_utts": len(utts), "n_eval_chunks": len(Xc),
           "trials_chunk": [int(lab_c.sum()), int((~lab_c).sum())],
           "trials_utt": [int(lab_u.sum()), int((~lab_u).sum())], "systems": {}}
    ref = None
    print("%-22s %8s %9s %9s %9s %9s %9s %8s %8s" % ("system", "size_MB", "s/chunk", "EER_chunk", "DCF_chunk",
                                                      "EER_utt", "DCF_utt", "cos_mean", "cos_min"))
    for name, fn, path in systems:
        fn(Fc[:a.batch])                                            # warm-up
        t = time.time()
        ec = norm(common.batched(fn, Fc, a.batch))
        sec = (time.time() - t) / len(Fc) + t_front
        eu = norm(torch.cat([torch.as_tensor(fn(f)) for f in Fu]))
        if ref is None:
            ref = ec
        Sc = (ec @ ec.T).numpy()[iu_c][keep_c]
        Su = (eu @ eu.T).numpy()[iu_u][keep_u]
        e1, d1 = eer_mindcf(Sc, lab_c)
        e2, d2 = eer_mindcf(Su, lab_u)
        cos = (ec * ref).sum(-1).numpy()
        size = os.path.getsize(path) / 1e6 if path else sum(p.numel() * 4 for p in b.core.parameters()) / 1e6
        r = dict(size_MB=round(size, 1), s_per_chunk=round(sec, 4), eer_chunk=round(e1, 2), mindcf_chunk=round(d1, 3),
                 eer_utt=round(e2, 2), mindcf_utt=round(d2, 3), gap_chunk=round(float(Sc[lab_c].mean() - Sc[~lab_c].mean()), 4),
                 cos_mean=round(float(cos.mean()), 4), cos_min=round(float(cos.min()), 4), path=path)
        res["systems"][name] = r
        print("%-22s %8.1f %9.3f %9.2f %9.3f %9.2f %9.3f %8.4f %8.4f" % (
            name, r["size_MB"], r["s_per_chunk"], r["eer_chunk"], r["mindcf_chunk"], r["eer_utt"], r["mindcf_utt"],
            r["cos_mean"], r["cos_min"]))
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        json.dump(res, open(a.out_json, "w"), indent=1)
        print("wrote", a.out_json)


if __name__ == "__main__":
    main()
