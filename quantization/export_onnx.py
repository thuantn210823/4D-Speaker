#!/usr/bin/env python
"""Step 1: export a speaker-embedding network to ONNX (fp32) and check it against PyTorch.

    python export_onnx.py --model redimnet2_b3_cnc2_lm
    python export_onnx.py --model campplus_cn_common --checkpoint /path/own.ckpt --out /tmp/own_fp32.onnx

Only the network is exported (features -> embedding); the front-end (fbank / ReDimNet2 spectrogram) stays in
PyTorch, in this script and in the diarization pipeline. Batch and time axes are dynamic.
"""
import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch

import common


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(common.MODELS))
    ap.add_argument("--checkpoint", help="default: cache/<model>/<file> (see common.MODELS)")
    ap.add_argument("--out", help="default: cache/<model>/onnx/<model>_fp32.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--data", help="optional manifest/folder; the check then uses real audio instead of noise")
    ap.add_argument("--tol", type=float, default=1e-3, help="max |diff| of normalized embeddings allowed")
    a = ap.parse_args()

    torch.manual_seed(0)
    b = common.load_model(a.model, a.checkpoint)
    out = a.out or common.onnx_path(a.model, "fp32")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    # test inputs: 4 chunks of 1.5 s (diarization window) + single inputs of other lengths
    if a.data:
        items = common.read_dataset(a.data)
        X, _ = common.make_chunks(items[:4], max_per_utt=1)
        longs = [torch.from_numpy(common.load_wav(it["wav"]))[None] for it in items[:3]]
    else:
        X = 0.1 * torch.randn(4, int(1.5 * common.SR))
        longs = [0.1 * torch.randn(1, int(s * common.SR)) for s in (0.8, 3.3, 7.0)]
    feats = b.frontend(X)

    t = time.time()
    with common.export_fixes(b), torch.no_grad():
        torch.onnx.export(b.core, feats[:2], out, input_names=[b.input_name], output_names=["emb"],
                          dynamic_axes=b.dynamic_axes, opset_version=a.opset, dynamo=False)
    common.set_metadata(out, {"model_key": a.model, "checkpoint": os.path.basename(a.checkpoint or common.default_checkpoint(a.model)),
                              "input": b.input_name, "variant": "fp32"})
    print("exported %s (%.1f MB) in %.0f s" % (out, os.path.getsize(out) / 1e6, time.time() - t))

    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    n = lambda e: torch.nn.functional.normalize(torch.as_tensor(np.asarray(e)).float(), dim=-1)
    worst = 0.0
    with torch.no_grad():
        for x in [feats] + [b.frontend(w) for w in longs]:
            d = (n(b.core(x)) - n(sess.run(None, {b.input_name: x.numpy()})[0])).abs().max().item()
            worst = max(worst, d)
            print("  check input %-16s max|diff| PyTorch vs ONNX = %.2e" % (tuple(x.shape), d))
    if worst > a.tol:
        raise SystemExit("ONNX output differs from PyTorch (%.2e > %.0e): do not use this file" % (worst, a.tol))
    print("OK: ONNX == PyTorch (max|diff| %.2e)" % worst)


if __name__ == "__main__":
    main()
