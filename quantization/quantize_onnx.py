#!/usr/bin/env python
"""Step 2: static int8 quantization of an exported fp32 ONNX model (ONNX Runtime, QDQ format).

    python quantize_onnx.py --model redimnet2_b6_cnc2_lm --data ../data/Vietnam-Celeb-eval-smoke/manifest.csv \
        --method percentile                     # -> cache/<model>/onnx/<model>_int8_pct.onnx

Weights: int8, symmetric, per output channel. Activations: uint8, asymmetric, per tensor, with ranges from
calibration on unlabelled audio (1.5 s chunks of the first --n_calib_per_spk utterances of every speaker;
evaluate.py leaves exactly these out).
"""
import argparse
import os
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")
import torch

import common

METHODS = {"minmax": "MinMax", "percentile": "Percentile", "entropy": "Entropy"}
TAGS = {"minmax": "int8_minmax", "percentile": "int8_pct", "entropy": "int8_entropy"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(common.MODELS))
    ap.add_argument("--data", required=True, help="CSV manifest or <dir>/<speaker>/*.wav (calibration audio)")
    ap.add_argument("--checkpoint", help="checkpoint for the front-end; default: cache/<model>/<file>")
    ap.add_argument("--fp32", help="input fp32 ONNX; default: cache/<model>/onnx/<model>_fp32.onnx")
    ap.add_argument("--out", help="default: cache/<model>/onnx/<model>_<tag>.onnx")
    ap.add_argument("--tag", help="file tag; default int8_minmax | int8_pct | int8_entropy (+ _conv if --ops Conv)")
    ap.add_argument("--method", default="percentile", choices=list(METHODS))
    ap.add_argument("--percentile", type=float, default=99.999)
    ap.add_argument("--ops", default="Conv,MatMul,Gemm", help="op types to quantize, e.g. Conv (keeps attention fp32)")
    ap.add_argument("--exclude", default="", help="comma-separated node names kept in fp32")
    ap.add_argument("--n_calib_per_spk", type=int, default=3)
    ap.add_argument("--chunk_dur", type=float, default=1.5)
    ap.add_argument("--chunk_step", type=float, default=0.75)
    ap.add_argument("--max_chunks", type=int, default=400)
    ap.add_argument("--calib_bs", type=int, default=4, help="chunks per calibration batch (lower = less RAM)")
    ap.add_argument("--flush", type=int, default=6,
                    help="merge activation statistics every N batches (lower = less RAM; ReDimNet2 b6 on 8 GB: 2)")
    a = ap.parse_args()

    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization import calibrate as ort_cal
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32 = a.fp32 or common.onnx_path(a.model, "fp32")
    if not os.path.isfile(fp32):
        raise SystemExit("%s not found: run export_onnx.py --model %s first" % (fp32, a.model))
    ops = [o.strip() for o in a.ops.split(",") if o.strip()]
    tag = a.tag or (TAGS[a.method] + ("_conv" if ops == ["Conv"] else ""))
    out = a.out or common.onnx_path(a.model, tag)

    # ---- calibration features (front-end in PyTorch, as in the pipeline)
    b = common.load_model(a.model, a.checkpoint)
    calib, _ = common.split(common.read_dataset(a.data), a.n_calib_per_spk)
    X, _ = common.make_chunks(calib, a.chunk_dur, a.chunk_step)
    X = X[:a.max_chunks]
    feats = b.frontend(X)
    bs = max(1, min(a.calib_bs, len(feats)))
    nb = len(feats) // bs                       # drop the last partial batch: all batches must have the same shape
    batches = [{b.input_name: feats[i * bs:(i + 1) * bs].numpy()} for i in range(nb)]
    print("calibration: %d utterances -> %d chunks of %.1f s, %d batches of %d"
          % (len(calib), len(feats), a.chunk_dur, nb, bs))

    class Reader(CalibrationDataReader):
        def __init__(self, items):
            self.it = iter(items)

        def get_next(self):
            return next(self.it, None)

    # ---- bounded memory
    # MinMax: ORT merges every `CalibMaxIntermediateOutputs` batches, but fails ("No data is collected") when the
    # batch count is an exact multiple of it -> pick a value that does not divide it.
    flush = next((k for k in range(max(1, a.flush), max(1, a.flush) + 50) if nb % k), nb + 1)
    # Percentile / Entropy: ORT keeps every activation of every batch until the end (out of memory on big models).
    # Feed the histogram calibrator `flush` batches at a time; it merges histograms between calls.
    orig_collect = ort_cal.HistogramCalibrater.collect_data

    def chunked_collect(self, reader):
        while True:
            buf = []
            for _ in range(a.flush):
                x = reader.get_next()
                if not x:
                    break
                buf.append(x)
            if not buf:
                break
            orig_collect(self, Reader(buf))
            if len(buf) < a.flush:
                break
    ort_cal.HistogramCalibrater.collect_data = chunked_collect

    extra = {"ActivationSymmetric": False, "WeightSymmetric": True, "CalibMaxIntermediateOutputs": flush}
    if a.method == "percentile":
        extra.update({"CalibPercentile": a.percentile, "CalibNumBins": 2048})

    t = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        pre = os.path.join(tmp, "pre.onnx")
        # symbolic shape inference cannot resolve the dynamic time axis of these models -> ONNX shape inference only
        quant_pre_process(fp32, pre, skip_symbolic_shape=True)
        nodes = onnx.load(pre).graph.node
        print("graph: %d nodes (%s)" % (len(nodes), ", ".join(
            "%d %s" % (sum(n.op_type == o for n in nodes), o) for o in ops)))
        quantize_static(pre, out, Reader(batches), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, op_types_to_quantize=ops,
                        nodes_to_exclude=[x for x in a.exclude.split(",") if x],
                        calibrate_method=getattr(CalibrationMethod, METHODS[a.method]), extra_options=extra)
    ort_cal.HistogramCalibrater.collect_data = orig_collect
    meta = common.get_metadata(fp32)
    meta.update({"variant": tag, "calibration": "%s, %d chunks of %.1f s from %s" % (a.method, len(feats), a.chunk_dur,
                                                                                    os.path.basename(a.data.rstrip("/")))})
    common.set_metadata(out, meta)
    print("wrote %s (%.1f MB, fp32 %.1f MB) in %.0f s"
          % (out, os.path.getsize(out) / 1e6, os.path.getsize(fp32) / 1e6, time.time() - t))


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 4)
    main()
