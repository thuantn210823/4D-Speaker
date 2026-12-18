# Speaker-embedding models in ONNX (fp32 / int8)

Tools to **export** the speaker-embedding models used by the cascaded diarization (CAM++, ERes2Net(V2), ReDimNet2)
to ONNX, **quantize** them to int8, and **evaluate** them against the PyTorch originals. The resulting files are
used by the diarization pipeline through `embedding.onnx_model` (see section 7).

Created 2026-12-17. Tested on a laptop with an Intel i7-1165G7 CPU (8 threads, AVX512-VNNI) and 7 GB of RAM.

```
wav ──► front-end (PyTorch, fp32) ──► network (ONNX Runtime: fp32 or int8) ──► embedding
        fbank 80-dim (CAM++, ERes2Net)       <model>_fp32.onnx
        log-mel spectrogram (ReDimNet2)       <model>_int8_pct.onnx, ...
```

Only the network is in the ONNX file. The front-end stays in PyTorch fp32, in these scripts and in the pipeline,
because it is cheap and quantization-sensitive.

---

## 1. Results (Vietnam-Celeb-eval-smoke, 2026-12-17)

**Test set:** 10 speakers. Calibration used 3 utterances per speaker. Evaluation used the other 70 utterances:
146 chunks of 1.5 s and the 70 full utterances.

**Speed:** seconds per 1.5 s chunk, front-end included. A 30-minute recording is about 2,400 chunks (0.75 s step).

Best variant per model:

| Model | Run as | Size | s/chunk | 30-min audio | EER chunk | EER utt | minDCF utt | cos to fp32 (min) |
|---|---|---|---|---|---|---|---|---|
| ReDimNet2 b6 (vb2+vox2+cnc2, lm) | PyTorch fp32 | 50 MB | 1.66 | ~66 min | 16.8 % | 13.8 % | **0.240** | 1 |
| ReDimNet2 b6 | **ONNX int8 Percentile** | 15 MB | 0.22 | **~9 min** | **15.9 %** | 13.8 % | 0.245 | 0.970 |
| ReDimNet2 b3 (vb2+vox2+cnc2, lm) | **ONNX fp32** | 18 MB | 0.075 | **~3 min** | **15.9 %** | **11.9 %** | 0.354 | 1 |
| ReDimNet2 b2 (vox2, lm) | ONNX fp32 | 15 MB | 0.047 | ~2 min | 20.7 % | 12.9 % | 0.561 | 1 |
| ERes2NetV2 (zh-cn common) | ONNX int8 Percentile | 18 MB | 0.14 | ~6 min | 20.0 % | 13.3 % | 0.471 | 0.986 |
| ERes2Net-large (3D-Speaker) | ONNX int8 Percentile | 30 MB | 0.09 | ~3.5 min | 24.0 % | 15.3 % | 0.599 | 0.940 |
| CAM++ zh-en advanced | ONNX fp32 | 29 MB | 0.016 | <1 min | 19.4 % | 13.8 % | 0.412 | 1 |
| CAM++ zh-cn common | ONNX fp32 | 29 MB | 0.020 | <1 min | 23.4 % | 14.8 % | 0.567 | 1 |
| CAM++ zh-cn 3D-Speaker | ONNX fp32 | 30 MB | 0.012 | <1 min | 22.5 % | 14.2 % | 0.702 | 1 |

The full table, with every variant, is in `cache/onnx_benchmark/README.md`.

**Findings:**
- **ONNX fp32 = PyTorch fp32.** The maximum difference of normalized embeddings is ≤ 2e-6 for all models.
  For ReDimNet2 b2/b3, ONNX Runtime alone is about 7× faster than PyTorch.
- **int8 Percentile is better than int8 MinMax** for every model: it always gives a higher minimum cosine.
- **int8 pays off for big models** (ReDimNet2 b6: 7×; ERes2Net: 1.5–2×).
  - For small models (CAM++, ReDimNet2 b2/b3) it only reduces the size. The extra quantize/dequantize steps cost about as much as int8 saves.
- **Avoid ReDimNet2 b3 int8.** One evaluation chunk got cosine 0.47 to fp32. Use b3 in ONNX fp32.
- **Caveat on the data:** the test set is small (10 speakers), so EER differences below about 2 % are noise. Check DER on your
  own recordings before switching models.

**Recommendation for CPU:**
- keep ReDimNet2 b6 → use `redimnet2_b6_cnc2_lm_int8_pct.onnx`;
- otherwise → `redimnet2_b3_cnc2_lm_fp32.onnx`, which is about 20× faster than PyTorch b6 with similar accuracy.

---

## 2. Install

On top of the main environment (`../requirements.txt`):

```bash
pip install -r requirements.txt     # onnx, onnxruntime, soundfile
pip check                           # should print "No broken requirements found."
```

**What each package is for:**
- The diarization pipeline itself only needs `onnxruntime`.
- `onnx` is only needed to export and quantize.

**Tested with:** onnx 1.23.2, onnxruntime 1.24.4, torch 2.10.0, numpy 1.26.4, protobuf 7.34.1, Python 3.11.
`pip install onnx` adds no other package to that environment.

**int8 speed depends on the CPU.** Check it supports int8 dot-product instructions:

```bash
grep -o -E "avx512_vnni|avx_vnni|amx_int8" /proc/cpuinfo | sort -u    # empty -> int8 gives little speed-up
```

---

## 3. Files

| File | What it does |
|---|---|
| `common.py` | Model registry (`MODELS`), front-ends, data loading, CAM++ export fix, ONNX metadata helpers |
| `export_onnx.py` | Step 1: PyTorch → ONNX fp32, then checks ONNX == PyTorch |
| `quantize_onnx.py` | Step 2: ONNX fp32 → ONNX int8 (static, QDQ, per-channel), calibrated on your audio |
| `evaluate.py` | Step 3: EER / minDCF / cosine to fp32 / speed / size for PyTorch and any number of ONNX files |
| `summarize.py` | Step 4: merges the JSON results into `summary.md` / `summary.csv` |
| `run_all.sh` | Steps 1–4 for all models |
| `requirements.txt` | Extra packages |

**Default paths** are relative to the `cascade/` folder:
- checkpoints: `cache/<model folder>/<file>`;
- ONNX output: `cache/<model folder>/onnx/<key>_<variant>.onnx`;
- results: `cache/onnx_benchmark/results/`.

To use other locations, set the environment variables `MODEL_CACHE`, `SPEAKERLAB_DIR` (the 3D-Speaker folder) and
`REDIMNET_DIR` (the redimnet2 repo).

---

## 4. Quick start

### 4.1 Everything

```bash
cd cascade/quantization
bash run_all.sh                     # takes ~1 h on the laptop above; ReDimNet2 b6 alone takes ~30 min
```

**Choosing models or paths:**

```bash
MODELS="redimnet2_b3_cnc2_lm campplus_cn_en_common" bash run_all.sh
DATA=/path/to/manifest.csv RESULTS=/tmp/results PY=/path/to/python bash run_all.sh
```

**What it does for each model:**
1. export fp32;
2. quantize int8 MinMax and int8 Percentile (ReDimNet2 also gets Percentile with Conv only);
3. evaluate everything;
4. write `$RESULTS/<model>.json`, `$RESULTS/<model>.log`, and at the end `$RESULTS/summary.md`.

A model that fails is reported and skipped.

**Note on the shipped files:** the files already in `cache/` were made on 2026-12-17 with an earlier version of the same procedure.
That version took at most 6 calibration chunks per utterance (99 chunks); `run_all.sh` takes all chunks (142). Re-running
therefore gives slightly different int8 numbers.

### 4.2 One model, step by step

```bash
cd cascade/quantization
D=../data/Vietnam-Celeb-eval-smoke/manifest.csv
M=redimnet2_b6_cnc2_lm

python export_onnx.py   --model $M                                    # -> ..._fp32.onnx  (+ check vs PyTorch)
python quantize_onnx.py --model $M --data $D --method percentile \
                        --calib_bs 3 --flush 2                        # -> ..._int8_pct.onnx
python evaluate.py      --model $M --data $D --onnx fp32 int8_pct --out_json results/$M.json
python summarize.py results/*.json --out results/summary
```

Typical output of `evaluate.py` (columns as in section 1):

```
system                  size_MB   s/chunk EER_chunk DCF_chunk   EER_utt   DCF_utt cos_mean  cos_min
pytorch_fp32               14.7     0.075     20.70     0.762     12.85     0.561   1.0000   1.0000
onnx_fp32                  15.1     0.039     20.70     0.762     12.85     0.561   1.0000   1.0000
onnx_int8_pct               5.2     0.049     21.02     0.801     12.85     0.547   0.9905   0.9642
```

### 4.3 Your own checkpoint (e.g. fine-tuned CAM++)

The model must have the same architecture as a registry entry:

```bash
python export_onnx.py   --model campplus_cn_common --checkpoint /path/sv_model.ckpt --out /models/my_campplus_fp32.onnx
python quantize_onnx.py --model campplus_cn_common --checkpoint /path/sv_model.ckpt --data $D \
                        --fp32 /models/my_campplus_fp32.onnx --out /models/my_campplus_int8_pct.onnx
python evaluate.py      --model campplus_cn_common --checkpoint /path/sv_model.ckpt --data $D \
                        --onnx /models/my_campplus_fp32.onnx /models/my_campplus_int8_pct.onnx
```

**Checkpoint formats:** plain state_dicts and Lightning `.ckpt` files both work. Weights are read from `state_dict`/`model`, and the
prefixes `embedding_model.`, `module.` and `backbone.` are stripped, the same as in the pipeline.

---

## 5. Script options

### `export_onnx.py`

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | registry key, see section 8 |
| `--checkpoint` | `cache/<model>/<file>` | weights to export |
| `--out` | `cache/<model>/onnx/<model>_fp32.onnx` | output file |
| `--opset` | 17 | ONNX opset |
| `--data` | – | check with real audio instead of noise |
| `--tol` | 1e-3 | stops with an error if ONNX and PyTorch differ by more (normal: ~1e-6) |

**The check:** runs 4 × 1.5 s chunks plus 3 single inputs of other lengths (0.8 / 3.3 / 7 s), so the dynamic batch and time axes are tested.

**Metadata:** the file stores `model_key`, `checkpoint` (file name), `input` and `variant`. The pipeline uses it to warn when a
ReDimNet2 ONNX file is used with a different checkpoint.

### `quantize_onnx.py`

| Option | Default | Meaning |
|---|---|---|
| `--model`, `--data` | required | registry key; calibration audio (section 6) |
| `--method` | `percentile` | `minmax` / `percentile` / `entropy` (activation range from calibration) |
| `--percentile` | 99.999 | Percentile method: clip the top 0.001 % of activation values |
| `--ops` | `Conv,MatMul,Gemm` | op types to quantize; `Conv` = keep attention MatMuls in fp32 (tag `_conv`) |
| `--exclude` | – | comma-separated node names to keep in fp32 |
| `--n_calib_per_spk` | 3 | first N utterances (sorted by id) of each speaker are used; `evaluate.py` leaves them out |
| `--chunk_dur`, `--chunk_step` | 1.5, 0.75 | calibration chunks (= diarization windows) |
| `--max_chunks` | 400 | cap on calibration chunks |
| `--calib_bs` | 4 | chunks per calibration batch. **Lower it if you run out of memory** |
| `--flush` | 6 | merge activation statistics every N batches. **Lower it if you run out of memory** (b6 on 8 GB: `--calib_bs 3 --flush 2`) |
| `--fp32`, `--out`, `--tag` | `cache/...` | input / output file; tag in the file name (`int8_pct`, `int8_minmax`, ...) |

### `evaluate.py`

| Option | Default | Meaning |
|---|---|---|
| `--model`, `--data` | required | |
| `--onnx` | `fp32` | variant tags (`fp32 int8_pct ...` → `cache/<model>/onnx/<model>_<tag>.onnx`) or `.onnx` paths |
| `--n_calib_per_spk` | 3 | must equal the value used by `quantize_onnx.py` (keeps calibration audio out of the test) |
| `--max_chunks_per_utt` | 3 | non-overlapping 1.5 s chunks per evaluation utterance |
| `--no_torch` | off | skip PyTorch (slow for b6); then the first `--onnx` file is the cosine reference |
| `--threads`, `--batch` | all cores, 8 | |
| `--out_json` | – | save the results |

**Metrics:**
- **EER** and **minDCF** (p_target = 0.01) on two trial lists:
  - chunk trials: all pairs of chunks from different utterances, which is what diarization clustering compares;
  - utterance trials: one embedding per full utterance.
- **gap**: mean same-speaker score minus mean different-speaker score.
- **cos_mean / cos_min**: cosine of each chunk embedding to the PyTorch fp32 one (≥ 0.97 is good, below 0.9 is risky).
- **s/chunk**: per 1.5 s chunk, front-end included.

---

## 6. Data format (`--data`)

Either of these:

1. **A CSV manifest** with columns `utt_id`, `speaker_id`, and `rel_path` (relative to the CSV's folder) or `path` (absolute).
   `data/Vietnam-Celeb-eval-smoke/manifest.csv` has this format.
2. **A folder** laid out as `<folder>/<speaker_id>/<utterance>.wav`.

**Audio:** 16 kHz WAV files (only the first channel is used). Resample other rates first.

**Labels:** speaker labels are only needed for `evaluate.py`; calibration uses the audio only.

**Choose calibration audio like your real input.** Use the same language, microphones and noise; meeting audio is best for diarization.
- A few hundred chunks are enough.
- On `sim_ami` meeting audio, the int8 models calibrated on Vietnam-Celeb gave lower cosines to fp32 than on Vietnam-Celeb itself.

---

## 7. Using the ONNX files in the diarization pipeline

Add `onnx_model` to the `embedding:` section of the backend YAML. Everything else stays the same; without `onnx_model`
the pipeline runs PyTorch exactly as before. See also `3D-Speaker/README_diar.md`, section "Speaker embedding".

```yaml
# ReDimNet2: the checkpoint is still needed (it provides the front-end); it must be the one the ONNX file was made from
embedding:
  name: redimnet2
  repo_dir: /mnt/d/Research_Projects/LastDiar/cascade/redimnet2
  checkpoint: /mnt/d/Research_Projects/LastDiar/cascade/cache/redimnet2/b6-vb2-vox2-cnc2-lm/b6-vb2+vox2+cnc2_v0-lm.pt
  onnx_model: /mnt/d/Research_Projects/LastDiar/cascade/cache/redimnet2/b6-vb2-vox2-cnc2-lm/onnx/redimnet2_b6_cnc2_lm_int8_pct.onnx
  # onnx_threads: 8                          # optional, default: all cores
  # onnx_providers: [CPUExecutionProvider]   # optional
  # onnx_batch: 8                            # optional: windows per ONNX run (bounded memory; same result)

# CAM++ / ERes2Net: no checkpoint needed (the weights are in the ONNX file); `name` selects the fbank front-end
embedding:
  name: campplus                   # campplus | campplus_3dspeaker | eres2netv2 | eres2net_large_3dspeaker | ...
  onnx_model: /mnt/d/Research_Projects/LastDiar/cascade/cache/speech_campplus_sv_zh_en_16k-common_advanced/onnx/campplus_cn_en_common_int8_pct.onnx
```

| Registry key (this folder) | `embedding.name` in the YAML |
|---|---|
| `campplus_cn_common`, `campplus_cn_en_common` | `campplus` |
| `campplus_cn_3dspeaker` | `campplus_3dspeaker` |
| `eres2netv2_common` | `eres2netv2` |
| `eres2net_large_3dspeaker` | `eres2net_large_3dspeaker` |
| `redimnet2_*` | `redimnet2` (+ `repo_dir`, `checkpoint`) |

**Checks at start-up:**
- The pipeline stops with an error if the ONNX file is for the other model family (input `fbank` vs `spec`).
- For ReDimNet2 it warns if the file was exported from a different checkpoint.

**Other things to know:**
- **Delete cached embeddings** (`exp/embs/` in the recipe) after switching models.
- **Thresholds:** a different model gives a different score range, so re-tune `mer_cos` / AHC thresholds if needed. int8 vs fp32 of the
  same model needs no re-tuning.
- **Where it runs:** on the CPU (default `CPUExecutionProvider`), even if the rest of the pipeline uses a GPU.

---

## 8. Models in the registry (`common.MODELS`)

| Key | Checkpoint in `cache/` | Source |
|---|---|---|
| `campplus_cn_common` | `speech_campplus_sv_zh-cn_16k-common/campplus_cn_common.bin` | modelscope `iic/speech_campplus_sv_zh-cn_16k-common` |
| `campplus_cn_en_common` | `speech_campplus_sv_zh_en_16k-common_advanced/campplus_cn_en_common.pt` | modelscope `iic/speech_campplus_sv_zh_en_16k-common_advanced` |
| `campplus_cn_3dspeaker` | `speech_campplus_sv_zh-cn_3dspeaker_16k/campplus_cn_3dspeaker.bin` (512-d) | modelscope `iic/speech_campplus_sv_zh-cn_3dspeaker_16k` |
| `eres2netv2_common` | `speech_eres2netv2_sv_zh-cn_16k-common/pretrained_eres2netv2.ckpt` | modelscope `iic/speech_eres2netv2_sv_zh-cn_16k-common` |
| `eres2net_large_3dspeaker` | `speech_eres2net_large_sv_zh-cn_3dspeaker_16k/eres2net_large_model.ckpt` (512-d) | modelscope `iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k` |
| `redimnet2_b6_cnc2_lm` | `redimnet2/b6-vb2-vox2-cnc2-lm/b6-vb2+vox2+cnc2_v0-lm.pt` | github.com/PalabraAI/redimnet2 releases v1.0.0 |
| `redimnet2_b3_cnc2_lm` | `redimnet2/b3-vb2-vox2-cnc2-lm/b3-vb2+vox2+cnc2_v0-lm.pt` | same |
| `redimnet2_b2_vox2_lm` | `redimnet2/b2-vox2-lm/b2-vox2-lm.pt` | same |

**Downloading a missing model:**

```bash
cd cascade/cache
python -c "from modelscope.hub.snapshot_download import snapshot_download as d; \
d('iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k', local_dir='speech_eres2net_large_sv_zh-cn_3dspeaker_16k')"
mkdir -p redimnet2/b3-vb2-vox2-cnc2-lm && curl -L -o "redimnet2/b3-vb2-vox2-cnc2-lm/b3-vb2+vox2+cnc2_v0-lm.pt" \
  "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b3-vb2%2Bvox2%2Bcnc2_v0-lm.pt"
```

**Adding a model:**
1. Add an entry to `MODELS` (kind `fbank` or `redim`, folder, file, class, constructor args).
2. Add an entry to `PIPELINE_NAME`.
3. For a new fbank architecture, the pipeline also needs it in `_FBANK_MODELS` in
   `3D-Speaker/speakerlab/diar_backends/embedding.py`.

---

## 9. How the quantization works

- **Method: post-training static quantization** with ONNX Runtime (`onnxruntime.quantization.quantize_static`).
  There is no retraining. Weights **and** activations become 8-bit, and activation ranges are fixed in advance from calibration audio.
- **QDQ format:** QuantizeLinear/DequantizeLinear pairs around each quantized op. ONNX Runtime fuses them into int8 kernels,
  which use VNNI on modern Intel/AMD CPUs.
- **Weights:** int8, symmetric, **per output channel**. **Activations:** uint8, asymmetric, per tensor.
- **Quantized ops:** Conv, MatMul and Gemm. Normalizations, activations, softmax and the pooling statistics stay fp32.
- **Calibration method:**
  - `minmax` uses the observed minimum/maximum, so a single outlier stretches the range and wastes precision.
  - `percentile` clips the top 0.001 % and was better for every model here.
  - `entropy` (KL) is available but was not tested.
- **Conv only (`--ops Conv`):** keeps the attention blocks of ReDimNet2 in fp32. It was not better than full Percentile in the test.
- **Not used:**
  - PyTorch dynamic quantization only covers Linear layers, and these models are mostly convolutions.
  - fp16/bf16 has no native support on most laptop CPUs, so it is slower than fp32 there.
  - QAT (quantization-aware training) needs the training recipe.

---

## 10. Problems met and how the scripts handle them

| Problem | Cause | What the scripts do |
|---|---|---|
| CAM++ ONNX differs from PyTorch (max diff 0.07–0.2) | ONNX `AveragePool(ceil_mode)` divides the last partial segment by the kernel size; PyTorch divides by the real frame count | `common.export_fixes` swaps in an exactly equivalent segment pooling during export; `export_onnx.py` checks the result |
| `Incomplete symbolic shape inference` | ORT symbolic shape inference cannot resolve the dynamic time axis | `quant_pre_process(..., skip_symbolic_shape=True)` (ONNX shape inference still runs) |
| Out of memory during calibration (killed) | ORT keeps every activation of every calibration batch; Percentile/Entropy keep them until the end | statistics are merged every `--flush` batches; lower `--calib_bs` / `--flush` |
| `No data is collected` (MinMax) | ORT bug when the batch count is an exact multiple of `CalibMaxIntermediateOutputs` | the script picks a value that does not divide the batch count |
| `inhomogeneous shape` (Percentile) | a smaller last batch merged with full batches | the last partial batch is dropped |
| int8 slower than fp32 | small model: quantize/dequantize overhead ≈ the int8 saving, or a CPU without VNNI | use ONNX fp32 for small models (it is already much faster than PyTorch for ReDimNet2) |
| Speed numbers vary ±30 % between runs | laptop power/thermal limits, background load | compare models in the same run; repeat if needed |

---

## 11. Limits

- **Evaluation:** done on a small speaker-verification set. In the diarization pipeline, the ONNX path was checked to give the
  same embeddings as PyTorch (fp32), and int8 CAM++ / ReDimNet2 b3 ran end to end on 2 `sim_ami` files. DER of int8 vs fp32
  was **not** measured. Test on your own meetings before switching.
- **Calibration domain:** int8 quality depends on the calibration audio (section 6). Re-calibrate on meeting audio for production.
- **Hardware:** only CPU (`CPUExecutionProvider`) was tested. For GPU, use the fp32 ONNX file with `onnx_providers: [CUDAExecutionProvider]`,
  or simply PyTorch; int8 QDQ models are not meant for GPU.
- **Exporter coverage:** ReDimNet2 checkpoints with `pad_right_samples` are not supported (none of the released ones use it).
