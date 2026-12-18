# Configurable cascaded speaker diarization

3D-Speaker's cascaded diarization (VAD → [overlap detection] → embedding → clustering) where the
**VAD**, **speaker embedding**, **overlap detector** and **clustering** are chosen in a YAML file. Without a config,
behaviour is the original 3D-Speaker pipeline.

> Status: the code has been syntax-checked only. It has not yet been run end to end, so test on one file
> before running a directory (see [Check your setup](#check-your-setup)).

## 1. Install

```bash
python3.12 -m venv .venv && source .venv/bin/activate     # Python 3.11 or 3.12 (or a conda env)
pip install -r requirements_diar.txt -c constraints_diar.txt   # pinned; avoids pip "resolution-too-deep"
# the pyannote-audio checkout has no .git, and its version comes from git tags (hatch-vcs), so give it one:
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYANNOTE_AUDIO=4.0.0 pip install -e ../pyannote-audio
# system: ffmpeg, libsndfile1, perl
```

Run everything from `3D-Speaker/` so that `speakerlab` is importable (or `export PYTHONPATH=$PWD`).
Do not install `DiariZen/pyannote-audio` in this environment; it is a different `pyannote.audio`.
VBx uses DiariZen's code, which is already copied into `speakerlab/diar_backends/vbx_core.py`.

## 2. Components you can switch

Configured in one file; start from `egs/3dspeaker/speaker-diarization/conf/diar_backends.yaml`.
Every section is optional.

### Voice activity detection (`vad.name`)

| name | Model |
|---|---|
| `fsmn` (default) | FSMN VAD from modelscope; optional local `model_dir` |
| `silero` | Silero VAD (`pip install silero-vad`; uses `load_silero_vad` and `get_speech_timestamps`) |

```yaml
vad:
  name: silero
  threshold: 0.5               # optional: threshold, min_speech_duration_ms, max_speech_duration_s,
  min_silence_duration_ms: 100 #           min_silence_duration_ms, speech_pad_ms
```

### Speaker embedding (`embedding.name`)

| name | Model | Notes |
|---|---|---|
| `campplus` (default) | CAM++ 192-d, zh-en | local `checkpoint`, or downloaded from modelscope if omitted |
| `campplus_vox` | CAM++ 512-d, VoxCeleb | same |
| `campplus_3dspeaker` | CAM++ 512-d, zh-cn 3D-Speaker (`iic/speech_campplus_sv_zh-cn_3dspeaker_16k`) | same |
| `eres2net` | ERes2Net (huge) | same |
| `eres2netv2` | ERes2NetV2 192-d | same |
| `eres2net_large_3dspeaker` | ERes2Net-large 512-d, zh-cn 3D-Speaker (`iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k`) | same |
| `redimnet2` | ReDimNet2 192-d, raw waveform | `repo_dir` = local `redimnet2/` folder; `checkpoint` = local `.pt` |
| `wespeaker_resnet34` | WeSpeaker ResNet34 (pyannote format) | `checkpoint` = local dir (+ `subfolder`) |

```yaml
embedding:
  name: redimnet2
  repo_dir: /path/to/cascade/redimnet2
  checkpoint: /models/redimnet2/b2-vox2-lm.pt   # file with {'model_config','state_dict'}
```

If `checkpoint` is omitted for ReDimNet2, weights are fetched from its GitHub release
(`{model_name}-{dataset}-{train_type}.pt`, defaults `b2`/`vox2`/`lm`). For offline use, pass a local file.

**Your own CAM++ (or ERes2Net) checkpoint.** Keep `name: campplus` and point `checkpoint` at your file:

```yaml
embedding:
  name: campplus
  checkpoint: checkpoint_path.ckpt
  # args: {embedding_size: 192}    # only if your model is not 192-d
```

- Accepted formats:
  - a plain state_dict (the released `.pt` / `.bin` files load exactly as before);
  - a wrapped checkpoint such as a PyTorch Lightning `.ckpt`.
- In a wrapped checkpoint, the weights are read from `state_dict` (or `model`), and the `embedding_model.` / `module.` / `backbone.` prefix is stripped. Other keys (e.g. `classifier.*`) are ignored.
- A Lightning `.ckpt` also stores Python config objects. It is then loaded with `weights_only=False`, so only use checkpoints you trust.
- The load is strict: a wrong architecture or `embedding_size` stops with an error.
- The model must use the same front-end as 3D-Speaker: 80-dim fbank, 16 kHz, mean normalisation.
- A fine-tuned model gives a different cosine-score range. Re-tune cosine thresholds: `mer_cos`, the `AHC` `fix_cos_thr`, and the `pyannote_ahc` `threshold`.
- After switching models, delete the recipe's cached `embeddings/` folder.

#### ONNX / int8 models (`embedding.onnx_model`, optional)

The CAM++ / ERes2Net(V2) / ReDimNet2 network can run in **ONNX Runtime** instead of PyTorch, as **fp32** or as an
**int8** (quantized) model. Make the files with `cascade/quantization/`; that folder's README has the method, all
options and the benchmark. Ready-made files are in `cascade/cache/<model>/onnx/`.

```yaml
# ReDimNet2: keep repo_dir + checkpoint (they give the front-end); use the checkpoint the ONNX file was made from
embedding:
  name: redimnet2
  repo_dir: /mnt/d/Research_Projects/LastDiar/cascade/redimnet2
  checkpoint: /mnt/d/Research_Projects/LastDiar/cascade/cache/redimnet2/b6-vb2-vox2-cnc2-lm/b6-vb2+vox2+cnc2_v0-lm.pt
  onnx_model: /mnt/d/Research_Projects/LastDiar/cascade/cache/redimnet2/b6-vb2-vox2-cnc2-lm/onnx/redimnet2_b6_cnc2_lm_int8_pct.onnx

# CAM++ / ERes2Net: no checkpoint needed (the weights are inside the ONNX file); `name` selects the fbank front-end
embedding:
  name: campplus      # or campplus_3dspeaker / eres2netv2 / eres2net_large_3dspeaker, matching the ONNX file
  onnx_model: /mnt/d/Research_Projects/LastDiar/cascade/cache/speech_campplus_sv_zh_en_16k-common_advanced/onnx/campplus_cn_en_common_int8_pct.onnx
```

| Key | Default | Meaning |
|---|---|---|
| `onnx_model` | unset | ONNX file of the network. **Unset = PyTorch, exactly as before** (checked: identical embeddings) |
| `onnx_threads` | all cores | ONNX Runtime intra-op threads |
| `onnx_providers` | `[CPUExecutionProvider]` | e.g. `[CUDAExecutionProvider, CPUExecutionProvider]` for an fp32 file on GPU |
| `onnx_batch` | 8 | windows per ONNX run. The pipeline sends 64 windows at once; with all 64 the int8 ReDimNet2 b6 model ran out of memory on a 7 GB laptop. Lower it if memory is short; same result for any value |

- **How it runs:**
  - The front-end (fbank / ReDimNet2 spectrogram) stays in PyTorch fp32 on the CPU.
  - The ONNX network runs where its provider says. The embeddings are returned as fp32.
- **Checks at start-up:**
  - The pipeline stops with an error if the file is for the other model family (input `fbank` vs `spec`).
  - For ReDimNet2 it prints a warning if the file was exported from another checkpoint.
- **Needs** `onnxruntime` (already in `requirements.txt`).
- **Measured on a laptop CPU** (i7-1165G7, 8 threads; per 1.5 s window; details in `cascade/quantization/README.md`):

  | Embedding | Speed per window | 30 min of audio (embedding step only) | Accuracy vs PyTorch fp32 |
  |---|---|---|---|
  | ReDimNet2 b6, PyTorch fp32 (before) | 1.66 s | ~66 min | — |
  | ReDimNet2 b6, `..._int8_pct.onnx` | 0.22 s | ~9 min | same EER / minDCF; cosine ≥ 0.97 |
  | ReDimNet2 b3, `..._fp32.onnx` | 0.075 s | ~3 min | identical to its PyTorch model |
  | CAM++ zh-en, `..._fp32.onnx` / `..._int8_pct.onnx` | 0.016 s | < 1 min | identical / cosine ≥ 0.95 |

- **After switching** to a different model, delete the cached embeddings. int8 and fp32 of the same model use the same thresholds.

### Overlap detection (`overlap.name`, used with `--include_overlap`)

Overlap detection is **off by default**. Enable it with `--include_overlap` (CLI), `include_overlap=True`
(Python) or `bash run_audio.sh --include_overlap true` (recipe). When on:

1. A pyannote segmentation model gives frame-level activity per speaker, including frames where two speakers
   talk at once, and a speaker count per frame.
2. Regions where the count is above zero are merged into the VAD output, so speech the VAD missed is covered.
3. After clustering, `post_process` matches the model's local speaker tracks to the clustered speakers
   (Hungarian matching) and uses the count to decide which frames get two speakers. The final RTTM can then
   contain overlapping segments, which clustering alone cannot produce.

The community-1 model is a powerset model that `Inference` converts to multi-label output; this has not yet been
checked on real audio with `post_process`.

| name | Model |
|---|---|
| `segmentation3` (default) | `pyannote/segmentation-3.0` (original behaviour) |
| `pyannote` | pyannote-audio community-1 segmentation |

```yaml
overlap:
  name: pyannote
  model: /models/pyannote/speaker-diarization-community-1   # local copy, no token needed
  subfolder: segmentation
```

### Clustering (`cluster.name`)

| name | Method |
|---|---|
| `spectral` (default), `umap_hdbscan`, `AHC` | existing 3D-Speaker clustering |
| `pyannote_ahc` | pyannote-audio agglomerative clustering |
| `vbx` | AHC initialisation + VBx (DiariZen implementation) with PLDA |

```yaml
cluster:
  name: vbx
  args: {plda_dir: /models/pyannote/speaker-diarization-community-1/plda,
         ahc_threshold: 0.7, Fa: 0.07, Fb: 0.8, lda_dim: 128, max_iters: 20,
         min_num_spks: 1, max_num_spks: 15}
```

`plda_dir` must contain `xvec_transform.npz` and `plda.npz`.

**VBx pairing:** the PLDA files are trained for WeSpeaker ResNet34 embeddings. Use
`embedding.name: wespeaker_resnet34` with `vbx`. With any other embedding the dimensions differ
(PLDA expects 256-d) and `vbx` stops with an error. Change `embedding` and `cluster` together. `ahc_threshold`, `Fa`, `Fb` are starting values; tune them on your data.
`loop_prob` (default 0) > 0 turns on the HMM (speaker-change penalty over consecutive windows), e.g. 0.5-0.9.
To refine an existing result with VB-HMM instead, see [4.7](#47-refine-a-result-with-vb-hmm-vbx_refinepy).

### Windowing (optional)

```yaml
chunk: {dur: 1.5, step: 0.75}   # embedding window / shift in seconds (API and recipe)
```

ReDimNet2 was trained on about 6 s crops, so try a larger `dur` if 1.5 s underperforms.

## 3. Hugging Face token

Not needed when all model paths are local. If a model is downloaded from the Hub (for example
`overlap.model` left as a hub id), export it; do not write it in YAML or commit it:

```bash
export HF_TOKEN=...            # or pass --hf_access_token
```

## 4. Run

### 4.1 One file, CLI

```bash
python speakerlab/bin/infer_diarization.py \
    --wav /data/meeting.wav --out_dir out/ \
    --backend_conf egs/3dspeaker/speaker-diarization/conf/diar_backends.yaml
```

Output: `out/meeting.rttm` (`--out_type json` for JSON). Useful flags:
`--include_overlap` (enable overlap detection, using `overlap:` from the config),
`--speaker_num N` (oracle speaker count), `--nprocs N` (worker processes; default = number of GPUs, else 1).

### 4.2 One file, Python

```python
from speakerlab.bin.infer_diarization import Diarization3Dspeaker

pipe = Diarization3Dspeaker(
    device="cuda",                       # or "cpu"
    include_overlap=True,
    backend_conf="egs/3dspeaker/speaker-diarization/conf/diar_backends.yaml",  # path or dict
)
segments = pipe("/data/meeting.wav", speaker_num=None)   # [[start, end, speaker_id], ...]
pipe.save_diar_output("meeting.rttm", wav_id="meeting")  # or .json
```

`backend_conf` can also be a dict:

```python
pipe = Diarization3Dspeaker(backend_conf={
    "embedding": {"name": "wespeaker_resnet34",
                  "checkpoint": "/models/community-1", "subfolder": "embedding"},
    "cluster": {"name": "vbx", "args": {"plda_dir": "/models/community-1/plda"}},
})
```

### 4.3 A whole directory

Build a list file and pass it as `--wav`; files are split across `--nprocs` processes.

```bash
ls /data/meetings/*.wav > wav.list
python speakerlab/bin/infer_diarization.py \
    --wav wav.list --out_dir out/ --nprocs 4 \
    --backend_conf egs/3dspeaker/speaker-diarization/conf/diar_backends.yaml
```

Or in Python (models are loaded once):

```python
import glob, os
from speakerlab.bin.infer_diarization import Diarization3Dspeaker

pipe = Diarization3Dspeaker(device="cuda", backend_conf="egs/3dspeaker/speaker-diarization/conf/diar_backends.yaml")
os.makedirs("out", exist_ok=True)
for wav in sorted(glob.glob("/data/meetings/*.wav")):
    pipe(wav)
    wav_id = os.path.splitext(os.path.basename(wav))[0]
    pipe.save_diar_output(f"out/{wav_id}.rttm", wav_id)
```

### 4.4 Staged recipe (`run_audio.sh`, with DER scoring)

```bash
cd egs/3dspeaker/speaker-diarization
bash run_audio.sh --backend_conf conf/diar_backends.yaml --include_overlap true --nj 4 --gpus "0 1 2 3"
```

Create `examples/wav.list` (one wav path per line; stage 1 only writes a downloaded demo when it is missing) and `examples/refrttm.list` (reference RTTMs, optional) first.
Stage 7 computes DER when reference RTTMs are present. Each stage can be run alone with
`--stage N --stop_stage N`. The recipe's embeddings are cached in `exp/embs/`, so after changing the
`embedding:`, `vad:` or `chunk:` section, delete that folder (or use a new `--exp`); changing only
`cluster:` can reuse it by running `--stage 5` (with `--include_overlap true` use `--stage 5 --stop_stage 6`,
otherwise the final RTTMs are not written). Stale overlap output is ignored when `--include_overlap false`.
With `conf/diar_backends.yaml` the default overlap model is a Hub id, so set `HF_TOKEN` or use a local model.

### 4.5 Score DER (pyannote.metrics)

`speakerlab/bin/compute_der_pyannote.py` reports DER and its parts per file and overall:
MS (missed detection), FA (false alarm) and SC (speaker confusion), each as a % of reference speech,
so MS + FA + SC = DER. The overall row is weighted by speech time.

`--ref` and `--hyp` each take a single `.rttm`, a directory of RTTMs (searched recursively) or a list file
with one path per line.

```bash
# one file each
python speakerlab/bin/compute_der_pyannote.py --ref ref/meeting.rttm --hyp out/meeting.rttm

# whole directories, matched by recording id; save a CSV
python speakerlab/bin/compute_der_pyannote.py --ref ref_dir/ --hyp out/ --collar 0.25 --csv der.csv
```

| Option | Meaning |
|---|---|
| `--collar S` | ignore errors within this window around reference boundaries (default 0) |
| `--skip_overlap` | do not score overlapping speech |
| `--uri_from filename` | match recordings by RTTM file name instead of column 2 (use when hypotheses have the id `default`, i.e. `save_diar_output` was called without `wav_id`) |
| `--uem FILE` | score only these regions; by default, the span covered by both RTTMs |
| `--csv FILE` | save the per-file table |

A reference with no hypothesis counts as all missed; a hypothesis with no reference is ignored (both are warned).
With one file on each side and different ids, the two are scored against each other.

### 4.6 Combine several systems (DOVER-Lap)

`speakerlab/bin/dover_lap_fusion.py` fuses the RTTMs of several systems (e.g. spectral, VBx and
pyannote AHC runs, or different embeddings) with DOVER-Lap (Raj et al., SLT 2021). It maps all speaker labels to a
common space and votes per region, so the output can contain overlapping speech. The code is copied from
`dover-lap` into `speakerlab/dover_lap/` (MIT); its output was checked to be byte-identical to upstream
on dover-lap's AMI example.

Each `--hyps` entry is **one system**: a single `.rttm`, a directory of RTTMs (searched recursively) or a list
file. `--out` ending in `.rttm` writes one RTTM; anything else is a directory with one `<id>.rttm` per recording.

```bash
# one recording, three systems
python speakerlab/bin/dover_lap_fusion.py \
    --hyps out_spectral/meeting.rttm out_vbx/meeting.rttm out_ahc/meeting.rttm --out fused/meeting.rttm

# whole directories (recordings matched by id), then score
python speakerlab/bin/dover_lap_fusion.py --hyps out_spectral/ out_vbx/ out_ahc/ --out out_fused/
python speakerlab/bin/compute_der_pyannote.py --ref ref_dir/ --hyp out_fused/
```

| Option | Meaning |
|---|---|
| `--uri_from filename` | match recordings by RTTM file name instead of column 2 (for hypotheses with the id `default`) |
| `--label_mapping greedy\|hungarian` | label mapping (default `greedy`) |
| `--second_maximal` | extra greedy matching pass |
| `--weight_type rank\|custom\|norm` | system weights; `rank` (default) uses `--dover_weight` (0.1) |
| `--custom_weight w1 w2 ...` | one weight per `--hyps` entry (same order), with `--weight_type custom`; any positive scale, normalised to sum to 1 (voting counts speakers as the rounded sum of weights) |
| `--gaussian_filter_std` | smoothing before voting (default 0.5; about 0.1 for fast turn-taking) |
| `--uem FILE` | trim all systems to these regions |
| `--random_seed` | DOVER-Lap shuffles the system order per recording; fixed seed (0) gives repeatable output |

Notes:
- With **exactly 2 systems**, DOVER-Lap uses Hungarian mapping, which needs `pip install spy-der` (compiled from
  source). Without it, greedy mapping is used and a warning is printed. 3 or more systems are usually better.
- A recording missing from some systems is fused from the systems that have it (a warning is printed); if
  only one system has it, that system's RTTM is copied.
- With one file per system but different ids (e.g. `default` and `meeting`), they are fused as one recording.
- DOVER-Lap shuffles the systems per recording, so the `--hyps` order and `--random_seed` mostly change only the
  speaker label names. They can change the result only in rare ties. On dover-lap's AMI example, 3 orders and 3
  seeds all gave identical segments and the same DER.

### 4.7 Refine a result with VB-HMM (`vbx_refine.py`)

VB-HMM (VBx, Landini et al. 2022) can start from the speaker labels of **any** system (spectral, `vbx`, a
DOVER-Lap fusion, ...) and correct them:
1. The input RTTM gives the speech regions and the starting speaker of each window.
2. Embeddings are extracted on short sliding windows (about 1.5 s every 0.25 s) inside those regions.
3. VBx re-estimates each speaker model with a PLDA and re-assigns every window. Its HMM penalises speaker
   changes (`--loopP`), which smooths fragmented turns and gives about 0.25 s boundaries.

It mainly reduces speaker confusion and short spurious turns.

Limits:
- It **cannot add a speaker**. It can drop one (`--Fb`).
- It does not change the speech regions, so missed speech and false alarms stay as in the input.
- VBx gives one speaker per window. With `--keep_overlap` (default), the overlapped speech of the input is put back
  afterwards; the speakers there are mapped to the refined labels.

The **embedding and its PLDA must match**:

| `--xvector` | Embedding + PLDA | Audio |
|---|---|---|
| `wespeaker_resnet34` (default) | WeSpeaker ResNet34 + PLDA of `pyannote/speaker-diarization-community-1` | 16 kHz (other rates are resampled) |
| `but_resnet101` | BUT ResNet101 x-vectors + BUT PLDA (models from the BUT VBx repo) | native 16 kHz **and 8 kHz** models |

**Default (WeSpeaker ResNet34)**, with the local community-1 copy (`cascade/cache/speaker-diarization-community-1`):

```bash
C1=/models/speaker-diarization-community-1
# one recording
python speakerlab/bin/vbx_refine.py --wav a.wav --init_rttm out_spectral/a.rttm --out out_refined/a.rttm \
    --emb_checkpoint $C1 --emb_subfolder embedding --plda_dir $C1/plda
# whole directory (recordings matched by id), then score
python speakerlab/bin/vbx_refine.py --wav wavs/ --init_rttm out_spectral/ --out out_refined/ \
    --emb_checkpoint $C1 --plda_dir $C1/plda --device cuda
python speakerlab/bin/compute_der_pyannote.py --ref ref_dir/ --hyp out_refined/
```

You can chain it with fusion: `dover_lap_fusion.py` → `vbx_refine.py --init_rttm out_fused/` → score.

**Switching to BUT ResNet101**

1. **Get the models.** They are not part of this repo (374 MB). They are in the BUT VBx repo
   (`https://github.com/BUTSpeechFIT/VBx`, the local copy is `cascade/VBHMM`) under `VBx/models/`:
   ```
   ResNet101_16kHz/  nnet/final.onnx  nnet/raw_81.pth.zip.part*   transform.h5  plda
   ResNet101_8kHz/   nnet/final.onnx  nnet/raw_195.pth.zip.part*  transform.h5  plda
   ```
   For the ONNX backend, the server only needs `nnet/final.onnx`, `transform.h5` and `plda` of each rate.
2. **Install** `h5py` (to read `transform.h5`) and, for the ONNX backend, `onnxruntime`
   (`onnxruntime-gpu` for CUDA). Both are in the optional section of `requirements_diar.txt`.
3. **Run:**
   ```bash
   # --model_dir: one rate folder, or the parent `models/` folder (the 8 kHz model is then used for audio
   # at <= 8 kHz, the 16 kHz model otherwise)
   python speakerlab/bin/vbx_refine.py --wav wavs/ --init_rttm out_spectral/ --out out_refined/ \
       --xvector but_resnet101 --model_dir /path/VBHMM/VBx/models
   ```
4. **Optional, PyTorch checkpoint instead of ONNX** (same embeddings; ONNX and PyTorch matched within 1e-6 in
   our test). Join and unzip the split checkpoint once, then add `--but_backend pytorch`:
   ```bash
   cd /path/VBHMM/VBx/models/ResNet101_16kHz/nnet && cat raw_81.pth.zip.part* > raw_81.pth.zip && unzip raw_81.pth.zip
   cd /path/VBHMM/VBx/models/ResNet101_8kHz/nnet  && cat raw_195.pth.zip.part* > raw_195.pth.zip && unzip raw_195.pth.zip
   python speakerlab/bin/vbx_refine.py ... --xvector but_resnet101 --model_dir /path/VBHMM/VBx/models --but_backend pytorch
   ```
   The `raw_*.pth` file in `nnet/` is found automatically.

8 kHz audio: with `but_resnet101` and the parent `models/` folder, 8 kHz files use the native 8 kHz model.
With `wespeaker_resnet34` they are upsampled to 16 kHz.

**Parameters**

| Option | Default | Meaning |
|---|---|---|
| `--loopP` | 0.9 (wespeaker), 0.99 (BUT) | probability of keeping the same speaker from one window to the next; higher = smoother, fewer short turns. 0 = no HMM (plain VB clustering) |
| `--Fa` | 0.07 (wespeaker), 0.3 (BUT) | scale of the acoustic evidence; higher = moves further from the input labels |
| `--Fb` | 0.8 (wespeaker), 17 (BUT) | speaker regularisation; higher = more speakers are dropped |
| `--init_smoothing` | 7.0 | how strongly the input labels are trusted at the start |
| `--lda_dim` | 128 | PLDA dimensions used |
| `--max_iters` | 40 | VB iterations |
| `--win`, `--step` | 1.5, 0.25 | window and step in seconds (wespeaker only; BUT is fixed at 1.44 / 0.24 s) |
| `--keep_overlap` / `--no_keep_overlap` | on | put back the input's overlapped speech |
| `--uri_from filename` | | match recordings by RTTM file name instead of column 2 |

Tuning notes:
- The wespeaker defaults use community-1's `Fa`/`Fb`. That pipeline does not use the HMM, so `loopP` = 0.9 is
  only a starting value. Tune `loopP`, `Fa` and `Fb` on a dev set with `compute_der_pyannote.py`.
- BUT published values with oracle VAD (from their run scripts): `run_example.sh` uses `Fa=0.3, Fb=17, loopP=0.99`;
  CALLHOME `Fa=0.4, Fb=17, loopP=0.40`; AMI `Fa=0.4, Fb=64, loopP=0.65`.
- If refinement makes a result worse, the input was probably already better than what the embedding/PLDA can
  support (e.g. a strong fine-tuned CAM++). Try a lower `--Fa`, or keep the input.

Checked here:
- The BUT x-vector extraction gives the same vectors and window times as BUT's `predict.py` on its example
  (1025 windows, max difference 1e-6). The ONNX and PyTorch backends agree.
- The windowing and merging steps are lossless: without the VB step, the output DER equals the input DER.
- VBx with the HMM recovers the true labels on synthetic data.

Not yet run here: the WeSpeaker ResNet34 path end to end (it needs `pyannote.audio`), and BUT's `transform.h5`
reading (it needs `h5py`). Run one file and check its DER first.

## 5. Switching components: quick recipes

| Goal | Config |
|---|---|
| Silero VAD | `vad: {name: silero}` |
| ReDimNet2 + spectral | `embedding: {name: redimnet2, ...}`, `cluster: {name: spectral, ...}` |
| pyannote overlap + CAM++ | `overlap: {name: pyannote, model: ...}` and run with `--include_overlap` |
| pyannote AHC clustering | `cluster: {name: pyannote_ahc, args: {threshold: 0.7}}` |
| VBx (matched) | `embedding: {name: wespeaker_resnet34, ...}`, `cluster: {name: vbx, ...}` |

## 5b. Ready-made config for the local `cascade/cache/` models

`egs/3dspeaker/speaker-diarization/conf/diar_cache.yaml` points at the models in `cascade/cache/`. Each section
has one active block and commented alternatives; to switch, comment one block and uncomment another:

| Section | Options in the file |
|---|---|
| `vad` | `fsmn` (`cache/speech_fsmn_vad_zh-cn-16k-common-pytorch`) / `silero` |
| `embedding` | `campplus` (`campplus_cn_common.bin`) / `eres2netv2` (`pretrained_eres2netv2.ckpt`) / `redimnet2` (`b6-vb2+vox2+cnc2_v0-lm.pt`, `repo_dir` = `cascade/redimnet2`) / `wespeaker_resnet34` (`speaker-diarization-community-1`, `subfolder: embedding`); ONNX: ReDimNet2 b6 int8, ReDimNet2 b3 fp32, CAM++ zh-en int8 (`onnx_model`, see section 2) |
| `overlap` | `pyannote` with `speaker-diarization-community-1`, `subfolder: segmentation` |
| `cluster` | `spectral` / `pyannote_ahc` / `vbx` (`plda_dir` = `.../speaker-diarization-community-1/plda`; pair with `wespeaker_resnet34`) |

```bash
python speakerlab/bin/infer_diarization.py --wav /data/meeting.wav --out_dir out/ \
    --backend_conf egs/3dspeaker/speaker-diarization/conf/diar_cache.yaml
```

## 6. Check your setup

Before a long run, on one short file:

1. Run with no `--backend_conf` (original pipeline) and keep the RTTM as a baseline.
2. Switch one component at a time and compare RTTMs (or DER with `run_audio.sh`).
3. If a model path is wrong, the CLI fails at start-up, before any audio is processed, because every
   model is built in the parent process first (and again in each worker).

## 7. Known limits

- Not yet run end to end on real audio; expect to adjust paths and thresholds.
- A file with no detected speech gives an empty result.
- Embedding batches are padded to equal length by circular padding (as in the original pipeline).
- `vbx` quality depends on the PLDA/embedding pairing and on `ahc_threshold`, `Fa`, `Fb`.
- The old 3D-Speaker version pins (numpy < 1.24 etc.) are not used in this environment.

## 8. Layout

```
speakerlab/diar_backends/
  vad.py          build_vad()               fsmn / silero
  embedding.py    build_embedder()          campplus / eres2net / redimnet2 / wespeaker_resnet34 (+ ONNX: onnx_model)
  overlap.py      build_overlap_detector()  segmentation3 / pyannote
  clustering.py   build_clustering()        spectral / umap_hdbscan / AHC / pyannote_ahc / vbx
  vbx_core.py     VBx (copied from DiariZen, Apache-2.0; HMM forward-backward added from BUT VBx)
speakerlab/bin/infer_diarization.py         API + CLI (--backend_conf)
speakerlab/bin/compute_der_pyannote.py      DER / MS / FA / SC with pyannote.metrics
speakerlab/bin/dover_lap_fusion.py          DOVER-Lap fusion of several systems' RTTMs
speakerlab/bin/vbx_refine.py                VB-HMM refinement of any RTTM
speakerlab/dover_lap/                       DOVER-Lap (copied from dover-lap, MIT)
speakerlab/vbhmm/                           BUT ResNet101 x-vectors + PLDA reader (copied from BUT VBx, Apache-2.0)
egs/3dspeaker/speaker-diarization/
  conf/diar_backends.yaml                   sample config
  conf/diar_cache.yaml                      config for the local cascade/cache models
  run_audio.sh, local/*.py                  staged recipe (--backend_conf)
../quantization/                            export / int8-quantize / evaluate the embedding models in ONNX (own README)
```

## 9. Beta features (testing)

> **Status: beta, for testing.** Last updated **2026-12-18**. Every option below is **off by default**: without
> them, all commands give exactly the same output as the stable version described in sections 1–8.
> Remove the option (or the `beta:` block) to go back to the stable behaviour.

### 9.1 What changed compared with the previous version

| Date | Area | Change | Files | Default |
|---|---|---|---|---|
| 2026-12-15 | Overlap detection (`--include_overlap`) | New `overlap.beta` options against fragmented output (speaker switches / pieces < 0.3 s where nobody overlaps): keep the clustering speaker outside overlaps, minimum overlap length, stricter track mapping, score smoothing, minimum run length | `speakerlab/bin/infer_diarization.py`, `conf/diar_backends.yaml` (commented example) | off |
| 2026-12-15 | DOVER-Lap fusion | New `--trust SYSTEM` (+ `--names`, `--trust_min_dur`): in single-speaker regions where the systems disagree on who speaks, one chosen system decides. Also removes the tie case (e.g. 0.2 + 0.3 vs 0.5) that output two speakers (fake overlap) | `speakerlab/bin/dover_lap_fusion.py`, `speakerlab/dover_lap/src/{doverlap,label_mapping,label_voting}.py`, `speakerlab/dover_lap/src/voting/average.py` | off |
| 2026-12-15 (rev 2) | DOVER-Lap fusion | Trust rule narrowed: after label mapping, trust applies **only** to single-speaker regions (every system has exactly one speaker) where **all** systems name **different** mapped speakers (e.g. 0 / 1 / 2); all other regions (full agreement, 2-vs-1, a system silent, a system overlapping) use the original vote. New `--min_dur` (default **0.1 s with `--trust`**, 0 otherwise): removes output turns shorter than this and joins same-speaker gaps shorter than this | `speakerlab/bin/dover_lap_fusion.py`, `speakerlab/dover_lap/src/voting/average.py` | off |
| 2026-12-15 | Tools | New read-only `rttm_stats.py`: fragmentation statistics to compare outputs side by side | `speakerlab/bin/rttm_stats.py` (new) | — |
| 2026-12-18 | Speaker embedding | New `embedding.onnx_model` (+ `onnx_threads`, `onnx_providers`, `onnx_batch`): run CAM++ / ERes2Net(V2) / ReDimNet2 with ONNX Runtime, fp32 or int8. New names `campplus_3dspeaker`, `eres2net_large_3dspeaker`. Export / quantization / evaluation scripts in `cascade/quantization/` (see section 2 and that README) | `speakerlab/diar_backends/embedding.py`, `conf/diar_backends.yaml`, `conf/diar_cache.yaml` (commented examples), `cascade/quantization/` (new) | off (unset = PyTorch) |

Why: user feedback on the meeting-note output: *"Có hiện tượng bị cắt vụn: trong 1 đoạn khoảng 2-3s thậm chí là
không overlap, nhưng lại có 2-3 speakers và bị cắt thành các segment rất ngắn <0.2/0.3s"*, and the request to let
DOVER-Lap trust one system instead of picking blindly when the systems disagree.

Tested so far on synthetic data only (no real audio yet). With all options off, the outputs were checked to be
identical to the previous version (overlap post-processing: same frame matrix; DOVER-Lap: byte-identical RTTMs
for several seeds, weights and 2/3 systems).

### 9.2 Overlap post-processing (`overlap.beta`)

User feedback: in 2–3 s with **no real overlap**, the output can switch between 2–3 speakers in pieces
shorter than 0.2–0.3 s. Causes found in `post_process`:
1. Each ~17 ms frame re-chooses its speakers from the segmentation scores, **also where there is no overlap**
   (count = 1), so the segmentation can overrule the clustering inside a turn, and the winner can flip frame
   by frame when two speakers score about the same.
2. A segmentation track is mapped to a clustered speaker with only one shared frame as evidence.
3. Very short bursts of count = 2 become overlaps; there is no minimum duration.

Beta options in the backend YAML, **all off by default** (output identical to before):

```yaml
overlap:
  name: segmentation3
  beta:
    keep_single: true        # count <= 1: keep the clustering label; segmentation only ADDS a 2nd speaker in overlap
    min_overlap_dur: 0.3     # count >= 2 runs shorter than this (s) -> count = 1
    min_map_ratio: 0.5       # map a local track only if >= 50% of its active frames match the clustered speaker
    smooth_dur: 0.3          # moving average (s) on the speaker scores used for ranking (no flip-flopping)
    min_seg_dur: 0.3         # drop a speaker run shorter than this (s) if another speaker covers all of it
```

- `keep_single` + `min_overlap_dur` is the suggested starting point. On a synthetic test (A/B flicker inside
  A's turn + one real 1 s overlap) they removed all fake pieces and kept the real overlap.
- `min_seg_dur` never removes speech time: a run is dropped only where another speaker is active on every frame.
- Unknown keys are rejected (typo protection). Only `infer_diarization.py` uses these options; the recipe's
  `local/refine_with_OD.py` still runs the original logic.
- Measure the effect with `speakerlab/bin/rttm_stats.py` (9.4).

### 9.3 DOVER-Lap trust mode (`--trust`)

DOVER-Lap first **maps the speaker labels** of all systems to one common label set (so "speaker 1" is the same
person in every system). After that, some regions are heard as **one** speaker by every system, but **every** system
names a **different** (mapped) speaker there, e.g. eres2netv2 → 0, redimnet2 → 1, nemotron → 2. There is no
majority, so the weighted vote is close to arbitrary. `--trust SYSTEM` makes one system decide the speaker in those regions:

```bash
python speakerlab/bin/dover_lap_fusion.py --hyps eres/ redimnet/ nemotron/ \
    --names eres2netv2 redimnet2 nemotron --weight_type custom --custom_weight 0.2 0.3 0.5 \
    --trust nemotron --out fused_trust/
```

| Option | Meaning |
|---|---|
| `--trust SYSTEM` | name (from `--names`, default: folder / file name of each `--hyps` entry) or 1-based index. Off by default |
| `--trust_min_dur S` | only regions at least S seconds long are decided by trust (default 0 = all) |
| `--min_dur S` | remove output turns shorter than S seconds, then join same-speaker turns separated by a gap shorter than S (so no hole is left inside a turn). Default **0.1 with `--trust`**, 0 (keep all, as before) without it |

Which rule decides each region (regions are cut at every boundary of every system):

| Region (after label mapping) | Decided by |
|---|---|
| Every system has exactly **one** speaker and **all** name **different** speakers (0 / 1 / 2) | the **trusted** system's speaker (`--trust redimnet2` → 1) |
| Every system has one speaker, full or partial agreement (0 / 0 / 0, 0 / 0 / 1) | original vote |
| Any system is silent there, or any system has 2+ speakers (overlap) | original vote, unchanged |

- Trust does not depend on the weights, and it never creates or removes overlap: overlap only comes from the
  vote, in regions where some system already reports overlap.
- Each recording logs e.g. `trust=nemotron: 12 single-speaker region(s) (8.4 s) where all systems name
  different speakers (after label mapping) -> trusted speaker; 65 region(s) left to the original vote`, and,
  if any, `min_dur=0.10s: removed 3 turn(s) (0.17 s), joined 2 same-speaker gap(s)`.
- Synthetic check: a 0.05 s flip of the trusted system inside another speaker's turn is removed and the turn is
  joined again (6–7 s + 7.05–12 s → 6–12 s).
- Known (not changed): the vote counts speakers as `round(sum of weights)`, and numpy rounds 0.5 down to 0. With
  0.2/0.3/0.5, speech found only by eres2netv2 + redimnet2 (0.5) or only by nemotron (0.5) is **dropped** from
  the output. Such regions have a silent system, so trust does not apply to them.

### 9.4 Fragmentation statistics (`rttm_stats.py`)

Read-only comparison of RTTM outputs, one column set per system (file, directory or list):

```bash
python speakerlab/bin/rttm_stats.py out_orig/ out_beta/ fused_vote/ fused_trust/ \
    --names orig overlap_beta vote trust          # --per_file for one row per recording
```

Columns: `segs`, segments `<0.2s` / `<0.3s` / `<0.5s`, `spk`, `speech_min`, `ovl_%` (overlap as % of speech),
`chg/min` (speaker changes per speech minute), `busy3s` (3 s windows with >= 3 speakers) and `busy3s_noov`
(the same without any overlap: the reported "2–3 speakers in 2–3 s" symptom).

### 9.5 Suggested test

```bash
# A) overlap beta: same recordings, without / with the beta block
python speakerlab/bin/infer_diarization.py --wav wavs.list --out_dir out_orig --include_overlap --backend_conf conf/diar_backends.yaml
python speakerlab/bin/infer_diarization.py --wav wavs.list --out_dir out_beta --include_overlap --backend_conf conf/diar_backends_beta.yaml
# B) DOVER-Lap: vote vs trust
python speakerlab/bin/dover_lap_fusion.py --hyps eres/ redimnet/ nemotron/ --names eres2netv2 redimnet2 nemotron \
    --weight_type custom --custom_weight 0.2 0.3 0.5 --out fused_vote/
python speakerlab/bin/dover_lap_fusion.py --hyps eres/ redimnet/ nemotron/ --names eres2netv2 redimnet2 nemotron \
    --weight_type custom --custom_weight 0.2 0.3 0.5 --trust nemotron --out fused_trust/
# C) compare, then score DER if a reference exists, and listen to the reported recordings
python speakerlab/bin/rttm_stats.py out_orig/ out_beta/ fused_vote/ fused_trust/ --names orig beta vote trust
python speakerlab/bin/compute_der_pyannote.py --ref ref_dir/ --hyp fused_trust/
```
(`conf/diar_backends_beta.yaml` = a copy of `diar_backends.yaml` with the `beta:` block uncommented.)
