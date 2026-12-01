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
| `eres2net` | ERes2Net (huge) | same |
| `eres2netv2` | ERes2NetV2 192-d | same |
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
`dover-lap` into `speakerlab/dover_lap/` (Apache-2.0); its output was checked to be byte-identical to upstream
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
| `embedding` | `campplus` (`campplus_cn_common.bin`) / `eres2netv2` (`pretrained_eres2netv2.ckpt`) / `redimnet2` (`b6-vb2+vox2+cnc2_v0-lm.pt`, `repo_dir` = `cascade/redimnet2`) / `wespeaker_resnet34` (`speaker-diarization-community-1`, `subfolder: embedding`) |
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
  embedding.py    build_embedder()          campplus / eres2net / redimnet2 / wespeaker_resnet34
  overlap.py      build_overlap_detector()  segmentation3 / pyannote
  clustering.py   build_clustering()        spectral / umap_hdbscan / AHC / pyannote_ahc / vbx
  vbx_core.py     VBx (copied from DiariZen, Apache-2.0)
speakerlab/bin/infer_diarization.py         API + CLI (--backend_conf)
speakerlab/bin/compute_der_pyannote.py      DER / MS / FA / SC with pyannote.metrics
speakerlab/bin/dover_lap_fusion.py          DOVER-Lap fusion of several systems' RTTMs
speakerlab/dover_lap/                       DOVER-Lap (copied from dover-lap, Apache-2.0)
egs/3dspeaker/speaker-diarization/
  conf/diar_backends.yaml                   sample config
  conf/diar_cache.yaml                      config for the local cascade/cache models
  run_audio.sh, local/*.py                  staged recipe (--backend_conf)
```
