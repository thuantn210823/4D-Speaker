# BUT VBx parts (vendored)

Code copied from https://github.com/BUTSpeechFIT/VBx (Apache-2.0, see `LICENSE`).
The local copy is `cascade/VBHMM`.

Landini, F., Profant, J., Diez, M., Burget, L. "Bayesian HMM clustering of x-vector sequences (VBx) in speaker
diarization: theory, implementation and analysis on standard tasks", Computer Speech & Language 71, 2022.

| File | Source | Changes |
|---|---|---|
| `features.py` | `VBx/features.py` | none |
| `resnet.py` | `VBx/models/resnet.py` | none |
| `kaldi_utils.py` | `VBx/kaldi_utils.py` | only `read_plda` is kept; no `kaldi_io` dependency |
| `xvector.py` | `VBx/predict.py` | extraction loop as a class (`BUTXvectorExtractor`), in memory, ONNX or PyTorch |
| `plda.py` | `VBx/vbhmm.py` (PLDA / transform part) | returns `(xvec_tf, plda_tf, plda_psi)` like `diar_backends/vbx_core.vbx_setup` |

Not copied:
- The VB-HMM itself is already in `speakerlab/diar_backends/vbx_core.py`. BUT's HMM `forward_backward` was added
  there.
- The recipes, scoring, data lists and **model files**. The models (`VBx/models/ResNet101_{16,8}kHz`, 374 MB)
  stay outside this repo; pass their folder with `--model_dir`.

Check: on BUT's example (`ES2005a`), `BUTXvectorExtractor` gives the same 1025 x-vectors and times as
`predict.py --backend onnx` (max difference 1e-6). The PyTorch checkpoint `raw_81.pth` agrees with the ONNX
model within 1e-6.

Entry point: `speakerlab/bin/vbx_refine.py --xvector but_resnet101` (see README_diar.md, section 4.7).
