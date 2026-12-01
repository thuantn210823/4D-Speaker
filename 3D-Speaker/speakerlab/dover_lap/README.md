# DOVER-Lap (vendored)

Copied from https://github.com/desh2608/dover-lap (version 1.3.2), MIT license (see `LICENSE`; upstream `setup.py` metadata says Apache-2.0, the LICENSE file is MIT).

Raj, D., García-Perera, L.P., Huang, Z., Watanabe, S., Povey, D., Stolcke, A., Khudanpur, S.
"DOVER-Lap: A Method for Combining Overlap-aware Diarization Outputs", IEEE SLT 2021.

Changes from upstream:
- imports renamed `dover_lap.` -> `speakerlab.dover_lap.`;
- `HungarianMap` (needs the compiled `spy-der` package) is imported only when used. With exactly 2 systems,
  upstream always uses Hungarian mapping; if `spy-der` is not installed, greedy mapping is used instead
  (with a warning). Explicit `--label_mapping hungarian` still requires `spy-der`.

Command-line entry point: `speakerlab/bin/dover_lap_fusion.py`.
