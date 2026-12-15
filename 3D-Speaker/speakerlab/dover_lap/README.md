# DOVER-Lap (vendored)

Copied from https://github.com/desh2608/dover-lap (version 1.3.2), MIT license (see `LICENSE`; upstream `setup.py` metadata says Apache-2.0, the LICENSE file is MIT).

Raj, D., García-Perera, L.P., Huang, Z., Watanabe, S., Povey, D., Stolcke, A., Khudanpur, S.
"DOVER-Lap: A Method for Combining Overlap-aware Diarization Outputs", IEEE SLT 2021.

Changes from upstream:
- imports renamed `dover_lap.` -> `speakerlab.dover_lap.`;
- `HungarianMap` (needs the compiled `spy-der` package) is imported only when used. With exactly 2 systems,
  upstream always uses Hungarian mapping; if `spy-der` is not installed, greedy mapping is used instead
  (with a warning). Explicit `--label_mapping hungarian` still requires `spy-der`.

- BETA (not upstream, off by default): trust mode. `DOVERLap.combine_turns_list(..., trust_index=k)` makes
  system `k` decide the speaker of single-speaker regions (every system has exactly one speaker) where ALL
  systems name different speakers after label mapping (e.g. 0/1/2); all other regions (incl. 2-vs-1) keep the original weighted vote
  (`src/voting/average.py`). `LabelMapping.get_mapped_turns_list(..., return_order=True)` also returns the
  system order after mapping, so the trusted system is found after the Hungarian re-sort. With
  `trust_index=None` the output is identical to upstream.

Command-line entry point: `speakerlab/bin/dover_lap_fusion.py`.
