#!/usr/bin/env python3
"""Score every system under <output.root>/stm/ (or a given list) against the benchmark reference.

    python evaluate.py                                   # all systems found
    python evaluate.py +systems='[whisper-large-v3-turbo-ft__diar-gt]'
    python evaluate.py eval.tcpwer_collar=2 eval.normalize.lowercase=false
"""
import glob
import os

import hydra
from omegaconf import DictConfig

from src.eval_runner import score_systems


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    stm_root = os.path.join(cfg.output.root, "stm")
    dirs = {os.path.basename(d): d for d in glob.glob(os.path.join(stm_root, "*")) if os.path.isdir(d)}
    if cfg.get("systems"):
        dirs = {k: v for k, v in dirs.items() if k in set(cfg.systems)}
    if not dirs:
        raise SystemExit(f"no system STM dir under {stm_root}")
    score_systems(cfg, dirs)


if __name__ == "__main__":
    main()
