#!/usr/bin/env python3
"""
Speaker-attributed ASR on ONE benchmark + ONE diarization source: RTTM -> ASR -> STM (+ metrics).
For many datasets x diarization systems at once, use run_matrix.py.

    python run_asr.py                                              # viettin-close, GT segments, whisper ft
    python run_asr.py asr-models@asr=granite-g5l1-30000
    python run_asr.py data.rttm_name=nemotron                      # system diarization: <benchmark.dir>/rttm-nemotron
    python run_asr.py -m asr-models@asr=whisper-large-v3-turbo,granite-g5l1-30000
    # single audio + single RTTM (uttid = audio file stem; RTTM file name does not matter)
    python run_asr.py data.wav=/x/meeting1.wav data.rttm=/y/meeting1_dover.rttm data.rttm_name=dover \
        output.root=outputs/meeting1 eval.enabled=false
    # short segments (< segment.min_dur): placeholder text (default) | drop | decode
    python run_asr.py ... segment.min_dur=0.3 segment.short_action=drop
"""
import logging
import os

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.eval_runner import score_systems
from src.pipeline import transcribe_set
from src.resolvers import register

register()
log = logging.getLogger("spk_asr")


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    log.info("config:\n%s", OmegaConf.to_yaml(cfg))
    model = instantiate(cfg.asr, _convert_="all")
    model.set_language(cfg.benchmark.get("language"))
    wav, rttm = cfg.data.get("wav"), cfg.data.get("rttm")
    if bool(wav) != bool(rttm):
        raise SystemExit("single-file mode needs both data.wav and data.rttm")
    audio_src, rttm_src = (wav, rttm) if wav else (cfg.data.audio_dir, cfg.data.rttm_dir)
    transcribe_set(model, audio_src, rttm_src, cfg.output.stm_dir, cfg.segment,
                   cfg.data.sample_rate, cfg.data.audio_ext, cfg.data.files, cfg.output.overwrite,
                   cfg.output.channel, cfg.output.write_empty, tag=f"[{cfg.benchmark.name}|{cfg.data.rttm_name}|{cfg.approach}]",
                   approach=cfg.approach, match=cfg.match)
    if cfg.eval.enabled:
        score_systems(cfg, {os.path.basename(os.path.normpath(cfg.output.stm_dir)): cfg.output.stm_dir})


if __name__ == "__main__":
    main()
