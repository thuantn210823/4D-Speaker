import os

from omegaconf import OmegaConf


def diar_dir(bench_dir, rttm_dir_gt, name):
    """gt -> the benchmark's GT RTTM dir; anything else -> <bench_dir>/rttm-<name> (or an absolute path)."""
    if name in (None, "", "gt"):
        return rttm_dir_gt
    if os.path.isabs(str(name)):
        return name
    return os.path.join(bench_dir, f"rttm-{name}")


def lang_of(name, mapping):
    for k, v in mapping.items():
        if k in name:
            return v
    return None


def register():
    if not OmegaConf.has_resolver("diar_dir"):
        OmegaConf.register_new_resolver("diar_dir", diar_dir)
