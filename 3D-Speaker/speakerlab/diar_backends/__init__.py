import yaml

from .embedding import build_embedder
from .overlap import build_overlap_detector, needs_hf_token
from .clustering import build_clustering
from .vad import build_vad

DEFAULT_CLUSTER = {
    'name': 'spectral',
    'args': {
        'mer_cos': 0.8, 'min_num_spks': 1, 'max_num_spks': 15,
        'min_cluster_size': 4, 'oracle_num': None, 'pval': 0.012,
    },
}


def load_backend_config(path=None):
    """Read the optional backends YAML (sections: vad, embedding, overlap, cluster, chunk). Empty -> defaults."""
    if not path:
        return {}
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}
