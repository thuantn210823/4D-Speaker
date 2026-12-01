# Pluggable clustering backends. Every backend is callable as
#   labels = backend(embeddings[N, D], speaker_num=None)  ->  int array [N]
#
# Config:
#   cluster:
#     name: spectral | umap_hdbscan | AHC     # existing 3D-Speaker clustering (CommonClustering)
#         | pyannote_ahc                      # pyannote-audio AgglomerativeClustering
#         | vbx                               # AHC init + VBx (DiariZen implementation) with PLDA
#     args: {...}
# The legacy form `cluster: {obj: ..., args: ...}` still works.

import os

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans

from speakerlab.utils.builder import build
from speakerlab.utils.config import Config


def _relabel(labels):
    _, inv = np.unique(labels, return_inverse=True)
    return inv.astype(int)


class PyannoteAHC:
    """pyannote-audio AgglomerativeClustering applied to a plain [N, D] embedding matrix."""

    def __init__(self, threshold=0.7, method='centroid', min_cluster_size=1,
                 min_num_spks=1, max_num_spks=15, metric='cosine'):
        from pyannote.audio.pipelines.clustering import AgglomerativeClustering
        self.ac = AgglomerativeClustering(metric=metric)
        self.ac.instantiate({'method': method, 'threshold': threshold,
                             'min_cluster_size': min_cluster_size})
        self.min_num_spks = min_num_spks
        self.max_num_spks = max_num_spks

    def __call__(self, X, speaker_num=None, **kwargs):
        X = np.array(X, dtype=np.float64, copy=True)  # cluster() normalises in place
        n = X.shape[0]
        if n <= 1:
            return np.zeros(n, dtype=int)
        labels = self.ac.cluster(
            X,
            min_clusters=max(1, min(self.min_num_spks, n)),
            max_clusters=max(1, min(self.max_num_spks, n)),
            num_clusters=min(speaker_num, n) if speaker_num else None,
        )
        return _relabel(labels)


class VBxCluster:
    """AHC initialisation followed by VBx re-clustering (BUT VBx / DiariZen).

    plda_dir must contain xvec_transform.npz and plda.npz. These are trained for WeSpeaker
    ResNet34 embeddings; with other embeddings VBx still runs but is mismatched.
    Hyper-parameters (ahc_threshold, Fa, Fb) are starting points and should be tuned.
    """

    def __init__(self, plda_dir, ahc_threshold=0.7, Fa=0.07, Fb=0.8, lda_dim=128,
                 max_iters=20, loop_prob=0.0, min_num_spks=1, max_num_spks=15):
        from speakerlab.diar_backends.vbx_core import vbx_setup
        self.xvec_tf, self.plda_tf, self.plda_psi = vbx_setup(plda_dir)
        self.emb_dim = int(np.load(os.path.join(plda_dir, 'xvec_transform.npz'))['mean1'].shape[0])
        self.ahc_threshold = ahc_threshold
        self.Fa, self.Fb = Fa, Fb
        self.lda_dim = lda_dim
        self.max_iters = max_iters
        self.loop_prob = loop_prob
        self.min_num_spks = min_num_spks
        self.max_num_spks = max_num_spks

    def __call__(self, X, speaker_num=None, **kwargs):
        from speakerlab.diar_backends.vbx_core import cluster_vbx, l2_norm
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if n <= 1:
            return np.zeros(n, dtype=int)

        if X.shape[1] != self.emb_dim:
            raise ValueError(
                "VBx PLDA expects %d-d embeddings but got %d-d. The PLDA was trained for WeSpeaker ResNet34; "
                "set embedding.name: wespeaker_resnet34 together with cluster.name: vbx." % (self.emb_dim, X.shape[1]))
        Xn = l2_norm(X)
        ahc = fcluster(linkage(Xn, method='centroid', metric='euclidean'),
                       self.ahc_threshold, criterion='distance') - 1
        ahc = _relabel(ahc)

        fea = self.plda_tf(self.xvec_tf(X), lda_dim=self.lda_dim)
        q, sp = cluster_vbx(ahc, fea, self.plda_psi[:self.lda_dim], self.Fa, self.Fb,
                            loopProb=self.loop_prob, maxIters=self.max_iters)
        keep = sp > 1e-7
        labels = q[:, keep].argmax(1)
        k = int(keep.sum())

        target = None
        if speaker_num:
            target = min(speaker_num, n)
        elif k < self.min_num_spks:
            target = min(self.min_num_spks, n)
        elif k > self.max_num_spks:
            target = self.max_num_spks
        if target is not None and target != k:
            labels = KMeans(n_clusters=target, n_init=3, random_state=42).fit_predict(Xn)
        return _relabel(labels)


_LEGACY = ('spectral', 'umap_hdbscan', 'AHC')


def build_clustering(conf):
    """conf: the `cluster` section (dict)."""
    if 'obj' in conf:  # legacy 3D-Speaker form
        return build('cluster', Config({'cluster': conf}))
    name = conf['name']
    args = dict(conf.get('args', {}))
    if name in _LEGACY:
        from speakerlab.process.cluster import CommonClustering
        return CommonClustering(cluster_type=name, **args)
    if name == 'pyannote_ahc':
        return PyannoteAHC(**args)
    if name == 'vbx':
        return VBxCluster(**args)
    raise ValueError("Unknown clustering backend '%s'. Supported: %s" %
                     (name, list(_LEGACY) + ['pyannote_ahc', 'vbx']))
