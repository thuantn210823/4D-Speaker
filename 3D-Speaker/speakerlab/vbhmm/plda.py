# Licensed under the Apache License, Version 2.0 (see LICENSE in this folder).
#
# BUT ResNet101 PLDA back-end for VBx, following BUTSpeechFIT/VBx VBx/vbhmm.py.
# Returns the same (xvec_tf, plda_tf, plda_psi) triple as speakerlab.diar_backends.vbx_core.vbx_setup,
# so both back-ends plug into the same VBx code.

import os

import numpy as np
from scipy.linalg import eigh

from speakerlab.vbhmm.kaldi_utils import read_plda


def _l2_norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def but_plda_setup(model_dir, transform_file=None, plda_file=None):
    """model_dir: e.g. .../VBx/models/ResNet101_16kHz (contains `transform.h5` and `plda`)."""
    transform_file = transform_file or os.path.join(model_dir, 'transform.h5')
    plda_file = plda_file or os.path.join(model_dir, 'plda')
    for f in (transform_file, plda_file):
        if not os.path.isfile(f):
            raise FileNotFoundError("BUT VBx back-end file not found: %s" % f)
    try:
        import h5py
    except ImportError:
        raise ImportError('Package "h5py" is needed to read BUT transform.h5. Install it with "pip install h5py".')
    with h5py.File(transform_file, 'r') as f:
        mean1 = np.array(f['mean1'])
        mean2 = np.array(f['mean2'])
        lda = np.array(f['lda'])

    plda_mu, plda_tr, plda_psi = read_plda(plda_file)
    W = np.linalg.inv(plda_tr.T.dot(plda_tr))
    B = np.linalg.inv((plda_tr.T / plda_psi).dot(plda_tr))
    acvar, wccn = eigh(B, W)
    plda_psi = acvar[::-1]
    plda_tr = wccn.T[::-1]

    def xvec_tf(x):  # centering, LDA, length norm (as vbhmm.py)
        return _l2_norm(lda.T.dot(_l2_norm(x - mean1).T).T - mean2)

    def plda_tf(x0, lda_dim=lda.shape[1]):
        return (x0 - plda_mu).dot(plda_tr.T)[:, :lda_dim]

    xvec_tf.emb_dim = int(mean1.shape[0])
    return xvec_tf, plda_tf, plda_psi
