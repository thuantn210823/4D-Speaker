# Copyright 2019 Lukas Burget (burget@fit.vutbr.cz)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from BUTSpeechFIT/VBx (VBx/kaldi_utils.py): only `read_plda` is kept and the `kaldi_io`
# dependency is removed (binary float/double and text PLDA files; compressed/sparse matrices are not
# used by PLDA files and are not supported).

import struct

import numpy as np


def read_plda(path):
    """Load a PLDA model in Kaldi format (binary or text).

    Returns (mu, tr, psi) in the Kaldi parametrisation:
      mu  - mean vector
      tr  - transform whitening the within-class and diagonalising the across-class covariance
      psi - diagonal of the across-class covariance in the transformed space
    """
    with open(path, 'rb') as fd:
        binary = fd.read(2)
        if binary == b'\x00B':
            assert fd.read(7) == b'<Plda> '
            plda_mean = _read_vec_binary(fd)
            plda_trans = _read_mat_binary(fd)
            plda_psi = _read_vec_binary(fd)
        else:
            assert binary + fd.read(5) == b'<Plda> '
            plda_mean = np.array(fd.readline().decode().strip(' \n[]').split(), dtype=float)
            assert fd.read(2) == b' ['
            plda_trans = _read_mat_ascii(fd)
            plda_psi = np.array(fd.readline().decode().strip(' \n[]').split(), dtype=float)
        assert fd.read(8) == b'</Plda> '
    return plda_mean, plda_trans, plda_psi


def _read_vec_binary(fd):
    kind = fd.read(3)
    if kind == b'FV ':
        dtype, size = 'float32', 4
    elif kind == b'DV ':
        dtype, size = 'float64', 8
    else:
        raise ValueError('Unsupported Kaldi vector type %r' % kind)
    assert fd.read(1) == b'\4'  # int size
    dim = struct.unpack('<i', fd.read(4))[0]
    return np.frombuffer(fd.read(dim * size), dtype=dtype)


def _read_mat_binary(fd):
    header = fd.read(3).decode()
    if header == 'FM ':
        dtype, size = 'float32', 4
    elif header == 'DM ':
        dtype, size = 'float64', 8
    else:
        raise ValueError("Unsupported Kaldi matrix type '%s' in PLDA file" % header)
    _, rows, _, cols = np.frombuffer(fd.read(10), dtype='int8,int32,int8,int32', count=1)[0]
    return np.frombuffer(fd.read(rows * cols * size), dtype=dtype).reshape(rows, cols)


def _read_mat_ascii(fd):
    rows = []
    while True:
        line = fd.readline().decode()
        if not line:
            raise ValueError('Unexpected end of file in Kaldi text matrix')
        fields = line.split()
        if not fields:
            continue
        end = fields[-1] == ']'
        if end:
            fields = fields[:-1]
        if fields:
            rows.append(np.array(fields, dtype=float))
        if end:
            return np.vstack(rows)
