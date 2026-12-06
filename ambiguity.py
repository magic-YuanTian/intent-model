"""Ambiguity entropy of a question, separate from the model's own uncertainty.

Offline (confusable.py) every atom a gets its alternatives b with a strength s(a, b): the chance
that a question about a leaves the choice between a and b open. For a question that asks for a,
the reading is then a with probability 1 - s/2 and b with probability s/2 (several alternatives
share the open part equally), and the ambiguity of that mention is the entropy of this option set.

Online, the calibrated P(a | question) says whether the question asks for a at all:

    H_amb(q)   = max_a  presence(a) * H(options of a),   presence(a) = sqrt(P(a | q))
    H_model(q) = sum_a  binary entropy of P(a | q)       (what the model itself is unsure about)
"""
from __future__ import annotations

import numpy as np

from confusable import atom_alternatives


def option_entropy(W: np.ndarray) -> np.ndarray:
    """Entropy of the option set {a} + alternatives, for every atom a. W[a, b] = strength."""
    H = np.zeros(len(W), dtype=np.float32)
    for a in np.flatnonzero(W.any(1)):
        s = W[a][W[a] > 0]
        open_ = s.max()                                   # chance that the choice is open at all
        k = len(s) + 1
        p = np.concatenate([[1 - open_ + open_ / k], np.full(len(s), open_ / k)])
        H[a] = -(p * np.log(p)).sum()
    return H


def ambiguity(P: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H_amb per question, index of the atom that carries it)."""
    S = np.sqrt(P) * option_entropy(W)
    return S.max(1), S.argmax(1)


def model_entropy(P: np.ndarray) -> np.ndarray:
    p = np.clip(P, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)).sum(1)
