"""Retained class statistics and the exact class-support gate (spec section 5).

The fast path is permitted only when the class support of the retained training data
exactly matches the class support of the persistent synthetic labels: ``C_R == C_b``.
"""
from dataclasses import dataclass
from typing import Dict, Set

import torch


@dataclass
class ClassStatistics:
    n_R_per_class: Dict[int, int]        # N_{R,c}  (retained train-node count per class)
    retained_classes: Set[int]          # C_R
    synthetic_classes: Set[int]         # C_b
    retained_class_priors: Dict[int, float]  # pi_c^R

    @property
    def gate_passes(self) -> bool:
        return self.retained_classes == self.synthetic_classes


def retained_train_counts(retained_clients, num_classes) -> Dict[int, int]:
    """N_{R,c} = sum over retained clients of train nodes of class c.

    ``retained_clients`` are ``probes.RetainedClient`` wrappers carrying per-class train
    indices.
    """
    counts = {c: 0 for c in range(num_classes)}
    for rc in retained_clients:
        for c, idx in rc.train_idx_by_class.items():
            counts[c] += int(idx.numel())
    return counts


def compute_retained_class_statistics(retained_clients, labels, num_classes) -> ClassStatistics:
    n_R = retained_train_counts(retained_clients, num_classes)
    retained_classes = {c for c, n in n_R.items() if n > 0}
    synth = {int(c) for c in torch.unique(labels).tolist()}
    total = sum(n_R[c] for c in retained_classes)
    priors = {c: (n_R[c] / total if total > 0 else 0.0) for c in retained_classes}
    return ClassStatistics(
        n_R_per_class=n_R,
        retained_classes=retained_classes,
        synthetic_classes=synth,
        retained_class_priors=priors,
    )
