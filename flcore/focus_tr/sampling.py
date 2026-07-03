"""Rare-class-aware unbiased sampling for the field objective (spec section 8).

The target is the pi^R-weighted retained field objective.  Rare classes are sampled more
often via the proposal q_c = (1-zeta) pi_c + zeta/|C_R|, and the importance weight
w_c = pi_c / q_c restores the original target in expectation.
"""
from dataclasses import dataclass
from typing import List

import torch


@dataclass
class FieldSampler:
    probes: list                 # list[ProbeCheckpoint]
    classes: List[int]           # ordered C_R
    priors: torch.Tensor         # pi_c^R aligned with ``classes``
    q: torch.Tensor              # proposal q_c aligned with ``classes``
    weights: torch.Tensor        # importance weights w_c = pi_c / q_c
    batch_size: int

    def sample(self):
        """Return a list of (probe_index, class_id, importance_weight)."""
        out = []
        n_probe = len(self.probes)
        for _ in range(self.batch_size):
            p = int(torch.randint(n_probe, (1,)).item())
            ci = int(torch.multinomial(self.q, 1).item())
            c = self.classes[ci]
            # only usable if the probe actually has a retained target for class c
            if c not in self.probes[p].class_gradients:
                continue
            out.append((p, c, float(self.weights[ci].item())))
        return out


def build_field_sampler(train_probes, stats, cfg) -> FieldSampler:
    classes = sorted(stats.retained_classes)
    priors = torch.tensor([stats.retained_class_priors[c] for c in classes],
                          dtype=torch.float32)
    priors = priors / priors.sum()
    zeta = cfg.rare_sampling_mix
    q = (1.0 - zeta) * priors + zeta / len(classes)
    q = q / q.sum()
    weights = priors / q
    return FieldSampler(
        probes=train_probes,
        classes=classes,
        priors=priors,
        q=q,
        weights=weights,
        batch_size=cfg.tuple_batch_size,
    )
