"""Focus (FOCUS-TR v2) data structures.

``DeployedGraph`` is the fixed-budget deployed fused condensed graph
``S_b = (X_b, L_b, M_b, Y_b)`` with derived adjacency ``A_b = M_b * sigmoid((L+L^T)/2)``.
``GroupDistribution`` holds the multi-hop class statistics of a client group (R or F)
under the fixed propagation operator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch import Tensor


# --------------------------------------------------------------------------------------
# deployed graph state  S_b = (X_b, L_b, M_b, Y_b)
# --------------------------------------------------------------------------------------
@dataclass
class DeployedGraph:
    x: Tensor            # [B, d]  synthetic features
    logits: Tensor       # [B, B]  edge logits (symmetrized on use), zero outside mask
    mask: Tensor         # [B, B]  bool, symmetric, zero diagonal
    labels: Tensor       # [B]     synthetic labels
    version: int = 0

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    def adjacency(self) -> Tensor:
        """A_b = M_b * sigmoid((L + L^T) / 2) (weighted, zero diagonal)."""
        lsym = 0.5 * (self.logits + self.logits.t())
        return self.mask.float() * torch.sigmoid(lsym)

    def clone(self) -> "DeployedGraph":
        return DeployedGraph(
            x=self.x.detach().clone(),
            logits=self.logits.detach().clone(),
            mask=self.mask.detach().clone(),
            labels=self.labels.detach().clone(),
            version=self.version,
        )

    def check_invariants(self) -> None:
        B = self.x.size(0)
        assert self.x.ndim == 2
        assert self.logits.shape == self.mask.shape == (B, B)
        assert torch.equal(self.mask, self.mask.t()), "mask must be symmetric"
        assert not torch.any(torch.diag(self.mask)), "mask diagonal must be zero"
        assert self.labels.shape == torch.Size([B])
        assert torch.isfinite(self.x).all()


# --------------------------------------------------------------------------------------
# multi-hop class distribution of a client group (R or F)
# --------------------------------------------------------------------------------------
@dataclass
class GroupDistribution:
    classes: List[int]                    # Y_G (sorted present classes)
    mass: Dict[int, float]                # m_{G,c}
    pi: Dict[int, float]                  # pi_{G,c} (proportions over Y_G)
    mu: Dict[int, Tensor]                 # c -> [K+1, d]  mean per hop
    var: Dict[int, Tensor]                # c -> [K+1, d]  diagonal (shrunk) variance per hop
    R: Tensor                             # [|Y_G|, |Y_G|] inter-class cos on final hop
    class_index: Dict[int, int]           # class id -> row/col in R

    def has_class(self, c: int) -> bool:
        return c in self.mass


# --------------------------------------------------------------------------------------
# per-(p,h,c) conflict-corrected target direction
# --------------------------------------------------------------------------------------
@dataclass
class FieldTarget:
    probe: int
    step: int
    cls: int
    d_star: List[Tensor]      # target gradient (per-parameter list)
    valid: bool               # False when the retained signal is too weak (weight -> 0)


@dataclass
class ProbeState:
    probe: int
    step: int
    state_dict: Dict[str, Tensor]   # psi_h^{(p)}


@dataclass
class UnlearnInfo:
    path: str
    forgotten: List[int]
    retained_count: int
    feasible: bool
    n_reset: int = 0
    n_keep: int = 0
    n_transfer: int = 0
    n_forced_reset: int = 0
    class_budget: Dict[int, int] = field(default_factory=dict)
    refine_metrics: Optional[dict] = None
    gate: Optional[dict] = None     # {"focus_val", "recon_val", "chosen"} when the gate ran
    time: float = 0.0
