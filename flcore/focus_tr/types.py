"""FOCUS-TR data structures (spec section 2).

Distinguishes permanent server state (``PersistentGraphState``, ``RebaseReferenceState``)
from temporary per-request state (probe checkpoints, soft-stage checkpoints, materialized
candidates, calibration results).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch import Tensor


# --------------------------------------------------------------------------------------
# 2.1 persistent graph state  S_b = (X_b, L_b, M_b, Y_b)
# --------------------------------------------------------------------------------------
@dataclass
class PersistentGraphState:
    x: Tensor            # [B, d]  synthetic features
    logits: Tensor       # [B, B]  symmetric edge logits, zero outside mask
    mask: Tensor         # [B, B]  bool, symmetric, zero diagonal
    labels: Tensor       # [B]     fixed synthetic labels
    version: int = 0

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    def adjacency(self) -> Tensor:
        """A_b = M_b * sigmoid(L_b) (weighted, zero diagonal, self loops added later)."""
        return self.mask.float() * torch.sigmoid(self.logits)

    def clone(self) -> "PersistentGraphState":
        return PersistentGraphState(
            x=self.x.detach().clone(),
            logits=self.logits.detach().clone(),
            mask=self.mask.detach().clone(),
            labels=self.labels.detach().clone(),
            version=self.version,
        )

    def check_invariants(self) -> None:
        B = self.x.size(0)
        assert self.x.ndim == 2, "x must be [B, d]"
        assert self.logits.shape == self.mask.shape == (B, B), "logits/mask must be [B,B]"
        assert torch.equal(self.mask, self.mask.t()), "mask must be symmetric"
        assert not torch.any(torch.diag(self.mask)), "mask diagonal must be zero"
        assert self.labels.shape == torch.Size([B]), "labels must be [B]"
        assert torch.isfinite(self.x).all(), "x must be finite"
        assert torch.isfinite(self.logits[self.mask]).all(), "on-support logits must be finite"


# --------------------------------------------------------------------------------------
# 2.2 sequential reference state (stored right after a full retained reconstruction)
# --------------------------------------------------------------------------------------
@dataclass
class RebaseReferenceState:
    x_ref: Tensor
    adjacency_ref: Tensor
    mask_ref: Tensor
    accepted_fast_requests: int = 0


# --------------------------------------------------------------------------------------
# 2.3 per-request trajectory target (one retained probe checkpoint psi_h, xi_h)
# --------------------------------------------------------------------------------------
@dataclass
class ProbeCheckpoint:
    model_state: Dict[str, Tensor]            # psi_h (detached)
    optimizer_state: dict                     # xi_h
    class_gradients: Dict[int, List[Tensor]]  # bar g_{R,c}(psi_h), blockwise detached
    total_gradient: List[Tensor]              # bar g_R(psi_h)
    trajectory_id: int
    step_id: int


# --------------------------------------------------------------------------------------
# 2.4 soft-stage checkpoint (rollback state saved before materialization)
# --------------------------------------------------------------------------------------
@dataclass
class SoftStageCheckpoint:
    ux: Optional[Tensor]
    vx: Optional[Tensor]
    ua: Optional[Tensor]
    va: Optional[Tensor]

    feature_optimizer_state: Optional[dict]
    topology_optimizer_state: Optional[dict]

    stage_base_logits: Tensor
    candidate_mask: Tensor

    stage_index: int
    feature_rank: int
    topology_factor_rank: int

    soft_metrics: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# 2.5 materialized candidate
# --------------------------------------------------------------------------------------
@dataclass
class MaterializedCandidate:
    x: Tensor
    logits: Tensor
    mask: Tensor
    provisional_adjacency: Tensor

    selected_edges: Tensor    # [E, 2] undirected i < j
    stage_index: int

    soft_metrics: dict = field(default_factory=dict)
    refinement_metrics: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# 2.6 calibration result
# --------------------------------------------------------------------------------------
@dataclass
class CalibrationResult:
    passed: bool

    anchor_global_field: float = float("nan")
    fresh_global_field: float = float("nan")

    anchor_class_field: Dict[int, float] = field(default_factory=dict)
    fresh_class_field: Dict[int, float] = field(default_factory=dict)

    anchor_rollout: float = float("nan")
    fresh_rollout: float = float("nan")

    isolated_fraction: float = float("nan")
    max_degree: int = 0
    mean_degree: float = float("nan")

    reasons: List[str] = field(default_factory=list)
