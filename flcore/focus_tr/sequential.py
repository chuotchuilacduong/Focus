"""Sequential drift tracking and rebase decision (spec section 22).

Reference state (X_ref, A_ref, M_ref) is stored right after a full retained reconstruction.
After each accepted fast request we measure feature / adjacency / support drift against the
reference; if any count or drift threshold is exceeded the graph is rebased by retained
reconstruction and the references/counters reset.
"""
import torch

from .types import RebaseReferenceState


def make_reference(persistent) -> RebaseReferenceState:
    return RebaseReferenceState(
        x_ref=persistent.x.detach().clone(),
        adjacency_ref=persistent.adjacency().detach().clone(),
        mask_ref=persistent.mask.detach().clone(),
        accepted_fast_requests=0,
    )


def _aligned(ref_tensor, cur_tensor):
    """References may differ in node count from the current graph (after reconstruction).

    Drift is only meaningful when shapes match; otherwise treat as maximal drift so a
    rebase/reset is forced.
    """
    return ref_tensor.shape == cur_tensor.shape


def compute_drift(persistent, reference: RebaseReferenceState, eps=1e-12):
    x, A, M = persistent.x.detach(), persistent.adjacency().detach(), persistent.mask
    if not _aligned(reference.x_ref, x):
        return {"feature": float("inf"), "adjacency": float("inf"), "support": 1.0}
    dx = (x - reference.x_ref).norm() / (reference.x_ref.norm() + eps)
    da = (A - reference.adjacency_ref).norm() / (reference.adjacency_ref.norm() + eps)
    inter = (M & reference.mask_ref).sum().float()
    union = (M | reference.mask_ref).sum().float()
    dm = 1.0 - (inter / (union + eps))
    return {"feature": float(dx), "adjacency": float(da), "support": float(dm)}


def needs_rebase(reference: RebaseReferenceState, drift, cfg):
    if reference.accepted_fast_requests >= cfg.max_fast_requests_before_rebase:
        return True, "max_fast_requests"
    if drift["feature"] > cfg.max_feature_drift:
        return True, "feature_drift"
    if drift["adjacency"] > cfg.max_adjacency_drift:
        return True, "adjacency_drift"
    if drift["support"] > cfg.max_support_drift:
        return True, "support_drift"
    return False, None
