"""Self-contained invariant tests for FOCUS-TR (spec section 26).

No pytest / dataset required -- run directly:

    G:/conda/envs/gfl/python.exe -m flcore.focus_tr.tests.test_invariants
"""
import math
from dataclasses import dataclass
from typing import Dict

import torch

from flcore.focus_tr.config import smoke_config
from flcore.focus_tr.class_stats import compute_retained_class_statistics
from flcore.focus_tr.support import (
    off_edge_logit, similarity_candidates, random_candidates, build_candidate_support,
)
from flcore.focus_tr.materialize import materialize_degree_capped, degree_stats
from flcore.focus_tr.adapters import (
    StageRuntime, make_stage_base_logits, expand_ranks, _expand_factor_pair,
)
from flcore.focus_tr.stages import optimize_soft_stage, restore_soft_checkpoint
from flcore.focus_tr.sampling import build_field_sampler
from flcore.focus_tr.sequential import make_reference, compute_drift, needs_rebase
from flcore.focus_tr.types import PersistentGraphState


DEVICE = torch.device("cpu")
_RESULTS = []


def check(name, cond):
    _RESULTS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


# --------------------------------------------------------------------------------------
@dataclass
class _FakeRetained:
    train_idx_by_class: Dict[int, torch.Tensor]


def _persistent(B=8, d=5, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(B, d)
    mask = torch.zeros(B, B, dtype=torch.bool)
    # a simple ring so every node has degree 2
    for i in range(B):
        j = (i + 1) % B
        mask[i, j] = mask[j, i] = True
    logits = torch.zeros(B, B)
    logits[mask] = 2.0
    labels = torch.tensor([c % 3 for c in range(B)])
    return PersistentGraphState(x=x, logits=logits, mask=mask, labels=labels)


# --------------------------------------------------------------------------------------
def test_scope_gate():
    # synthetic labels cover classes {0,1,2}
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    full = [_FakeRetained({0: torch.arange(2), 1: torch.arange(2), 2: torch.arange(2)})]
    stats = compute_retained_class_statistics(full, labels, num_classes=3)
    check("scope gate passes when C_R == C_b", stats.gate_passes)

    missing = [_FakeRetained({0: torch.arange(2), 1: torch.arange(2)})]   # class 2 absent
    stats2 = compute_retained_class_statistics(missing, labels, num_classes=3)
    check("scope gate fails when a class disappears", not stats2.gate_passes)


def test_zero_product_init_nonzero_grad():
    p = _persistent()
    cfg = smoke_config()
    rt = StageRuntime(p, stage_index=0, candidate_mask=p.mask,
                      stage_base_logits=make_stage_base_logits(p, p.mask, cfg),
                      feature_rank=2, topology_rank=0, cfg=cfg, device=DEVICE)
    check("delta X is exactly zero at init", torch.count_nonzero(rt.delta_x()) == 0)
    loss = (rt.features() ** 2).sum()
    loss.backward()
    check("V_X receives a non-zero gradient (asymmetric init)",
          rt.vx.grad is not None and rt.vx.grad.abs().sum() > 0)


def test_masked_edges_zero():
    p = _persistent()
    cfg = smoke_config()
    base = make_stage_base_logits(p, p.mask, cfg)
    rt = StageRuntime(p, 1, p.mask, base, 2, 2, cfg, DEVICE)
    A = rt.soft_adjacency()
    off = ~p.mask
    check("absent (off-support) edges are exactly zero", float(A[off].abs().max()) == 0.0)
    check("adjacency diagonal is zero", float(torch.diag(A).abs().max()) == 0.0)


def test_importance_weights_unbiased():
    labels = torch.tensor([0, 0, 0, 1, 2])   # skewed -> class 0 common, 1/2 rare
    rc = [_FakeRetained({0: torch.arange(3), 1: torch.arange(1), 2: torch.arange(1)})]
    stats = compute_retained_class_statistics(rc, labels, num_classes=3)
    sampler = build_field_sampler([], stats, smoke_config())
    # E_q[w_c * 1] over proposal == sum_c q_c * (pi_c/q_c) == sum_c pi_c == 1
    recovered = (sampler.q * sampler.weights).sum()
    check("importance weights recover the pi-weighted target (sum=1)",
          abs(float(recovered) - 1.0) < 1e-5)
    # and per-class q*w == pi
    check("q_c * w_c == pi_c per class",
          torch.allclose(sampler.q * sampler.weights, sampler.priors, atol=1e-5))


def test_rank_expansion_preserves_product():
    torch.manual_seed(1)
    u = torch.randn(8, 2)
    v = torch.randn(2, 5)
    prod = u @ v
    nu, nv = _expand_factor_pair(u, v, extra_rank=3, std=0.01, device=DEVICE)
    check("rank expansion preserves U V product",
          torch.allclose(nu @ nv, prod, atol=1e-6))


def test_support_expansion_preserves_old_logits():
    p = _persistent()
    cfg = smoke_config()
    c0 = build_candidate_support(p.mask, p.x, 2, 1, seed=0)
    base = make_stage_base_logits(p, c0, cfg)
    # persistent on-support logits must be preserved exactly
    check("stage-base logits preserve persistent on-support values",
          torch.allclose(base[p.mask], p.logits[p.mask], atol=1e-6))
    l_off = off_edge_logit(cfg.p_min, cfg.off_logit_margin)
    new_only = c0 & (~p.mask)
    if new_only.any():
        check("freshly enabled candidates initialised at l_off",
              torch.allclose(base[new_only], torch.full_like(base[new_only], l_off), atol=1e-5))
    else:
        check("freshly enabled candidates initialised at l_off (no new edges; trivially ok)", True)


def test_materialization():
    torch.manual_seed(2)
    B = 10
    logits = torch.randn(B, B)
    logits = 0.5 * (logits + logits.t())
    cand = torch.ones(B, B, dtype=torch.bool)
    cand.fill_diagonal_(False)
    base = torch.zeros(B, B, dtype=torch.bool)
    cfg = smoke_config()
    m1, e1 = materialize_degree_capped(logits, cand, base, cfg.p_min, max_degree=3,
                                       tie_tolerance=cfg.tie_tolerance)
    m2, e2 = materialize_degree_capped(logits, cand, base, cfg.p_min, max_degree=3,
                                       tie_tolerance=cfg.tie_tolerance)
    check("materialization symmetric", torch.equal(m1, m1.t()))
    check("materialization zero diagonal", not torch.any(torch.diag(m1)))
    check("materialization deterministic", torch.equal(m1, m2))
    check("materialization respects degree cap", degree_stats(m1)["max_degree"] <= 3)
    prob = torch.sigmoid(logits)
    score = 0.5 * (prob + prob.t())
    sel = m1.clone()
    check("no below-threshold edge is forced", bool((score[sel] >= cfg.p_min).all()))


def test_failed_stage_rollback():
    p = _persistent()
    cfg = smoke_config()
    base = make_stage_base_logits(p, p.mask, cfg)
    rt = StageRuntime(p, 1, p.mask, base, 2, 2, cfg, DEVICE)
    # fake a soft checkpoint, then corrupt the live adapters, then restore.
    from flcore.focus_tr.types import SoftStageCheckpoint
    ckpt = SoftStageCheckpoint(
        ux=rt.ux.detach().clone(), vx=rt.vx.detach().clone(),
        ua=rt.ua.detach().clone(), va=rt.va.detach().clone(),
        feature_optimizer_state=None, topology_optimizer_state=None,
        stage_base_logits=base.clone(), candidate_mask=p.mask.clone(),
        stage_index=1, feature_rank=2, topology_factor_rank=2)
    with torch.no_grad():
        rt.ux.add_(99.0)
        rt.ua.add_(99.0)
    restore_soft_checkpoint(rt, ckpt)
    check("rollback restores feature factors exactly", torch.allclose(rt.ux, ckpt.ux))
    check("rollback restores topology factors exactly", torch.allclose(rt.ua, ckpt.ua))


def test_rebase_triggers():
    p = _persistent()
    cfg = smoke_config()
    ref = make_reference(p)

    # count trigger
    ref.accepted_fast_requests = cfg.max_fast_requests_before_rebase
    do, reason = needs_rebase(ref, {"feature": 0, "adjacency": 0, "support": 0}, cfg)
    check("rebase triggers on request count", do and reason == "max_fast_requests")

    ref2 = make_reference(p)
    do, reason = needs_rebase(ref2, {"feature": cfg.max_feature_drift + 1,
                                     "adjacency": 0, "support": 0}, cfg)
    check("rebase triggers on feature drift", do and reason == "feature_drift")
    do, reason = needs_rebase(ref2, {"feature": 0, "adjacency": cfg.max_adjacency_drift + 1,
                                     "support": 0}, cfg)
    check("rebase triggers on adjacency drift", do and reason == "adjacency_drift")
    do, reason = needs_rebase(ref2, {"feature": 0, "adjacency": 0,
                                     "support": cfg.max_support_drift + 1}, cfg)
    check("rebase triggers on support drift", do and reason == "support_drift")

    # zero drift against own reference -> no rebase
    drift = compute_drift(p, ref2)
    do, _ = needs_rebase(ref2, drift, cfg)
    check("no rebase at zero drift / fresh reference", not do)


def test_off_edge_logit():
    val = off_edge_logit(0.1, 1.0)
    expected = math.log(0.1 / 0.9) - 1.0
    check("off-edge logit == logit(p_min) - margin", abs(val - expected) < 1e-9)


def main():
    print("FOCUS-TR invariant tests")
    for fn in [test_scope_gate, test_zero_product_init_nonzero_grad, test_masked_edges_zero,
               test_importance_weights_unbiased, test_rank_expansion_preserves_product,
               test_support_expansion_preserves_old_logits, test_materialization,
               test_failed_stage_rollback, test_rebase_triggers, test_off_edge_logit]:
        print(f"\n{fn.__name__}:")
        fn()
    n_pass = sum(1 for _, ok in _RESULTS if ok)
    print(f"\n{'=' * 50}\n{n_pass}/{len(_RESULTS)} checks passed")
    return 0 if n_pass == len(_RESULTS) else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
