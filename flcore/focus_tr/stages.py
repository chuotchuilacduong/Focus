"""Capacity ladder, soft-stage optimization and stage transitions (spec sections 10-14, 19).

Stages: Gamma1 (feature-only on M_b), Gamma2 (C0 + small topology adapter), Gamma3
(C0 + doubled ranks), Gamma4 (C1 + doubled ranks).  Feature factors are carried across all
transitions; ranks are grown by product-preserving zero-padding at 2->3; topology factors
are reset at 3->4 when the support is expanded.

Note (pragmatic deviation): per-stage adapter optimizers are rebuilt fresh at each
transition rather than carrying their Adam moments; the product-preserving expansion (the
unit-tested property) is honoured.
"""
import torch
import torch.nn as nn

from .adapters import (
    StageRuntime, make_stage_base_logits, _expand_factor_pair,
)
from .support import off_edge_logit
from .types import SoftStageCheckpoint


# --------------------------------------------------------------------------------------
# adapter inheritance helpers
# --------------------------------------------------------------------------------------
def _set_feature(rt, ux, vx):
    rt.ux = nn.Parameter(ux.detach().clone())
    rt.vx = nn.Parameter(vx.detach().clone())
    rt.feature_rank = ux.size(1)


def _stage4_base_logits(persistent, prev, c0, c1, cfg):
    """l_off everywhere, terminal stage-3 soft logits preserved on C0, zero outside C1."""
    l_off = off_edge_logit(cfg.p_min, cfg.off_logit_margin)
    base = torch.full_like(persistent.logits, float(l_off))
    prev_soft = prev.soft_logits().detach()
    base[c0] = prev_soft[c0]
    base[persistent.mask] = persistent.logits[persistent.mask]
    base = base * c1.float()
    return 0.5 * (base + base.t())


# --------------------------------------------------------------------------------------
# stage builders (orchestrator-facing)
# --------------------------------------------------------------------------------------
def init_feature_only(persistent, cfg, device):
    C = persistent.mask
    base = make_stage_base_logits(persistent, C, cfg)
    return StageRuntime(persistent, 0, C, base, cfg.feature_rank, 0, cfg, device)


def transition_to_stage2(persistent, prev, c0, cfg, device):
    base = make_stage_base_logits(persistent, c0, cfg)
    rt = StageRuntime(persistent, 1, c0, base,
                      cfg.feature_rank, cfg.topology_factor_rank, cfg, device)
    _set_feature(rt, prev.ux, prev.vx)            # keep feature factors + optimizer (rebuilt)
    return rt


def transition_to_stage3(persistent, prev, c0, cfg, device):
    base = make_stage_base_logits(persistent, c0, cfg)
    rt = StageRuntime(persistent, 2, c0, base,
                      2 * cfg.feature_rank, 2 * cfg.topology_factor_rank, cfg, device)
    ux, vx = _expand_factor_pair(prev.ux, prev.vx, cfg.feature_rank,
                                 cfg.feature_init_std, device)
    ua, va = _expand_factor_pair(prev.ua, prev.va, cfg.topology_factor_rank,
                                 cfg.topology_init_std, device)
    rt.ux, rt.vx = ux, vx
    rt.ua, rt.va = ua, va
    rt.feature_rank = 2 * cfg.feature_rank
    rt.topology_rank = 2 * cfg.topology_factor_rank
    return rt


def transition_to_stage4(persistent, prev, c0, c1, cfg, device):
    base = _stage4_base_logits(persistent, prev, c0, c1, cfg)
    rt = StageRuntime(persistent, 3, c1, base,
                      2 * cfg.feature_rank, 2 * cfg.topology_factor_rank, cfg, device)
    _set_feature(rt, prev.ux, prev.vx)            # preserve feature factors (rank 2r)
    # topology factors are reset (StageRuntime already inits U_A random, V_A zero)
    return rt


# --------------------------------------------------------------------------------------
# soft-stage regularizers (spec section 14)
# --------------------------------------------------------------------------------------
def _soft_regularizers(persistent, runtime, A_soft, t, cfg):
    s = runtime.stage_index
    eps = 1e-12
    A_b = persistent.adjacency().detach()
    M_b = persistent.mask.float()

    R_X = (runtime.delta_x() ** 2).sum()
    if runtime.feature_only:
        R_L = A_soft.new_zeros(())
        L_deg = A_soft.new_zeros(())
        L_cont = A_soft.new_zeros(())
    else:
        dL = runtime.delta_l()
        R_L = (runtime.candidate_mask.float() * dL).pow(2).sum()
        d_b = A_b.sum(dim=1)
        d_s = A_soft.sum(dim=1)
        L_deg = ((d_s - d_b) ** 2).mean()
        # continuity: keep persistent edges close + penalize newly added mass (annealed)
        keep = (M_b * (A_soft - A_b)).pow(2).sum() / (M_b.sum() + eps)
        new_mask = runtime.candidate_mask.float() * (1.0 - M_b)
        eta_max = 1.0
        rho = cfg.edge_penalty_warmup_fraction[s]
        T_s = max(1, cfg.soft_steps[s])
        eta_add = eta_max if rho <= 0 else eta_max * min(1.0, t / (rho * T_s))
        add = (new_mask * A_soft).abs().sum() / (new_mask.sum() + eps)
        L_cont = keep + eta_add * add

    factor = 0.5 * ((runtime.ux ** 2).sum() + (runtime.vx ** 2).sum())
    if not runtime.feature_only:
        factor = factor + 0.5 * ((runtime.ua ** 2).sum() + (runtime.va ** 2).sum())

    return (cfg.lambda_x[s] * R_X
            + cfg.lambda_l[s] * R_L
            + cfg.lambda_degree[s] * L_deg
            + cfg.lambda_continuity[s] * L_cont
            + cfg.lambda_factor * factor)


def optimize_soft_stage(persistent, runtime, ctx, cfg):
    """Run the soft optimization for one stage; return a SoftStageCheckpoint (rollback state)."""
    s = runtime.stage_index
    feat_opt = torch.optim.Adam(runtime.feature_params(), lr=cfg.graph_lr[s])
    topo_opt = (None if runtime.feature_only
                else torch.optim.Adam(runtime.topology_params(), lr=cfg.graph_lr[s]))

    last_field = float("nan")
    for t in range(cfg.soft_steps[s]):
        feat_opt.zero_grad()
        if topo_opt is not None:
            topo_opt.zero_grad()
        x_s = runtime.features()
        A_soft = runtime.soft_adjacency()
        from utils.fgd_gnn_utils import normalized_adj
        adj_norm = normalized_adj(A_soft)
        floss, n = ctx.sampled_loss(x_s, adj_norm)
        if floss is None:
            break
        reg = _soft_regularizers(persistent, runtime, A_soft, t, cfg)
        loss = floss + reg
        loss.backward()
        feat_opt.step()
        if topo_opt is not None:
            topo_opt.step()
        last_field = float(floss.item())

    return SoftStageCheckpoint(
        ux=runtime.ux.detach().clone(),
        vx=runtime.vx.detach().clone(),
        ua=None if runtime.feature_only else runtime.ua.detach().clone(),
        va=None if runtime.feature_only else runtime.va.detach().clone(),
        feature_optimizer_state=feat_opt.state_dict(),
        topology_optimizer_state=None if topo_opt is None else topo_opt.state_dict(),
        stage_base_logits=runtime.stage_base_logits.detach().clone(),
        candidate_mask=runtime.candidate_mask.detach().clone(),
        stage_index=s,
        feature_rank=runtime.feature_rank,
        topology_factor_rank=runtime.topology_rank,
        soft_metrics={"soft_field": last_field},
    )


def restore_soft_checkpoint(runtime, ckpt: SoftStageCheckpoint):
    """Restore adapters to the saved soft checkpoint (after a failed materialized candidate)."""
    runtime.ux = nn.Parameter(ckpt.ux.clone())
    runtime.vx = nn.Parameter(ckpt.vx.clone())
    if not runtime.feature_only and ckpt.ua is not None:
        runtime.ua = nn.Parameter(ckpt.ua.clone())
        runtime.va = nn.Parameter(ckpt.va.clone())
    return runtime
