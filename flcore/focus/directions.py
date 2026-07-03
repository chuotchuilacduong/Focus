"""Part II -- conflict-guided target directions (algorithm md sections 2, 8, 9).

A zero-participation server-side gradient oracle (Mode P) reads class-masked gradients off
the stored condensed graphs at every state of a shared retained-only probe trajectory.  For
each class the forget-private residual (the part of the forgotten clients' descent direction
*not* supported by the retained clients) is suppressed by the closed-form conflict program
(Lemma 2, lambda_sm = 0):

    v_h   = [ <g_h, r_hat_h> + m_F * rho_h * ||g_h|| ]_+
    d_h*  = g_h - (lambda_xi / (1 + lambda_xi)) * v_h * r_hat_h        (then ball-projected)

with fallbacks: no forget entry / negligible residual -> d* = g_h; negligible retained
signal -> the loss weight is zeroed (``valid = False``) rather than trusting g_h.
"""
import copy
from typing import Dict, List

import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import make_model, normalized_adj, grad_wrt_model

from .types import FieldTarget, GroupDistribution


# --------------------------------------------------------------------------------------
# grad-list algebra (lists aligned with model.parameters())
# --------------------------------------------------------------------------------------
def _detach(g) -> List[torch.Tensor]:
    return [t.detach().clone() for t in g]


def _dot(a, b) -> float:
    return float(sum((x * y).sum() for x, y in zip(a, b)))


def _norm(g) -> float:
    return float(torch.sqrt(sum((x * x).sum() for x in g)).clamp_min(0.0))


def _axpy(a, b, s: float) -> List[torch.Tensor]:
    """a + s * b  (per layer).  If a is None, returns s * b."""
    if a is None:
        return [s * y for y in b]
    return [x + s * y for x, y in zip(a, b)]


def _scale(g, s: float) -> List[torch.Tensor]:
    return [s * x for x in g]


# --------------------------------------------------------------------------------------
# Mode P gradient oracle
# --------------------------------------------------------------------------------------
def _prep_group(graphs):
    """Precompute (graph, normalized adjacency) once per bank graph."""
    return [(S, normalized_adj(S.adj)) for S in graphs]


def group_class_grad(model, prepared, c: int):
    """Mass-weighted class-masked gradient over a client group at the current model state.

    g_{k,c} = grad_psi NLL(S_k; psi, 1[Y_k = c]);  aggregate weighted by m_{k,c}.
    Returns a detached per-parameter list, or None if class c is absent in the group.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    acc = None
    total = 0
    for S, adj_norm in prepared:
        idx = (S.y == c).nonzero().view(-1)
        if idx.numel() == 0:
            continue
        logits = model.forward(S.x, adj_norm)
        loss = F.nll_loss(logits[idx], S.y[idx])
        g = torch.autograd.grad(loss, params, retain_graph=False, create_graph=False)
        acc = _axpy(acc, g, float(idx.numel()))
        total += int(idx.numel())
    if acc is None:
        return None
    return _detach(_scale(acc, 1.0 / total))


# --------------------------------------------------------------------------------------
# retained probe trajectory + external-gradient optimizer step
# --------------------------------------------------------------------------------------
def _probe_optimizer(model, cfg):
    return torch.optim.SGD(model.parameters(), lr=cfg.probe_lr,
                           momentum=cfg.probe_momentum, weight_decay=cfg.probe_weight_decay)


def _step_external(model, opt, total_grad):
    opt.zero_grad()
    for p, g in zip(model.parameters(), total_grad):
        p.grad = g.detach().clone()
    opt.step()


# --------------------------------------------------------------------------------------
# conflict-corrected target direction for one (class) at one state
# --------------------------------------------------------------------------------------
def _conflict_target(g, gf, cfg, thr_F):
    """Closed form d* (Lemma 2).  g = g_R,c ; gf = g_F,c (or None)."""
    if gf is None:
        return _detach(g)
    ip = _dot(gf, g)
    gg = _dot(g, g)
    coef = max(ip, 0.0) / (gg + 1e-12)
    r = _axpy(gf, g, -coef)                     # forget-private residual
    rn = _norm(r)
    gfn = _norm(gf)
    if rn < thr_F:
        return _detach(g)
    rho = min(1.0, rn / (gfn + 1e-12))
    rhat = _scale(r, 1.0 / (rn + 1e-12))
    gn = _norm(g)
    v = max(_dot(g, rhat) + cfg.m_F * rho * gn, 0.0)
    c1 = (cfg.lambda_xi / (1.0 + cfg.lambda_xi)) * v
    d = _axpy(g, rhat, -c1)
    dn = _norm(d)
    cap = cfg.kappa_d * gn
    if dn > cap and dn > 0:
        d = _scale(d, cap / dn)
    return _detach(d)


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def build_directions(R_graphs, F_graphs, distR: GroupDistribution, distF: GroupDistribution,
                     num_feats, num_classes, args, cfg, device, seed):
    """Return (targets: List[FieldTarget], probe_states: Dict[(p,h), state_dict])."""
    R_prep = _prep_group(R_graphs)
    F_prep = _prep_group(F_graphs) if F_graphs else []

    # ---- pass 1: roll out probe trajectories, cache gradients + states --------------
    raw: Dict[tuple, dict] = {}
    probe_states: Dict[tuple, dict] = {}
    all_gR_norms: List[float] = []

    for p in range(cfg.num_probes):
        torch.manual_seed(seed + p)
        model = make_model(num_feats, num_classes, args, device)
        model.train()
        opt = _probe_optimizer(model, cfg)
        for h in range(cfg.horizon):
            gR: Dict[int, List[torch.Tensor]] = {}
            gF: Dict[int, List[torch.Tensor]] = {}
            for c in distR.classes:
                g = group_class_grad(model, R_prep, c)
                if g is not None:
                    gR[c] = g
                    all_gR_norms.append(_norm(g))
            if F_prep:
                for c in distR.classes:
                    if distF.has_class(c):
                        gf = group_class_grad(model, F_prep, c)
                        if gf is not None:
                            gF[c] = gf
            probe_states[(p, h)] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            raw[(p, h)] = {"gR": gR, "gF": gF}

            # shared retained probe step:  g_R = sum_c pi_{R,c} g_{R,c}
            total = None
            for c, g in gR.items():
                total = _axpy(total, g, distR.pi[c])
            if total is not None:
                _step_external(model, opt, total)

    ref = float(torch.tensor(all_gR_norms).median()) if all_gR_norms else 1.0
    thr_R = cfg.delta_R * ref
    thr_F = cfg.delta_F * ref

    # ---- pass 2: build conflict-corrected targets -----------------------------------
    targets: List[FieldTarget] = []
    for (p, h), entry in raw.items():
        gR, gF = entry["gR"], entry["gF"]
        for c, g in gR.items():
            d = _conflict_target(g, gF.get(c), cfg, thr_F)
            valid = _norm(g) >= thr_R
            targets.append(FieldTarget(probe=p, step=h, cls=c, d_star=d, valid=valid))
    return targets, probe_states
