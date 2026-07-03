"""Part III -- unified graph refinement (algorithm md sections 10-13).

One objective, matched in two phases (candidate support -> materialize -> fixed support):

    L_FOCUS = L_field  +  lambda_dist * L_dist  +  lambda_deg * R_degree(A)  +  lambda_sp ||A||_1

* L_field: per (p,h,c) the candidate-graph class gradient g_{S,c} is matched to the single
  conflict-corrected target d_c* via D(a,b) = 1 - cos_eps(a,b) + lambda_mag ||a-b||^2/||b||^2.
  Since d* = g_R,c whenever there is no conflict, the retained field is the primary target
  automatically.
* L_dist: retained multi-hop mean / diagonal-covariance / inter-class matching.
* structure: degree-variance prior + L1 sparsity on the derived adjacency.
"""
import random
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.fgd_gnn_utils import make_model, normalized_adj

from .stats import multihop_features, cos_eps
from .types import GroupDistribution, FieldTarget


def _adj(x_unused, logits, mask):
    lsym = 0.5 * (logits + logits.t())
    return mask.float() * torch.sigmoid(lsym)


# --------------------------------------------------------------------------------------
# objective components
# --------------------------------------------------------------------------------------
def _grad_distance(g_s, d_star, lambda_mag, eps=1e-8):
    gs = torch.cat([t.reshape(-1) for t in g_s])
    ds = torch.cat([t.reshape(-1) for t in d_star])
    cos = F.cosine_similarity(gs.unsqueeze(0), ds.unsqueeze(0), dim=1, eps=eps).squeeze(0)
    mag = ((gs - ds) ** 2).sum() / (ds.pow(2).sum() + eps)
    return (1.0 - cos) + lambda_mag * mag


def _field_backward(X, L, mask, batch, model, distR, cfg):
    """Accumulate the field-loss gradient into X.grad / L.grad.

    Each sample is back-propagated immediately: ``model.load_state_dict`` mutates the model
    parameters in place, so we must not hold a ``create_graph=True`` graph across samples.
    Returns the (scalar) field-loss value for logging.
    """
    wsum = sum(distR.pi.get(t["cls"], 0.0) for t in batch)
    if wsum <= 0:
        return 0.0
    params = [p for p in model.parameters() if p.requires_grad]
    field_val = 0.0
    for t in batch:
        model.load_state_dict(t["state"])
        model.eval()
        model.zero_grad(set_to_none=True)
        adj_norm = normalized_adj(_adj(X, L, mask))
        logits = model.forward(X, adj_norm)
        idx = (t["Y0"] == t["cls"]).nonzero().view(-1)
        if idx.numel() == 0:
            continue
        loss_c = F.nll_loss(logits[idx], t["Y0"][idx])
        g_s = torch.autograd.grad(loss_c, params, create_graph=True)
        w = distR.pi.get(t["cls"], 0.0) / wsum
        term = w * _grad_distance(g_s, t["d_star"], cfg.lambda_mag)
        term.backward()                       # -> accumulates into X.grad, L.grad
        field_val += float(term)
    return field_val


def _dist_loss(X, L, mask, Y0, distR: GroupDistribution, cfg):
    A = _adj(X, L, mask)
    H = multihop_features(X, A, cfg.K)
    L_mean = X.new_zeros(())
    L_cov = X.new_zeros(())
    muK: Dict[int, torch.Tensor] = {}
    for c in distR.classes:
        sel = (Y0 == c)
        n = int(sel.sum())
        if n == 0:
            continue
        for l in range(cfg.K + 1):
            feat = H[l][sel]
            mu_s = feat.mean(dim=0)
            L_mean = L_mean + distR.pi[c] * ((mu_s - distR.mu[c][l]) ** 2).sum()
            var_s = ((feat - mu_s) ** 2).mean(dim=0)
            L_cov = L_cov + distR.pi[c] * ((var_s - distR.var[c][l]) ** 2).sum()
            if l == cfg.K:
                muK[c] = mu_s

    L_inter = X.new_zeros(())
    for i, ci in enumerate(distR.classes):
        for j, cj in enumerate(distR.classes):
            if ci in muK and cj in muK:
                rs = cos_eps(muK[ci], muK[cj], cfg.prop_eps)
                L_inter = L_inter + (rs - distR.R[i, j]) ** 2
    return L_mean + cfg.lambda_cov * L_cov + cfg.lambda_inter * L_inter


def _structure_loss(X, L, mask, cfg):
    A = _adj(X, L, mask)
    deg = A.sum(dim=1)
    return cfg.lambda_deg * deg.var() + cfg.lambda_sp * A.sum()


# --------------------------------------------------------------------------------------
# materialization (single pass: threshold -> top-k degree cap -> symmetrize -> no self loop)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def materialize(L, mask, cfg):
    lsym = 0.5 * (L + L.t())
    prob = torch.sigmoid(lsym) * mask.float()
    prob = prob * (prob >= cfg.p_min).float()
    B = prob.size(0)
    k = min(cfg.max_degree, B - 1)
    idx = prob.topk(k, dim=1).indices
    vals = prob.gather(1, idx)
    Mh = torch.zeros_like(mask)
    Mh.scatter_(1, idx, vals > 0)
    Mh = Mh | Mh.t()
    Mh.fill_diagonal_(False)
    return Mh


# --------------------------------------------------------------------------------------
# driver: two-phase argmin over (X, L)
# --------------------------------------------------------------------------------------
def refine_graph(X0, L0, M_cand, Y0, distR, targets: List[FieldTarget], probe_states,
                 num_feats, num_classes, args, cfg, device, seed):
    rng = random.Random(seed)
    valid = [t for t in targets if t.valid]

    # attach the probe state and Y0 to each target once (avoids per-step dict churn)
    pool = [{"state": probe_states[(t.probe, t.step)], "cls": t.cls,
             "d_star": t.d_star, "Y0": Y0} for t in valid]

    X = nn.Parameter(X0.detach().clone())
    L = nn.Parameter(L0.detach().clone())
    model = make_model(num_feats, num_classes, args, device)

    def run_phase(mask, steps, lr):
        opt = torch.optim.Adam([X, L], lr=lr)
        last = (0.0, 0.0, 0.0)
        for _ in range(steps):
            batch = rng.sample(pool, min(cfg.field_samples_per_step, len(pool))) if pool else []
            opt.zero_grad()
            lf = _field_backward(X, L, mask, batch, model, distR, cfg) if batch else 0.0
            ld = _dist_loss(X, L, mask, Y0, distR, cfg)
            ls = _structure_loss(X, L, mask, cfg)
            (cfg.lambda_dist * ld + ls).backward()      # field grads already accumulated
            opt.step()
            with torch.no_grad():
                L.clamp_(-cfg.logit_clip, cfg.logit_clip)
            last = (lf, float(ld), float(ls))
        return last

    m1 = run_phase(M_cand, cfg.refine_steps_phase1, cfg.refine_lr)
    M_hat = materialize(L.detach(), M_cand, cfg)
    m2 = run_phase(M_hat, cfg.refine_steps_phase2, cfg.refine_lr)

    with torch.no_grad():
        Lsym = 0.5 * (L + L.t())
        Lsym = (Lsym * M_hat.float()).clamp(-cfg.logit_clip, cfg.logit_clip)
    metrics = {
        "phase1_field": m1[0], "phase1_dist": m1[1], "phase1_struct": m1[2],
        "phase2_field": m2[0], "phase2_dist": m2[1], "phase2_struct": m2[2],
        "n_edges": int(M_hat.sum().item() // 2),
        "n_valid_targets": len(valid),
    }
    return X.detach().clone(), Lsym.clone(), M_hat.clone(), metrics
