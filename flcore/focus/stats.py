"""Fixed propagation operator, multi-hop condensed statistics, and the condensed bank.

Everything here uses the *single* GCN-consistent propagation operator (algorithm md
section 1)::

    P(A) = D~^{-1/2} (A + I) D~^{-1/2},   H^{(l)} = P(A)^l X,   l = 0..K

so that multi-hop statistics are on a common scale across every bank graph and the deployed
graph.  ``normalized_adj`` (== ``normalize_adj_tensor``) already adds the self loop and
performs exactly this symmetric normalization, so we reuse it as ``P``.
"""
from typing import Dict, List

import torch

from utils.fgd_gnn_utils import normalized_adj
from flcore.fgd_cgu.alg0_condense import local_condense_client

from .types import GroupDistribution


# --------------------------------------------------------------------------------------
# fixed operator P and multi-hop features
# --------------------------------------------------------------------------------------
def prop_operator(adj: torch.Tensor) -> torch.Tensor:
    """P(A) = D~^{-1/2}(A+I)D~^{-1/2} for a dense (weighted) adjacency."""
    return normalized_adj(adj)


def multihop_features(x: torch.Tensor, adj: torch.Tensor, K: int) -> List[torch.Tensor]:
    """[H^{(0)}, ..., H^{(K)}] with H^{(l)} = P(A)^l X.  Differentiable in x and adj."""
    P = prop_operator(adj)
    hops = [x]
    for _ in range(K):
        hops.append(P @ hops[-1])
    return hops


def cos_eps(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """cos_epsilon(a,b) = <a,b> / ((||a||+eps)(||b||+eps)) on the last dim."""
    num = (a * b).sum(dim=-1)
    den = (a.norm(dim=-1) + eps) * (b.norm(dim=-1) + eps)
    return num / den


# --------------------------------------------------------------------------------------
# bank build (per-client condensation -> {client_id: CondensedGraph})
# --------------------------------------------------------------------------------------
def build_condensed_bank(clients, num_feats, num_classes, args, cfg, device, verbose=False):
    bank = {}
    for c in clients:
        if verbose:
            print(f"[Focus] condensing client {c.client_id} "
                  f"(train nodes={int(c.train_mask.sum())})")
        bank[c.client_id] = local_condense_client(
            c, num_feats, num_classes, args, cfg, device, verbose=False)
    return bank


def class_masses(graphs) -> Dict[int, float]:
    """m_{G,c} = number of class-c synthetic nodes over the group (unit node mass)."""
    mass: Dict[int, float] = {}
    for S in graphs:
        for c in torch.unique(S.y).tolist():
            mass[int(c)] = mass.get(int(c), 0.0) + float((S.y == c).sum().item())
    return mass


def class_priors(graphs) -> Dict[int, float]:
    mass = class_masses(graphs)
    total = sum(mass.values())
    return {c: (m / total if total > 0 else 0.0) for c, m in mass.items()}


# --------------------------------------------------------------------------------------
# BuildCondensedDistribution (section 4)
# --------------------------------------------------------------------------------------
def compute_group_distribution(graphs, num_classes, cfg) -> GroupDistribution:
    """Mass-weighted multi-hop class statistics for a client group under P(.).

    Returns per-class means mu_c^{(l)}, diagonal shrunk variances Sigma_c^{(l)}, class
    proportions pi_c, masses m_c, and the final-hop inter-class cosine matrix R.
    """
    K = cfg.K
    device = graphs[0].x.device if graphs else torch.device("cpu")
    d = graphs[0].x.size(1) if graphs else 0

    # collect class-c rows across every graph, per hop
    rows: Dict[int, List[List[torch.Tensor]]] = {}   # c -> per-hop list of [n_c, d] tensors
    for S in graphs:
        hops = multihop_features(S.x, S.adj, K)
        for c in torch.unique(S.y).tolist():
            c = int(c)
            sel = (S.y == c)
            rows.setdefault(c, [[] for _ in range(K + 1)])
            for l in range(K + 1):
                rows[c][l].append(hops[l][sel].detach())

    classes = sorted(rows.keys())
    mass = {c: float(rows[c][0][0].new_tensor([r.size(0) for r in rows[c][0]]).sum())
            for c in classes}
    total_mass = sum(mass.values())
    pi = {c: (mass[c] / total_mass if total_mass > 0 else 0.0) for c in classes}

    mu: Dict[int, torch.Tensor] = {}
    var: Dict[int, torch.Tensor] = {}
    for c in classes:
        mu_hops, var_hops = [], []
        for l in range(K + 1):
            H = torch.cat(rows[c][l], dim=0)            # [n_c, d]
            m = H.mean(dim=0)
            v = ((H - m) ** 2).mean(dim=0)              # per-coordinate variance
            vbar = v.mean()
            v = (1.0 - cfg.gamma) * v + cfg.gamma * vbar      # diagonal shrinkage
            v = v.clamp_min(cfg.var_floor)
            mu_hops.append(m)
            var_hops.append(v)
        mu[c] = torch.stack(mu_hops, dim=0)             # [K+1, d]
        var[c] = torch.stack(var_hops, dim=0)           # [K+1, d]

    class_index = {c: i for i, c in enumerate(classes)}
    nc = len(classes)
    R = torch.zeros(nc, nc, device=device)
    for i, ci in enumerate(classes):
        for j, cj in enumerate(classes):
            R[i, j] = cos_eps(mu[ci][K], mu[cj][K], cfg.prop_eps)

    return GroupDistribution(classes=classes, mass=mass, pi=pi, mu=mu, var=var,
                             R=R, class_index=class_index)
