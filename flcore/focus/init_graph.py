"""Part I -- distribution-guided graph initialization (algorithm md sections 3-7).

Given the deployed fused graph S_b and the retained / forget group distributions:

  * build the deployed graph from the bank (block-diagonal fuse of the condensed graphs);
  * check budget feasibility and allocate B_c by the largest-remainder rule;
  * re-label the fixed-budget nodes toward the *retained* class distribution by balanced
    entropic OT (Sinkhorn + exact-count rounding);
  * partition every node into keep / transfer / reset by confidence q_i and multi-hop
    forget dominance delta_i^F, and initialize its feature accordingly;
  * build a candidate topology (trusted old edges + kNN + class-compatibility) and logits.
"""
import math
from typing import Dict, List, Tuple

import torch

from .types import DeployedGraph, GroupDistribution
from .stats import multihop_features, cos_eps


# --------------------------------------------------------------------------------------
# 0. deployed fused graph from the bank
# --------------------------------------------------------------------------------------
def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def build_deployed_graph(graphs, cfg, device) -> DeployedGraph:
    """Fuse a client group's condensed graphs into one block-diagonal deployed graph."""
    X = torch.cat([S.x.detach() for S in graphs], dim=0)
    Y = torch.cat([S.y.detach() for S in graphs], dim=0)
    B = X.size(0)
    mask = torch.zeros(B, B, dtype=torch.bool, device=device)
    logits = torch.zeros(B, B, device=device)
    off = 0
    for S in graphs:
        n = S.num_nodes
        a = 0.5 * (S.adj + S.adj.t())
        a.fill_diagonal_(0.0)
        block_mask = a > 0
        block_logits = torch.logit(a.clamp(1e-6, 1 - 1e-6)).clamp(-cfg.logit_clip, cfg.logit_clip)
        mask[off:off + n, off:off + n] = block_mask
        logits[off:off + n, off:off + n] = torch.where(block_mask, block_logits,
                                                        torch.zeros_like(block_logits))
        off += n
    logits = 0.5 * (logits + logits.t())
    state = DeployedGraph(x=X.clone(), logits=logits, mask=mask, labels=Y.clone(), version=0)
    state.check_invariants()
    return state


# --------------------------------------------------------------------------------------
# 3. budget feasibility + largest-remainder allocation
# --------------------------------------------------------------------------------------
def allocate_budget(distR: GroupDistribution, B: int) -> Dict[int, int]:
    """B_c >= 1, sum B_c = B, B_c ~ B * pi_{R,c}.  Assumes B >= |Y_R| (feasible)."""
    classes = distR.classes
    C = len(classes)
    budget = {c: 1 for c in classes}          # reserve one node per class
    remaining = B - C
    ideal = {c: remaining * distR.pi[c] for c in classes}
    floors = {c: int(math.floor(ideal[c])) for c in classes}
    for c in classes:
        budget[c] += floors[c]
    leftover = remaining - sum(floors.values())
    order = sorted(classes, key=lambda c: ideal[c] - floors[c], reverse=True)
    for c in order[:leftover]:
        budget[c] += 1
    return budget


# --------------------------------------------------------------------------------------
# 5. node-to-class cost + balanced OT
# --------------------------------------------------------------------------------------
def node_class_cost(H_b: List[torch.Tensor], labels: torch.Tensor,
                    distR: GroupDistribution, cfg) -> torch.Tensor:
    """D_ic (diagonal Mahalanobis over hops + label-switch), shape [B, |Y_R|]."""
    B = H_b[0].size(0)
    classes = distR.classes
    C = len(classes)
    K = cfg.K
    base = torch.zeros(B, C, device=H_b[0].device)
    for j, c in enumerate(classes):
        acc = torch.zeros(B, device=H_b[0].device)
        for l in range(K + 1):
            diff = H_b[l] - distR.mu[c][l].unsqueeze(0)          # [B, d]
            acc = acc + (diff ** 2 / distR.var[c][l].unsqueeze(0)).sum(dim=1)
        base[:, j] = acc / (K + 1)
    lam = float(base.median()) * cfg.lambda_switch_frac
    class_ids = torch.tensor(classes, device=labels.device)
    switch = (labels.unsqueeze(1) != class_ids.unsqueeze(0)).float()
    return base + lam * switch


def balanced_sinkhorn(D: torch.Tensor, budgets: torch.Tensor, cfg) -> torch.Tensor:
    """Entropic OT with row marginals 1 and column capacities budgets (sum = B)."""
    scale = D.median() + 1e-12
    expo = (-(D / scale) / cfg.tau_Q).clamp(-60.0, 60.0)
    Kmat = torch.exp(expo)
    B, C = D.shape
    u = torch.ones(B, device=D.device)
    v = torch.ones(C, device=D.device)
    for _ in range(cfg.sinkhorn_iters):
        u = 1.0 / (Kmat @ v + 1e-30)
        v = budgets / (Kmat.t() @ u + 1e-30)
    Q = u.unsqueeze(1) * Kmat * v.unsqueeze(0)
    return Q


def round_assignment(Q: torch.Tensor, budgets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact-count greedy rounding.  Returns (col_index [B], q_i [B] = max_c Q_ic)."""
    B, C = Q.shape
    cap = budgets.round().long().tolist()
    assign = torch.full((B,), -1, dtype=torch.long, device=Q.device)
    flat = [(float(Q[i, c]), i, c) for i in range(B) for c in range(C)]
    flat.sort(reverse=True)
    for val, i, c in flat:
        if assign[i] < 0 and cap[c] > 0:
            assign[i] = c
            cap[c] -= 1
    # leftover nodes: assign to any class with remaining capacity, best available first
    for i in range(B):
        if assign[i] < 0:
            order = torch.argsort(Q[i], descending=True).tolist()
            for c in order:
                if cap[c] > 0:
                    assign[i] = c
                    cap[c] -= 1
                    break
    q_i = Q.max(dim=1).values
    return assign, q_i


# --------------------------------------------------------------------------------------
# 6. keep / transfer / reset partition + feature init
# --------------------------------------------------------------------------------------
def partition_and_init(H_b: List[torch.Tensor], deployed: DeployedGraph, assign_col: torch.Tensor,
                       q_i: torch.Tensor, distR: GroupDistribution, distF: GroupDistribution,
                       cfg, seed: int, R_graphs=None):
    """Return (X0, Y0, reset_mask[bool], tags dict with keep/transfer/reset/forced counts).

    Reset-node features are drawn from the retained bank (``cfg.reset_init == "bank"``,
    real condensed features of the target class plus small noise) when ``R_graphs`` is
    given; otherwise from ``N(mu_c, diag var_c)`` as in the algorithm md, section 6.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    device = deployed.x.device
    B = deployed.num_nodes
    K = cfg.K
    classes = distR.classes
    Y0 = torch.tensor([classes[int(a)] for a in assign_col.tolist()], device=device)
    Yb = deployed.labels
    Yr_set = set(classes)

    bank_pool: Dict[int, torch.Tensor] = {}
    if R_graphs is not None and getattr(cfg, "reset_init", "gaussian") == "bank":
        for c in classes:
            feats = [S.x.detach()[S.y == c] for S in R_graphs if int((S.y == c).sum()) > 0]
            if feats:
                bank_pool[c] = torch.cat(feats, dim=0)

    X0 = deployed.x.detach().clone()
    reset_mask = torch.zeros(B, dtype=torch.bool, device=device)
    n_keep = n_transfer = n_reset = n_forced = 0

    for i in range(B):
        c0 = int(Y0[i].item())
        mu0 = distR.mu[c0][0]
        var0 = distR.var[c0][0]
        forced = int(Yb[i].item()) not in Yr_set

        if distF.has_class(c0):
            delta = 0.0
            for l in range(K + 1):
                h = H_b[l][i]
                delta += float(cos_eps(h, distF.mu[c0][l], cfg.prop_eps)
                               - cos_eps(h, distR.mu[c0][l], cfg.prop_eps))
            delta /= (K + 1)
        else:
            delta = -float("inf")

        is_reset = forced or (float(q_i[i]) < cfg.tau_q) or (delta > cfg.tau_F_strong)
        is_keep = (not is_reset) and (int(Yb[i].item()) == c0) \
            and (float(q_i[i]) >= cfg.tau_q) and (delta <= cfg.tau_F)

        if is_reset:
            noise = torch.randn(var0.shape, generator=gen).to(device)
            if c0 in bank_pool:
                pool = bank_pool[c0]
                j = int(torch.randint(pool.size(0), (1,), generator=gen))
                X0[i] = pool[j] + cfg.reset_bank_noise * noise * var0.sqrt()
            else:
                X0[i] = mu0 + noise * var0.sqrt()
            reset_mask[i] = True
            if forced:
                n_forced += 1
            else:
                n_reset += 1
        elif is_keep:
            n_keep += 1                                   # X0[i] already = X_b[i]
        else:
            beta = 1.0 - float(q_i[i])
            X0[i] = (1.0 - beta) * deployed.x[i] + beta * mu0
            n_transfer += 1

    tags = {"keep": n_keep, "transfer": n_transfer, "reset": n_reset, "forced_reset": n_forced}
    return X0, Y0, reset_mask, tags


# --------------------------------------------------------------------------------------
# 7. candidate topology
# --------------------------------------------------------------------------------------
def _knn_mask(feat: torch.Tensor, k: int) -> torch.Tensor:
    B = feat.size(0)
    d2 = torch.cdist(feat, feat)
    d2.fill_diagonal_(float("inf"))
    k = min(k, B - 1)
    idx = d2.topk(k, largest=False).indices
    m = torch.zeros(B, B, dtype=torch.bool, device=feat.device)
    m.scatter_(1, idx, True)
    return m | m.t()


def _class_mask(Q_soft: torch.Tensor, R: torch.Tensor, k: int) -> torch.Tensor:
    B = Q_soft.size(0)
    S = Q_soft @ R @ Q_soft.t()                # s_ij = Q_i^T R_R Q_j
    S.fill_diagonal_(float("-inf"))
    k = min(k, B - 1)
    idx = S.topk(k, largest=True).indices
    m = torch.zeros(B, B, dtype=torch.bool, device=Q_soft.device)
    m.scatter_(1, idx, True)
    return m | m.t()


def init_topology(deployed: DeployedGraph, X0: torch.Tensor, Q_soft: torch.Tensor,
                  distR: GroupDistribution, reset_mask: torch.Tensor, cfg):
    """Return (M_cand [bool], L0 [float]) per section 7."""
    device = X0.device
    B = X0.size(0)

    # M_0: trusted old edges, edges incident to reset nodes cleared.
    M0 = deployed.mask.clone()
    if reset_mask.any():
        M0[reset_mask, :] = False
        M0[:, reset_mask] = False

    # concatenated multi-hop features over the trusted base for kNN.
    A0 = M0.float()
    Hcat = torch.cat(multihop_features(X0, A0, cfg.K), dim=1)
    knn = _knn_mask(Hcat, cfg.knn_k)
    clsm = _class_mask(Q_soft, distR.R, cfg.class_k)

    M_cand = M0 | knn | clsm
    M_cand.fill_diagonal_(False)
    M_cand = M_cand | M_cand.t()

    # candidate logits: trusted -> inherit; reset-incident -> p_reset; new -> p_new.
    reset_incident = torch.zeros(B, B, dtype=torch.bool, device=device)
    reset_incident[reset_mask, :] = True
    reset_incident[:, reset_mask] = True

    L0 = torch.full((B, B), _logit(cfg.p_new), device=device)
    trusted = M0 & (~reset_incident)
    L0 = torch.where(trusted, deployed.logits, L0)
    L0 = torch.where(reset_incident & M_cand, torch.full_like(L0, _logit(cfg.p_reset)), L0)
    L0 = L0 * M_cand.float()
    L0 = 0.5 * (L0 + L0.t())
    L0 = L0.clamp(-cfg.logit_clip, cfg.logit_clip)
    return M_cand, L0
