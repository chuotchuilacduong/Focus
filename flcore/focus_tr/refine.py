"""Fixed-support refinement (spec section 17).

After materialization the support is frozen and the low-rank topology factors are frozen;
we optimize one sparse logit residual ``z`` per selected undirected edge (NOT a low-rank
update), optionally keeping the feature factors trainable.  The final on-support logits are
clipped to [-kappa, kappa].  Stage 1 is feature-only and does not optimize ``z``.
"""
import torch
import torch.nn as nn

from .types import MaterializedCandidate
from .materialize import degree_stats


def _scatter_residual(z, edges, B, device):
    """Z(z): symmetric [B,B] with z on selected undirected edges, 0 elsewhere."""
    Z = torch.zeros(B, B, device=device)
    if edges.numel() > 0:
        i, j = edges[:, 0], edges[:, 1]
        Z = Z.index_put((i, j), z, accumulate=False)
        Z = Z.index_put((j, i), z, accumulate=False)
    return Z


def feature_only_refine(persistent, runtime, ctx, cfg):
    """Stage 1: optimize feature factors only, on the persistent topology."""
    s = runtime.stage_index
    opt = torch.optim.Adam(runtime.feature_params(), lr=cfg.refinement_lr[s])
    adj_norm = runtime.soft_adj_norm()   # persistent adjacency (detached topology)
    last = {}
    for _ in range(cfg.refinement_steps[s]):
        opt.zero_grad()
        x_s = runtime.features()
        floss, n = ctx.sampled_loss(x_s, adj_norm)
        if floss is None:
            break
        dx = runtime.delta_x()
        reg_x = cfg.lambda_x[s] * (dx ** 2).sum()
        reg_f = 0.5 * cfg.lambda_factor * (runtime.ux ** 2).sum() + \
            0.5 * cfg.lambda_factor * (runtime.vx ** 2).sum()
        loss = floss + reg_x + reg_f
        loss.backward()
        opt.step()
        last = {"field": float(floss.item()), "n_terms": n}

    with torch.no_grad():
        x_final = runtime.features().detach().clone()
    return MaterializedCandidate(
        x=x_final,
        logits=persistent.logits.detach().clone(),
        mask=persistent.mask.detach().clone(),
        provisional_adjacency=persistent.adjacency().detach().clone(),
        selected_edges=torch.zeros(0, 2, dtype=torch.long, device=persistent.x.device),
        stage_index=s,
        soft_metrics=dict(runtime_soft=last),
        refinement_metrics=last,
    )


def fixed_support_refine(persistent, runtime, mask, edges, ctx, cfg):
    """Stages 2-4: freeze support + topology factors; optimize sparse residual z (+ feats)."""
    s = runtime.stage_index
    B = persistent.x.size(0)
    device = persistent.x.device

    soft_logits = runtime.soft_logits().detach()                 # sg[L_s]
    prov_adj = mask.float() * torch.sigmoid(mask.float() * soft_logits)

    z = nn.Parameter(torch.zeros(edges.size(0), device=device))
    params = [z] + runtime.feature_params()                       # features stay trainable
    opt = torch.optim.Adam(params, lr=cfg.refinement_lr[s])

    n_edges = max(1, edges.size(0))
    last = {}
    for _ in range(cfg.refinement_steps[s]):
        opt.zero_grad()
        Z = _scatter_residual(z, edges, B, device)
        L_fs = mask.float() * (soft_logits + Z)
        A_fs = mask.float() * torch.sigmoid(L_fs)
        from utils.fgd_gnn_utils import normalized_adj
        adj_norm = normalized_adj(A_fs)
        x_s = runtime.features()

        floss, n = ctx.sampled_loss(x_s, adj_norm)
        if floss is None:
            break
        dx = runtime.delta_x()
        reg_x = cfg.lambda_x[s] * (dx ** 2).sum()
        reg_f = 0.5 * cfg.lambda_factor * (runtime.ux ** 2).sum() + \
            0.5 * cfg.lambda_factor * (runtime.vx ** 2).sum()
        reg_z = (cfg.lambda_sparse_edge[s] / (n_edges + 1e-12)) * (z ** 2).sum()
        deg_fs = (A_fs.sum(dim=1) - prov_adj.sum(dim=1)) ** 2
        reg_deg = cfg.lambda_refine_degree[s] * deg_fs.mean()

        loss = floss + reg_x + reg_f + reg_z + reg_deg
        loss.backward()
        opt.step()
        last = {"field": float(floss.item()), "n_terms": n,
                "reg_z": float(reg_z.item()), "reg_deg": float(reg_deg.item())}

    with torch.no_grad():
        Z = _scatter_residual(z.detach(), edges, B, device)
        L_fs = mask.float() * (soft_logits + Z)
        L_hat = mask.float() * torch.clamp(L_fs, -cfg.logit_clip, cfg.logit_clip)
        A_hat = mask.float() * torch.sigmoid(L_hat)
        x_final = runtime.features().detach().clone()

    stats = degree_stats(mask)
    return MaterializedCandidate(
        x=x_final,
        logits=L_hat.detach().clone(),
        mask=mask.detach().clone(),
        provisional_adjacency=A_hat.detach().clone(),
        selected_edges=edges,
        stage_index=s,
        soft_metrics=stats,
        refinement_metrics=last,
    )
