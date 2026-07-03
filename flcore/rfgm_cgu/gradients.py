"""Client gradient generation, server aggregation, forget-exclusive projection and
server-graph gradients (flow.md sections 5-8).

Reuses ``utils.fgd_gnn_utils`` for the GCN gradient helpers and the cosine distance.
All client gradients are detached (only counts + gradients leave the client, flow.md
section 5 privacy note); the server-graph gradient keeps its graph so X'/Phi can be
optimised through it.
"""
from typing import Dict, List, Optional, Sequence
import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import (
    grad_wrt_model, detach_grads, flatten_grads, grad_sub,
    class_masked_loss, weighted_average_grads,
)


# --------------------------------------------------------------------------------------
# section 5: client class-wise retain / forget gradients
# --------------------------------------------------------------------------------------
def _class_grad(model, x, adj_norm, y, idx) -> tuple:
    logits = model.forward(x, adj_norm)
    loss = F.nll_loss(logits[idx], y[idx])
    return detach_grads(grad_wrt_model(loss, model, create_graph=False))


def client_full_gradient(model, x, adj_norm, y, train_idx):
    """One client's full-data gradient under ``model`` (loss over all its train nodes,
    full graph).  Returned flattened + detached, for the gradient-divergence diagnostic."""
    logits = model.forward(x, adj_norm)
    loss = F.nll_loss(logits[train_idx], y[train_idx])
    g = detach_grads(grad_wrt_model(loss, model, create_graph=False))
    return flatten_grads(g)


def client_gradients(model, split, num_classes):
    """Return (g_R, g_F, n_R, n_F) dicts keyed by class for one client under ``model``."""
    g_R, g_F, n_R, n_F = {}, {}, {}, {}
    for c in range(num_classes):
        ridx = split.retain_idx_by_class.get(c)
        if ridx is not None and ridx.numel() > 0:
            g_R[c] = _class_grad(model, split.x, split.retain_adj_norm, split.y, ridx)
            n_R[c] = int(ridx.numel())
        fidx = split.forget_idx_by_class.get(c)
        if fidx is not None and fidx.numel() > 0:
            g_F[c] = _class_grad(model, split.x, split.forget_adj_norm, split.y, fidx)
            n_F[c] = int(fidx.numel())
    return g_R, g_F, n_R, n_F


# --------------------------------------------------------------------------------------
# section 6: count-weighted server aggregation
# --------------------------------------------------------------------------------------
def _aggregate_one(grads_by_client: List[dict], counts_by_client: List[dict],
                   num_classes: int) -> Dict[int, tuple]:
    out = {}
    for c in range(num_classes):
        grads, weights = [], []
        for g, n in zip(grads_by_client, counts_by_client):
            if c in g:
                grads.append(g[c])
                weights.append(n[c])
        if grads:
            out[c] = weighted_average_grads(grads, weights)  # renormalised by sum of n
    return out


def aggregate_gradients(packets, num_classes):
    """packets: list of (g_R, g_F, n_R, n_F).  Returns (g_R_c, g_F_c) class dicts."""
    g_R_list = [p[0] for p in packets]
    g_F_list = [p[1] for p in packets]
    n_R_list = [p[2] for p in packets]
    n_F_list = [p[3] for p in packets]
    g_R_c = _aggregate_one(g_R_list, n_R_list, num_classes)
    g_F_c = _aggregate_one(g_F_list, n_F_list, num_classes)
    return g_R_c, g_F_c


# --------------------------------------------------------------------------------------
# section 7: forget-exclusive projection
# --------------------------------------------------------------------------------------
def project(u: Sequence[torch.Tensor], v: Sequence[torch.Tensor], eps: float = 1e-12) -> tuple:
    """Project gradient ``u`` onto ``v`` (treated as flat vectors), return a layer tuple."""
    uf, vf = flatten_grads(u), flatten_grads(v)
    coeff = torch.dot(uf, vf) / (torch.dot(vf, vf) + eps)
    return tuple(coeff * vi for vi in v)


def forget_exclusive(g_F_c: Dict[int, tuple], g_R_c: Dict[int, tuple],
                     use_projection: bool = True) -> Dict[int, Optional[tuple]]:
    """g^F_ex_c = g^F_c - Proj_{g^R_c}(g^F_c).  Falls back to g^F_c if retain absent or
    projection disabled."""
    out = {}
    for c, gf in g_F_c.items():
        if not use_projection or c not in g_R_c:
            out[c] = gf
        else:
            out[c] = grad_sub(gf, project(gf, g_R_c[c]))
    return out


# --------------------------------------------------------------------------------------
# section 8: server condensed-graph class gradients (differentiable in X'/Phi)
# --------------------------------------------------------------------------------------
def server_class_gradients(model, x, y, adj_norm, num_classes, create_graph=True):
    """g^S_c = grad_psi L(h_psi(A'_Phi, X'), Y'_c) for every present class c."""
    out = {}
    for c in range(num_classes):
        loss_sc = class_masked_loss(model, adj_norm, x, y, c)
        if loss_sc is None:
            continue
        out[c] = grad_wrt_model(loss_sc, model, create_graph=create_graph)
    return out
