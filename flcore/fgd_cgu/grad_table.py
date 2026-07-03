"""Class-wise teacher gradient table shared by Algorithms 2 and 3.

For each checkpoint theta^(m), client k and class c:

    g_{k,c}^{(m)} = grad_theta L_c( GNN_theta^(m)(S_k), Y'_k )

These gradients do *not* depend on the server graph parameters psi, so the table is
precomputed once (with ``create_graph=False``) and reused.  ``L_c`` is the class-masked
loss on the full teacher graph S_k (not an induced subgraph), as required by the README.
"""
import torch

from utils.fgd_gnn_utils import (
    make_model, normalized_adj, class_masked_loss, grad_wrt_model,
    detach_grads, weighted_average_grads,
)


def compute_gradient_table(store, theta_hist, num_feats, num_classes, args, device):
    """Return grad_table[m][k][c] = detached grad tuple, for present (k, c)."""
    grad_table = []
    # one reusable model whose weights are swapped per checkpoint
    model = make_model(num_feats, num_classes, args, device)
    for theta_state in theta_hist:
        model.load_state_dict(theta_state)
        model.train()
        per_ckpt = {}
        for k, S_k in store.items():
            adj_norm = normalized_adj(S_k.adj)
            per_ckpt[k] = {}
            for c in range(num_classes):
                loss_kc = class_masked_loss(model, adj_norm, S_k.x, S_k.y, c)
                if loss_kc is None:
                    continue
                g = detach_grads(grad_wrt_model(loss_kc, model, create_graph=False))
                per_ckpt[k][c] = g
        grad_table.append(per_ckpt)
    return grad_table


def class_weights(store, num_classes):
    """w_{k,c} from synthetic class counts; returns {c: {k: count}}."""
    cw = {c: {} for c in range(num_classes)}
    for k, S_k in store.items():
        for c, n in S_k.class_counts.items():
            if n > 0:
                cw[c][k] = n
    return cw


def all_client_barycenter(grad_table, cw, clients, num_classes):
    """g_FL,c^(m) = sum_k w_{k,c} g_{k,c}^(m) over the given clients.

    Returns g_FL[m][c] = grad tuple (detached). Skips (m,c) with no contributing client.
    """
    g_FL = []
    for per_ckpt in grad_table:
        cur = {}
        for c in range(num_classes):
            grads, weights = [], []
            for k in clients:
                if k in per_ckpt and c in per_ckpt[k] and k in cw[c]:
                    grads.append(per_ckpt[k][c])
                    weights.append(cw[c][k])
            if grads:
                cur[c] = weighted_average_grads(grads, weights)
        g_FL.append(cur)
    return g_FL
