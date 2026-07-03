"""Fresh global model training (spec section 21).

A new GCN is trained from scratch (always a fresh random init) on the committed persistent
graph with per-node class weights ``omega_i = pi^R_{Y_i} / N'_{Y_i}`` so that the retained
class proportions are respected regardless of the synthetic class budget.  The old
all-client model is discarded.
"""
import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import make_model, normalized_adj, copy_state_dict


def _node_weights(labels, stats, device):
    Nc = {int(c): int((labels == c).sum()) for c in torch.unique(labels).tolist()}
    omega = torch.zeros(labels.size(0), device=device)
    for i in range(labels.size(0)):
        c = int(labels[i])
        pi = stats.retained_class_priors.get(c, 0.0)
        omega[i] = pi / max(1, Nc.get(c, 1))
    total = omega.sum()
    return omega / total if total > 0 else omega


def train_fresh_global_model(persistent, stats, num_feats, num_classes, args, cfg, device,
                             seed):
    torch.manual_seed(seed)
    adj_norm = normalized_adj(persistent.adjacency().detach())
    x = persistent.x.detach()
    y = persistent.labels
    omega = _node_weights(y, stats, device)

    model = make_model(num_feats, num_classes, args, device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.fresh_model_lr,
                           weight_decay=cfg.fresh_model_weight_decay)
    for _ in range(cfg.fresh_model_epochs):
        opt.zero_grad()
        logits = model.forward(x, adj_norm)
        per_node = F.nll_loss(logits, y, reduction="none")
        loss = (omega * per_node).sum()
        loss.backward()
        opt.step()
    return copy_state_dict(model.state_dict())
