"""Algorithm 1 - FL weight training rounds on condensed graphs (README section 4).

Standard FedAvg-style *weight* exchange (this is the stage that differs most from the
original FedGM, which exchanges class gradients instead).  Clients train a GCN locally
on their condensed teacher S_k; the server averages weight deltas and stores a small set
of checkpoints theta_hist used later as gradient-generation weights (Algorithms 2 & 3).
"""
import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import (
    make_model, normalized_adj,
    subtract_state_dict, add_state_dict, copy_state_dict, weighted_average_state_dicts,
)


def local_train_on_condensed(init_state_dict, S_k, num_feats, num_classes,
                             args, device, epochs, lr, weight_decay=None):
    """Train a fresh GCN initialised from ``init_state_dict`` on S_k; return its state."""
    model = make_model(num_feats, num_classes, args, device)
    model.load_state_dict(init_state_dict)
    model.train()
    adj_norm = normalized_adj(S_k.adj)
    wd = args.weight_decay if weight_decay is None else weight_decay
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        logits = model.forward(S_k.x, adj_norm)
        loss = F.nll_loss(logits, S_k.y)
        loss.backward()
        opt.step()
    return copy_state_dict(model.state_dict())


def _checkpoint_rounds(R, num_checkpoints):
    """Round indices at which to snapshot W (always includes the final round)."""
    if num_checkpoints >= R:
        return set(range(R))
    step = max(1, R // num_checkpoints)
    rounds = set(range(step - 1, R, step))
    rounds.add(R - 1)
    return rounds


def fl_weight_training(store, fed_data, args, cfg, device,
                       client_ids=None, lr=None, epochs=None, rounds=None,
                       verbose=False):
    """Run FedAvg weight training over the condensed teachers.

    Returns (W_all, theta_hist) where theta_hist is a list of state-dict checkpoints.
    """
    client_ids = client_ids if client_ids is not None else sorted(store.keys())
    lr = cfg.lr_local if lr is None else lr
    epochs = cfg.E_local if epochs is None else epochs
    rounds = cfg.R_fl_training if rounds is None else rounds

    # client aggregation weights: number of real train nodes.
    train_counts = {c.client_id: max(1, c.num_train) for c in fed_data.clients}

    W = copy_state_dict(make_model(fed_data.num_feats, fed_data.num_classes, args, device).state_dict())
    save_at = _checkpoint_rounds(rounds, cfg.num_checkpoints)
    theta_hist = []

    for r in range(rounds):
        deltas, weights = [], []
        for k in client_ids:
            W_k = local_train_on_condensed(
                W, store[k], fed_data.num_feats, fed_data.num_classes,
                args, device, epochs, lr)
            deltas.append(subtract_state_dict(W_k, W))
            weights.append(train_counts[k])
        W = add_state_dict(W, weighted_average_state_dicts(deltas, weights))
        if r in save_at:
            theta_hist.append(copy_state_dict(W))
        if verbose:
            print(f"  [Alg1] round {r} done ({len(client_ids)} clients)"
                  + ("  [checkpoint]" if r in save_at else ""))

    return W, theta_hist
