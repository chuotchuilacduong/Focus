"""Optimizer-aware retained trajectory-field collection (spec section 6).

A retained client exposes a full-graph class-masked gradient at any model state.  We roll
out several probe trajectories with an *optimizer-aware* update driven by the aggregated
retained field bar g_R, caching (psi_h, xi_h, class gradients, total gradient) at every
step.  Forgotten clients are never queried.

Probe splits (train / anchor / fresh-per-stage / audit) use disjoint seeds; audit probes
never influence optimization or selection.
"""
import copy
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import make_model, normalized_adj, grad_wrt_model
from utils.fgd_metrics import _dense_norm_adj
from .types import ProbeCheckpoint


# --------------------------------------------------------------------------------------
# grad-list algebra (lists aligned with model.parameters() order)
# --------------------------------------------------------------------------------------
def detach_list(g) -> List[torch.Tensor]:
    return [t.detach().clone() for t in g]


def add_scaled(acc, g, scale):
    if acc is None:
        return [scale * t for t in g]
    return [a + scale * t for a, t in zip(acc, g)]


def scale_list(g, scale):
    return [scale * t for t in g]


def weighted_sum(grad_lists, weights):
    out = None
    for g, w in zip(grad_lists, weights):
        out = add_scaled(out, g, w)
    return out


def param_blocks(model) -> List[List[int]]:
    """Group consecutive parameters into one block per trainable GNN layer (weight+bias)."""
    blocks: List[List[int]] = []
    prefix_to_block: Dict[str, int] = {}
    for i, (name, _) in enumerate(model.named_parameters()):
        prefix = name.rsplit(".", 1)[0]
        if prefix not in prefix_to_block:
            prefix_to_block[prefix] = len(blocks)
            blocks.append([])
        blocks[prefix_to_block[prefix]].append(i)
    return blocks


# --------------------------------------------------------------------------------------
# retained client wrapper
# --------------------------------------------------------------------------------------
@dataclass
class RetainedClient:
    client_id: int
    x: torch.Tensor
    y: torch.Tensor
    adj_norm: torch.Tensor                     # full-graph normalized adjacency
    train_idx_by_class: Dict[int, torch.Tensor]


def build_retained_clients(retained_client_data, num_classes, device) -> List[RetainedClient]:
    out = []
    for c in retained_client_data:
        adj_norm = _dense_norm_adj(c.edge_index, c.x.size(0), device)
        train_idx = c.train_mask.nonzero().view(-1)
        by_class = {}
        for cls in range(num_classes):
            sel = train_idx[c.y[train_idx] == cls]
            if sel.numel() > 0:
                by_class[cls] = sel
        out.append(RetainedClient(c.client_id, c.x, c.y, adj_norm, by_class))
    return out


def client_class_gradient(model, rc: RetainedClient, c: int):
    """g_{k,c}(psi): full-graph class-masked gradient, detached list.  None if absent."""
    idx = rc.train_idx_by_class.get(c)
    if idx is None or idx.numel() == 0:
        return None, 0
    logits = model.forward(rc.x, rc.adj_norm)
    loss = F.nll_loss(logits[idx], rc.y[idx])
    grads = grad_wrt_model(loss, model, create_graph=False)
    return detach_list(grads), int(idx.numel())


def aggregate_retained_field(model, retained_clients, stats):
    """Return (class_grads dict, total_grad list) at the current ``model`` state.

    bar g_{R,c} = sum_k n_{k,c} g_{k,c} / N_{R,c} ;  bar g_R = sum_c pi_c^R bar g_{R,c}.
    """
    class_grads: Dict[int, List[torch.Tensor]] = {}
    for c in stats.retained_classes:
        grads, weights = [], []
        for rc in retained_clients:
            g, n = client_class_gradient(model, rc, c)
            if g is not None:
                grads.append(g)
                weights.append(n)
        if grads:
            total_n = sum(weights)
            class_grads[c] = weighted_sum(grads, [w / total_n for w in weights])
    total = weighted_sum(
        [class_grads[c] for c in class_grads],
        [stats.retained_class_priors[c] for c in class_grads],
    )
    return class_grads, total


# --------------------------------------------------------------------------------------
# optimizer-aware update from external gradients
# --------------------------------------------------------------------------------------
def _make_probe_optimizer(model, cfg):
    if cfg.probe_optimizer.lower() == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.probe_lr,
                               momentum=cfg.probe_momentum,
                               weight_decay=cfg.probe_weight_decay)
    if cfg.probe_optimizer.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.probe_lr,
                                weight_decay=cfg.probe_weight_decay)
    raise ValueError(f"unknown probe optimizer {cfg.probe_optimizer!r}")


def optimizer_step_from_external_gradients(model, optimizer, total_grad, cfg):
    """OptStep(psi_h, xi_h, bar g_R): inject the external field as .grad and step."""
    optimizer.zero_grad()
    for p, g in zip(model.parameters(), total_grad):
        p.grad = g.detach().clone()
    if cfg.probe_grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.probe_grad_clip)
    optimizer.step()


def collect_retained_trajectories(retained_clients, stats, num_feats, num_classes,
                                  args, cfg, device, num_trajectories, horizon, seed_base):
    """Roll out ``num_trajectories`` optimizer-aware probe trajectories of length ``horizon``.

    Returns a flat list of ProbeCheckpoint (one per (trajectory, step)).
    """
    trajectories: List[ProbeCheckpoint] = []
    for p in range(num_trajectories):
        torch.manual_seed(seed_base + p)
        model = make_model(num_feats, num_classes, args, device)
        model.train()
        optimizer = _make_probe_optimizer(model, cfg)
        for h in range(horizon):
            class_grads, total_grad = aggregate_retained_field(model, retained_clients, stats)
            trajectories.append(ProbeCheckpoint(
                model_state={k: v.detach().clone() for k, v in model.state_dict().items()},
                optimizer_state=copy.deepcopy(optimizer.state_dict()),
                class_gradients={c: detach_list(g) for c, g in class_grads.items()},
                total_gradient=detach_list(total_grad),
                trajectory_id=p,
                step_id=h,
            ))
            optimizer_step_from_external_gradients(model, optimizer, total_grad, cfg)
    return trajectories


def model_from_state(state, num_feats, num_classes, args, device):
    model = make_model(num_feats, num_classes, args, device)
    model.load_state_dict(state)
    return model
