"""Synthetic class gradients and the importance-corrected field loss (spec sections 8/13).

g_{u,c}(psi) = grad_psi L_{u,c}(S; psi), the model-parameter gradient of the class-masked
loss on the synthetic graph S=(A,X).  It is computed with ``create_graph=True`` so that the
field loss D_tau(g_{u,c}, sg[bar g_{R,c}]) remains differentiable in the *graph* parameters
(features / topology adapters) -- the required mixed second-order term -- via autograd
vector-Jacobian products, never a materialized Hessian.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import normalized_adj, grad_wrt_model
from .probes import model_from_state
from .distance import d_tau


def build_probe_models(probes, num_feats, num_classes, args, device):
    """Pre-build (and cache) one fixed-weight probe model per checkpoint.

    The model parameters are treated as constants; we only differentiate the class loss
    w.r.t. them (create_graph=True) to get a graph-dependent gradient.  eval() disables
    dropout so the synthetic gradient is deterministic.
    """
    models = []
    for ckpt in probes:
        m = model_from_state(ckpt.model_state, num_feats, num_classes, args, device)
        m.eval()
        models.append(m)
    return models


def synthetic_class_gradient(model, x, adj_norm, labels, c, create_graph=True):
    """g_{u,c}: list of per-parameter gradients (None if class absent).

    ``create_graph=True`` (default) keeps the result differentiable in the graph for the
    field loss; calibration / rollout pass ``create_graph=False``.
    """
    idx = (labels == c).nonzero().view(-1)
    if idx.numel() == 0:
        return None
    logits = model.forward(x, adj_norm)
    loss = F.nll_loss(logits[idx], labels[idx])      # mean over class-c nodes == 1/N'_c sum
    return list(grad_wrt_model(loss, model, create_graph=create_graph))


def field_loss(batch, probe_models, probes, x_s, adj_norm_s, labels, blocks, tau, cfg):
    """\hat L_field over a sampled batch of (probe_index, class, importance_weight).

    Returns (loss_tensor, n_terms).  ``adj_norm_s`` is the normalized synthetic adjacency
    (differentiable in the graph parameters); ``x_s`` the synthetic features.
    """
    loss = None
    n = 0
    for (p, c, w) in batch:
        g_u = synthetic_class_gradient(probe_models[p], x_s, adj_norm_s, labels, c)
        if g_u is None:
            continue
        target = probes[p].class_gradients[c]
        term = w * d_tau(g_u, target, blocks, tau, cfg)
        loss = term if loss is None else loss + term
        n += 1
    if loss is None:
        return None, 0
    return loss / n, n


@dataclass
class FieldContext:
    """Everything needed to evaluate the sampled field loss for a given soft graph."""
    probe_models: list
    train_probes: list
    sampler: object          # FieldSampler
    blocks: list
    tau: list
    labels: torch.Tensor
    cfg: object

    def sampled_loss(self, x_s, adj_norm_s):
        batch = self.sampler.sample()
        return field_loss(batch, self.probe_models, self.train_probes, x_s, adj_norm_s,
                          self.labels, self.blocks, self.tau, self.cfg)
