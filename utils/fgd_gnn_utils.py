"""Shared GNN / gradient helpers for FGD-CGU.

These follow the helper definitions in ``README_FGD_CGU_algorithm.md`` (section 9) but
reuse the existing FedGM building blocks:

* model         -> ``model.gcn.GCN_kipf`` (2-layer GCN, returns log_softmax)
* edge generator-> ``flcore.fedgm.pge.PGE`` (symmetric sigmoid MLP edge generator h_Phi)
* adjacency norm-> ``flcore.fedgm.utils.normalize_adj_tensor``

Adaptation note vs README ``build_adj_from_mlp``: PGE already returns a symmetric,
zero-diagonal sigmoid adjacency.  The README pseudocode then adds I and normalizes;
``normalize_adj_tensor`` adds the self-loop (A + I) internally, so we feed it the raw
zero-diagonal adjacency to avoid double-counting self loops.
"""
from typing import List, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.gcn import GCN_kipf
from flcore.fedgm.pge import PGE
from flcore.fedgm.utils import normalize_adj_tensor


# --------------------------------------------------------------------------------------
# factories
# --------------------------------------------------------------------------------------
def make_model(num_feats: int, num_classes: int, args, device) -> GCN_kipf:
    """Fresh GCN with re-initialised weights (the README ``model_fn``)."""
    model = GCN_kipf(
        nfeat=num_feats,
        nhid=args.hid_dim,
        nclass=num_classes,
        nlayers=args.num_layers,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
    ).to(device)
    model.initialize()
    return model


def make_edge_generator(num_feats: int, num_nodes: int, args, device) -> PGE:
    """Fresh edge generator Phi = h_Phi (the README ``edge_mlp_fn``)."""
    return PGE(nfeat=num_feats, nnodes=num_nodes, device=device, args=args).to(device)


# --------------------------------------------------------------------------------------
# adjacency
# --------------------------------------------------------------------------------------
def build_adj_from_mlp(x: torch.Tensor, phi: PGE) -> torch.Tensor:
    """A~ = h_Phi(X~): symmetric sigmoid adjacency, zero diagonal (no self loop yet)."""
    return phi(x)


def normalized_adj(adj: torch.Tensor) -> torch.Tensor:
    """(D+I)^-1/2 (A+I) (D+I)^-1/2 for a dense adjacency."""
    return normalize_adj_tensor(adj, sparse=False)


# --------------------------------------------------------------------------------------
# losses / gradients (README section 9)
# --------------------------------------------------------------------------------------
def class_masked_loss(model: GCN_kipf, adj_norm: torch.Tensor, x: torch.Tensor,
                      y: torch.Tensor, c: int):
    """Class-masked loss on the *full* graph (not an induced subgraph).

    Returns None if class c is absent.  GCN_kipf returns log-probabilities, so we use
    nll_loss (equivalent to cross-entropy on logits).
    """
    idx = (y == c).nonzero().view(-1)
    if idx.numel() == 0:
        return None
    logits = model.forward(x, adj_norm)
    return F.nll_loss(logits[idx], y[idx])


def grad_wrt_model(loss: torch.Tensor, model: nn.Module, create_graph: bool) -> tuple:
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(
        loss, params, create_graph=create_graph, retain_graph=True, allow_unused=False
    )
    return grads


def grad_distance(g1: Sequence[torch.Tensor], g2: Sequence[torch.Tensor]) -> torch.Tensor:
    """Sum over layers of (1 - cosine similarity).  g2 may be detached."""
    dist = g1[0].new_zeros(())
    for a, b in zip(g1, g2):
        dist = dist + (1.0 - F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0, eps=1e-12))
    return dist


# --------------------------------------------------------------------------------------
# gradient algebra (README section 9)
# --------------------------------------------------------------------------------------
def flatten_grads(g: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([x.reshape(-1) for x in g])


def detach_grads(g: Sequence[torch.Tensor]) -> tuple:
    return tuple(x.detach() for x in g)


def grad_add(g1, g2):
    return tuple(a + b for a, b in zip(g1, g2))


def grad_sub(g1, g2):
    return tuple(a - b for a, b in zip(g1, g2))


def grad_mul(g, scalar):
    return tuple(scalar * x for x in g)


def grad_norm(g: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.sqrt(sum((x.detach() ** 2).sum() for x in g))


def weighted_average_grads(grad_list: List[Sequence[torch.Tensor]],
                           weights: Sequence[float]) -> tuple:
    """Per-layer weighted average; weights are renormalised to sum to 1."""
    w = torch.tensor(weights, dtype=torch.float32, device=grad_list[0][0].device)
    w = w / w.sum()
    out = []
    for layer_grads in zip(*grad_list):
        g = sum(wi * lg for wi, lg in zip(w, layer_grads))
        out.append(g.detach())
    return tuple(out)


# --------------------------------------------------------------------------------------
# state-dict algebra (Algorithms 1 & 4)
# --------------------------------------------------------------------------------------
def subtract_state_dict(a: dict, b: dict) -> dict:
    return {k: a[k] - b[k] for k in a}


def add_state_dict(a: dict, delta: dict) -> dict:
    return {k: a[k] + delta[k] for k in a}


def copy_state_dict(sd: dict) -> dict:
    return {k: v.detach().clone() for k, v in sd.items()}


def weighted_average_state_dicts(deltas: List[dict], weights: Sequence[float]) -> dict:
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.sum()
    out = {k: torch.zeros_like(v) for k, v in deltas[0].items()}
    for wi, d in zip(w, deltas):
        for k in out:
            out[k] = out[k] + wi.item() * d[k]
    return out
