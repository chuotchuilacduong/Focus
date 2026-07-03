"""Server condensed graph construction and unlearned-graph initialisation
(flow.md sections 10-11, Stage A.3 and Stage B.4).

* ``build_server_graph`` builds S_g = concat(S_1, ..., S_K): X' is the concatenation of
  the client teacher features (a trainable nn.Parameter), Y' the concatenation of the
  teacher labels, and Phi a fresh server-level edge generator (the PGE / symmetric
  sigmoid MLP from FedGM).  A per-node ``client_id`` / class bookkeeping array lets us
  delete blocks later.
* ``init_unlearned_graph`` initialises S_u from the *retained* blocks of S_g
  (flow.md 10.1): forgotten blocks are deleted, the surviving features become the new
  trainable X', Phi weights are carried over, and the retained slice of the old
  adjacency / features is recorded as the drift anchor (A'_anchor, X'_anchor).
"""
from dataclasses import dataclass
import torch
import torch.nn as nn

from model.fgd_graphs import ServerGraph
from utils.fgd_gnn_utils import make_edge_generator, build_adj_from_mlp, normalized_adj


@dataclass
class ServerGraphMeta:
    node_client: torch.Tensor   # [N] owning client id per synthetic node
    node_class: torch.Tensor    # [N] class per synthetic node (== y)


def server_adj_norm(sg: ServerGraph) -> torch.Tensor:
    if sg.phi is not None:
        return normalized_adj(build_adj_from_mlp(sg.x, sg.phi))
    return normalized_adj(sg.adj)


def build_server_graph(store, fed_data, args, cfg, device):
    """S_g = concat(teachers).  Returns (ServerGraph, ServerGraphMeta)."""
    x_list, y_list, client_list = [], [], []
    for cid in sorted(store.keys()):
        S_k = store[cid]
        x_list.append(S_k.x.detach())
        y_list.append(S_k.y.detach())
        client_list.append(torch.full((S_k.num_nodes,), cid, dtype=torch.long, device=device))
    x_cat = torch.cat(x_list, dim=0)
    y_cat = torch.cat(y_list, dim=0)
    node_client = torch.cat(client_list, dim=0)

    x_tilde = nn.Parameter(x_cat.clone())
    phi = make_edge_generator(fed_data.num_feats, x_tilde.size(0), args, device)
    sg = ServerGraph(x=x_tilde, y=y_cat, phi=phi)
    meta = ServerGraphMeta(node_client=node_client, node_class=y_cat.clone())
    return sg, meta


def _keep_mask(meta: ServerGraphMeta, forget_request, device) -> torch.Tensor:
    scenario = forget_request["scenario"]
    keep = torch.ones(meta.node_client.numel(), dtype=torch.bool, device=device)
    if scenario == "full_client":
        for f in forget_request["forget_clients"]:
            keep &= (meta.node_client != f)
    elif scenario == "class_forget":
        affected = forget_request["forget_clients"] or None
        for cf in forget_request["forget_classes"]:
            drop = (meta.node_class == cf)
            if affected is not None:
                in_aff = torch.zeros_like(drop)
                for f in affected:
                    in_aff |= (meta.node_client == f)
                drop &= in_aff
            keep &= ~drop
    # partial_node / partial_edge: keep all synthetic nodes (repair-only, flow.md 10.2)
    return keep


def init_unlearned_graph(server_graph: ServerGraph, meta: ServerGraphMeta,
                         forget_request, fed_data, args, cfg, device):
    """Initialise S_u from retained blocks of S_g.  Returns (S_u, meta_u, X_anchor, A_anchor)."""
    with torch.no_grad():
        old_adj = build_adj_from_mlp(server_graph.x, server_graph.phi).detach()
    keep = _keep_mask(meta, forget_request, device)
    keep_idx = keep.nonzero().view(-1)

    x_keep = server_graph.x.detach()[keep_idx].clone()
    y_keep = server_graph.y[keep_idx].clone()

    x_u = nn.Parameter(x_keep)
    phi_u = make_edge_generator(fed_data.num_feats, x_u.size(0), args, device)
    # carry over the learned topology weights (architecture is node-count independent)
    phi_u.load_state_dict(server_graph.phi.state_dict())

    sg_u = ServerGraph(x=x_u, y=y_keep, phi=phi_u)
    meta_u = ServerGraphMeta(node_client=meta.node_client[keep_idx].clone(),
                             node_class=meta.node_class[keep_idx].clone())

    X_anchor = x_keep.detach().clone()
    A_anchor = old_adj[keep_idx][:, keep_idx].detach().clone()
    return sg_u, meta_u, X_anchor, A_anchor
