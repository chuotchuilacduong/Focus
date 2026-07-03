"""Client retain/forget graph split (flow.md section 4).

For each client we produce the inputs needed to compute class-wise retain and forget
gradients (section 5):

* ``retain_adj_norm`` - normalised adjacency for the retain forward pass.  Forgotten
  nodes are *isolated* (their incident edges are dropped) so they cannot leak into the
  retain gradient, matching ``G_k^R = G_k with V_F and incident edges removed``.
* ``forget_adj_norm`` - normalised adjacency for the forget forward pass.  This keeps the
  full graph so the L-hop message-passing context around the forgotten nodes is intact
  (flow.md section 4.2 rationale), while the forget *loss* is applied only on the actual
  forgotten nodes via ``forget_idx_by_class``.

Supported scenarios: ``full_client``, ``class_forget``, ``partial_node`` (edge forgetting
is approximated by treating the edges' endpoints as forgotten nodes).
"""
from dataclasses import dataclass, field
from typing import Dict, List
import torch
from torch_geometric.utils import to_dense_adj, k_hop_subgraph

from utils.fgd_gnn_utils import normalized_adj


@dataclass
class ClientSplit:
    client_id: int
    x: torch.Tensor
    y: torch.Tensor
    retain_adj_norm: torch.Tensor
    forget_adj_norm: torch.Tensor
    retain_idx_by_class: Dict[int, torch.Tensor] = field(default_factory=dict)
    forget_idx_by_class: Dict[int, torch.Tensor] = field(default_factory=dict)

    @property
    def has_forget(self) -> bool:
        return any(idx.numel() > 0 for idx in self.forget_idx_by_class.values())

    @property
    def has_retain(self) -> bool:
        return any(idx.numel() > 0 for idx in self.retain_idx_by_class.values())


def _raw_dense_adj(edge_index, num_nodes, device):
    adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].to(device)
    adj = ((adj + adj.t()) > 0).float()
    adj.fill_diagonal_(0.0)
    return adj


def _isolate(adj: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """Return a copy of ``adj`` with all edges incident to ``nodes`` removed."""
    if nodes.numel() == 0:
        return adj
    a = adj.clone()
    a[nodes, :] = 0.0
    a[:, nodes] = 0.0
    return a


def _ego_subgraph(spec, edge_index, num_nodes, default_hops, device) -> torch.Tensor:
    """Induced k-hop ego subgraph node set V_F.

    ``spec`` is {"seed": node_id|[node_ids], "hops": k}; falls back to ``default_hops``.
    """
    seed = spec["seed"]
    hops = int(spec.get("hops", default_hops))
    seed_t = torch.as_tensor([seed] if isinstance(seed, int) else seed,
                             dtype=torch.long, device=device)
    seed_t = seed_t[seed_t < num_nodes]
    if seed_t.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    subset, _, _, _ = k_hop_subgraph(seed_t, hops, edge_index, num_nodes=num_nodes,
                                     relabel_nodes=False)
    return subset.to(device)


def _group_by_class(node_idx: torch.Tensor, y: torch.Tensor, num_classes: int):
    out = {}
    for c in range(num_classes):
        sel = node_idx[y[node_idx] == c]
        if sel.numel() > 0:
            out[c] = sel
    return out


def _train_nodes(client) -> torch.Tensor:
    return client.train_mask.nonzero().view(-1)


def split_client(client, forget_request, num_classes, device) -> ClientSplit:
    """Build the retain/forget split for one client given the global forget request."""
    scenario = forget_request["scenario"]
    train_idx = _train_nodes(client)
    raw_adj = _raw_dense_adj(client.edge_index, client.x.size(0), device)

    forget_nodes = torch.empty(0, dtype=torch.long, device=device)
    retain_nodes = train_idx
    isolate_nodes = None  # nodes whose edges are dropped from G_R (defaults to forget_nodes)

    if scenario == "full_client":
        if client.client_id in forget_request["forget_clients"]:
            forget_nodes, retain_nodes = train_idx, torch.empty(0, dtype=torch.long, device=device)

    elif scenario == "class_forget":
        targets = forget_request["forget_classes"]
        affected = forget_request["forget_clients"] or None  # None = all clients
        if affected is None or client.client_id in affected:
            is_forget = torch.zeros_like(train_idx, dtype=torch.bool)
            for cf in targets:
                is_forget |= (client.y[train_idx] == cf)
            forget_nodes = train_idx[is_forget]
            retain_nodes = train_idx[~is_forget]

    elif scenario == "subgraph":
        spec = forget_request["forget_subgraph"].get(client.client_id)
        if spec:
            ego = _ego_subgraph(spec, client.edge_index, client.x.size(0),
                                forget_request["l_hop_context"], device)
            # forget loss targets the *training* members inside the ego region
            forget_nodes = ego[client.train_mask[ego]]
            in_ego = torch.zeros(train_idx.numel(), dtype=torch.bool, device=device)
            ego_set = set(ego.tolist())
            for i, n in enumerate(train_idx.tolist()):
                if n in ego_set:
                    in_ego[i] = True
            retain_nodes = train_idx[~in_ego]
            # remove the whole subgraph region's edges from G_R (topology forgetting)
            isolate_nodes = ego

    elif scenario in ("partial_node", "partial_edge"):
        nodes = forget_request["forget_nodes_by_client"].get(client.client_id, [])
        if scenario == "partial_edge":
            # approximate edge forgetting by its endpoints
            edges = forget_request.get("forget_edges_by_client", {}).get(client.client_id, [])
            nodes = sorted({n for e in edges for n in e})
        if len(nodes) > 0:
            vf = torch.as_tensor(nodes, dtype=torch.long, device=device)
            # only forget nodes that are part of this client's training set
            vf = vf[client.train_mask[vf]]
            forget_nodes = vf
            mask = torch.ones(train_idx.numel(), dtype=torch.bool, device=device)
            forget_set = set(vf.tolist())
            for i, n in enumerate(train_idx.tolist()):
                if n in forget_set:
                    mask[i] = False
            retain_nodes = train_idx[mask]
    else:
        raise ValueError(f"unknown scenario {scenario!r}")

    if isolate_nodes is None:
        isolate_nodes = forget_nodes
    retain_adj_norm = normalized_adj(_isolate(raw_adj, isolate_nodes))
    forget_adj_norm = normalized_adj(raw_adj)  # full graph keeps L-hop context

    return ClientSplit(
        client_id=client.client_id,
        x=client.x,
        y=client.y,
        retain_adj_norm=retain_adj_norm,
        forget_adj_norm=forget_adj_norm,
        retain_idx_by_class=_group_by_class(retain_nodes, client.y, num_classes),
        forget_idx_by_class=_group_by_class(forget_nodes, client.y, num_classes),
    )


def build_forget_request(cfg) -> dict:
    return {
        "scenario": cfg.scenario,
        "forget_clients": list(cfg.forget_clients),
        "forget_classes": list(cfg.forget_classes),
        "forget_nodes_by_client": dict(cfg.forget_nodes_by_client),
        "forget_subgraph": dict(cfg.forget_subgraph),
        "l_hop_context": cfg.l_hop_context,
    }


def split_all_clients(fed_data, forget_request, device) -> List[ClientSplit]:
    return [split_client(c, forget_request, fed_data.num_classes, device)
            for c in fed_data.clients]
