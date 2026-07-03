"""Container types for condensed graphs.

`CondensedGraph` holds a client teacher S_k = (A'_k, X'_k, Y'_k).
`ServerGraph` holds the server condensed graph S~_psi = (h_Phi(X~), X~, Y~) with the
trainable parameters psi = (X~, Phi).

Adjacency is *not* stored as a dense matrix when an edge generator (PGE) is present;
instead it is produced on demand from the features so that gradients can flow into psi
during Algorithm 2 / 3.  `build_adj_from_mlp` (see ``gnn_utils``) is the single place
that turns features + Phi into an adjacency.
"""
from dataclasses import dataclass, field
from typing import Optional
import torch
import torch.nn as nn


@dataclass
class CondensedGraph:
    """A frozen client teacher S_k.

    Attributes:
        x: synthetic node features, shape [n, d]  (detached, no grad).
        y: synthetic node labels, shape [n].
        adj: dense synthetic adjacency [n, n] with zero diagonal and no self loops
            (self loops are added by ``normalize_adj_tensor``). Detached.
        client_id: owning client id.
        class_counts: {class_index: n_{k,c}} number of synthetic nodes per class.
    """
    x: torch.Tensor
    y: torch.Tensor
    adj: torch.Tensor
    client_id: int
    class_counts: dict = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    def to(self, device):
        self.x = self.x.to(device)
        self.y = self.y.to(device)
        self.adj = self.adj.to(device)
        return self


@dataclass
class ServerGraph:
    """The server condensed graph with trainable psi = (X~, Phi).

    Attributes:
        x: nn.Parameter synthetic features X~  [N, d].
        y: synthetic labels Y~ [N]  (fixed).
        phi: edge generator Phi (a PGE / symmetric MLP). May be None for a
            feature-only variant, in which case ``adj`` is used as a fixed graph.
        adj: optional fixed dense adjacency (used only when phi is None).
    """
    x: nn.Parameter
    y: torch.Tensor
    phi: Optional[nn.Module] = None
    adj: Optional[torch.Tensor] = None

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    def parameters(self, include_phi: bool = True):
        """psi parameters: X~ and (optionally) Phi."""
        params = [self.x]
        if include_phi and self.phi is not None:
            params += list(self.phi.parameters())
        return params
