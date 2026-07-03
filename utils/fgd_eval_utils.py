"""Train a downstream GCN on a condensed graph for evaluation.

This mirrors how the original FedGM evaluates a condensed graph: fit a fresh GCN on the
synthetic (X, A, Y) and then predict on the real graphs.  Here it converts a server graph
(or any condensed graph) into deployable weights W for the accuracy/MIA metrics.
"""
import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import make_model, normalized_adj, build_adj_from_mlp, copy_state_dict


def server_graph_adj_raw(server_graph):
    if server_graph.phi is not None:
        return build_adj_from_mlp(server_graph.x, server_graph.phi).detach()
    return server_graph.adj.detach()


def train_on_graph(x, y, adj_raw, fed_data, args, cfg, device):
    """Train a GCN on (x, adj_raw, y) and return its state dict."""
    model = make_model(fed_data.num_feats, fed_data.num_classes, args, device)
    adj_norm = normalized_adj(adj_raw.to(device))
    x = x.detach().to(device)
    y = y.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    model.train()
    for _ in range(cfg.eval_train_iters):
        opt.zero_grad()
        logits = model.forward(x, adj_norm)
        loss = F.nll_loss(logits, y)
        loss.backward()
        opt.step()
    return copy_state_dict(model.state_dict())


def weights_from_server_graph(server_graph, fed_data, args, cfg, device):
    adj_raw = server_graph_adj_raw(server_graph)
    return train_on_graph(server_graph.x, server_graph.y, adj_raw,
                          fed_data, args, cfg, device)
