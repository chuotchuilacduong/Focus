"""Algorithm 0 - Client local graph condensation.

Each client condenses its raw graph G_k into a teacher S_k = (A'_k, X'_k, Y'_k) by
gradient matching against freshly-initialised models (README section 3).

Reuse: ``make_model`` (GCN_kipf), ``make_edge_generator`` (PGE = h_Phi), and the
gradient helpers in ``gnn_utils``.

Adaptation vs README:
* The real-graph class-masked loss is restricted to the client's *train* nodes of class
  c (avoids using held-out test labels when building the teacher); the synthetic loss
  uses all synthetic nodes of class c, exactly as in the README.
* The real adjacency is built as a dense normalised matrix from ``edge_index`` (subgraphs
  here are small), instead of the neighbour sampler used by the original FedGM client.
"""
import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_adj

from model.fgd_graphs import CondensedGraph
from utils.fgd_gnn_utils import (
    make_model, make_edge_generator, build_adj_from_mlp, normalized_adj,
    class_masked_loss, grad_wrt_model, grad_distance, detach_grads,
)


def _dense_norm_adj(edge_index, num_nodes, device):
    adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].to(device)
    adj = ((adj + adj.t()) > 0).float()
    adj.fill_diagonal_(0.0)
    return normalized_adj(adj)


def _init_synthetic_nodes(client, num_classes, nodes_per_class, device):
    """Initialise X_syn from real train-node features, one block per present class."""
    x_list, y_list, class_counts = [], [], {}
    y_train = client.y[client.train_mask]
    for c in range(num_classes):
        # real train nodes of class c
        idx = ((client.y == c) & client.train_mask).nonzero().view(-1)
        if idx.numel() == 0:
            continue
        n_c = min(nodes_per_class, int(idx.numel()))
        n_c = max(n_c, 1)
        sel = idx[torch.randperm(idx.numel(), device=device)[:n_c]]
        x_list.append(client.x[sel].clone())
        y_list.append(torch.full((n_c,), c, dtype=torch.long, device=device))
        class_counts[c] = n_c
    x_syn = torch.cat(x_list, dim=0)
    y_syn = torch.cat(y_list, dim=0)
    return x_syn, y_syn, class_counts


def local_condense_client(client, num_feats, num_classes, args, cfg, device, verbose=False):
    """Return a frozen ``CondensedGraph`` for one client."""
    x_init, y_syn, class_counts = _init_synthetic_nodes(
        client, num_classes, cfg.syn_nodes_per_class, device)
    x_syn = nn.Parameter(x_init.clone())
    phi = make_edge_generator(num_feats, x_syn.size(0), args, device)

    opt = torch.optim.Adam([x_syn] + list(phi.parameters()), lr=cfg.lr_condense)

    real_adj_norm = _dense_norm_adj(client.edge_index, client.x.size(0), device)
    present_classes = list(class_counts.keys())

    for step in range(cfg.E_client_condense):
        model = make_model(num_feats, num_classes, args, device)   # fresh theta ~ P_theta
        model.train()
        adj_syn_norm = normalized_adj(build_adj_from_mlp(x_syn, phi))

        loss_gm = x_syn.new_zeros(())
        for c in present_classes:
            # real gradient (train nodes of class c), detached
            idx = ((client.y == c) & client.train_mask).nonzero().view(-1)
            logits_real = model.forward(client.x, real_adj_norm)
            loss_real = torch.nn.functional.nll_loss(logits_real[idx], client.y[idx])
            g_real = detach_grads(grad_wrt_model(loss_real, model, create_graph=False))

            # synthetic gradient (all syn nodes of class c), keep graph
            loss_syn = class_masked_loss(model, adj_syn_norm, x_syn, y_syn, c)
            g_syn = grad_wrt_model(loss_syn, model, create_graph=True)

            loss_gm = loss_gm + grad_distance(g_syn, g_real)

        opt.zero_grad()
        loss_gm.backward()
        opt.step()

        if verbose and step % max(1, cfg.E_client_condense // 5) == 0:
            print(f"  [client {client.client_id}] condense step {step} loss {loss_gm.item():.4f}")

    with torch.no_grad():
        adj_final = build_adj_from_mlp(x_syn, phi).detach()
    return CondensedGraph(
        x=x_syn.detach(), y=y_syn.detach(), adj=adj_final,
        client_id=client.client_id, class_counts=class_counts,
    )


def run_algorithm0(fed_data, args, cfg, device, verbose=False) -> dict:
    """Condense every client. Returns {client_id: CondensedGraph} (the server store)."""
    store = {}
    for client in fed_data.clients:
        if verbose:
            print(f"[Alg0] condensing client {client.client_id} "
                  f"(train nodes={client.num_train})")
        store[client.client_id] = local_condense_client(
            client, fed_data.num_feats, fed_data.num_classes, args, cfg, device, verbose)
    return store
