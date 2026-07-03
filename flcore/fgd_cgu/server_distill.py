"""Server-graph initialisation and gradient-distillation core.

Shared by Algorithm 2 (target = all-client barycenter g_FL) and Algorithm 3 step 5
(target = FOUL target g_star).  Both minimise, over psi = (X~, Phi):

    sum_{m,c} D( g~_c^(m)(psi), target_c^(m) )

where g~_c^(m)(psi) is the class-masked synthetic gradient of the server graph at
checkpoint theta^(m), and D is the cosine ``grad_distance``.
"""
import random
import torch
import torch.nn as nn

from model.fgd_graphs import ServerGraph
from utils.fgd_gnn_utils import (
    make_model, make_edge_generator, build_adj_from_mlp, normalized_adj,
    class_masked_loss, grad_wrt_model, grad_distance,
)


def init_server_graph(store, fed_data, args, cfg, device):
    """Initialise S~ = (X~, Y~, Phi): nodes_per_class per class, features = class mean
    of pooled teacher features."""
    num_classes = fed_data.num_classes
    # pool teacher features by class
    pooled = {c: [] for c in range(num_classes)}
    for S_k in store.values():
        for c in range(num_classes):
            idx = (S_k.y == c).nonzero().view(-1)
            if idx.numel() > 0:
                pooled[c].append(S_k.x[idx])

    x_list, y_list = [], []
    for c in range(num_classes):
        if not pooled[c]:
            continue
        feats = torch.cat(pooled[c], dim=0)
        mean = feats.mean(dim=0, keepdim=True)
        n_c = cfg.server_nodes_per_class
        # initialise around the class mean with small jitter
        block = mean.repeat(n_c, 1) + 0.01 * torch.randn(n_c, feats.size(1), device=device)
        x_list.append(block)
        y_list.append(torch.full((n_c,), c, dtype=torch.long, device=device))

    x_tilde = nn.Parameter(torch.cat(x_list, dim=0))
    y_tilde = torch.cat(y_list, dim=0)
    phi = make_edge_generator(fed_data.num_feats, x_tilde.size(0), args, device)
    return ServerGraph(x=x_tilde, y=y_tilde, phi=phi)


def _server_adj_norm(server_graph: ServerGraph):
    if server_graph.phi is not None:
        return normalized_adj(build_adj_from_mlp(server_graph.x, server_graph.phi))
    return normalized_adj(server_graph.adj)


def distill_into_server_graph(server_graph, targets, theta_hist, fed_data, args, cfg,
                              device, steps, lr, update_phi=True, verbose=False,
                              tag="distill"):
    """Optimise psi so the server-graph gradients match ``targets[m][c]``.

    ``targets`` is a list (indexed by checkpoint m) of dicts {c: detached grad tuple}.
    Returns the (in-place updated) server_graph.
    """
    num_classes = fed_data.num_classes
    params = server_graph.parameters(include_phi=update_phi)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)

    n_ckpt = len(theta_hist)
    M_batch = min(cfg.M_batch, n_ckpt)

    for step in range(steps):
        sampled = random.sample(range(n_ckpt), M_batch)
        adj_norm = _server_adj_norm(server_graph)
        loss = server_graph.x.new_zeros(())
        n_terms = 0
        for m in sampled:
            # a fresh model per checkpoint: load_state_dict copies in place, so reusing
            # one model would mutate tensors that earlier accumulated terms still need
            # for backward (in-place-version error).
            model = make_model(fed_data.num_feats, num_classes, args, device)
            model.load_state_dict(theta_hist[m])
            model.train()
            for c in range(num_classes):
                tgt = targets[m].get(c)
                if tgt is None:
                    continue
                loss_sc = class_masked_loss(model, adj_norm, server_graph.x, server_graph.y, c)
                if loss_sc is None:
                    continue
                g_syn = grad_wrt_model(loss_sc, model, create_graph=True)
                loss = loss + grad_distance(g_syn, tgt)
                n_terms += 1
        if n_terms == 0:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose and step % max(1, steps // 5) == 0:
            print(f"  [{tag}] step {step} loss {loss.item():.4f} ({n_terms} terms)")

    return server_graph


def run_algorithm2(store, theta_hist, grad_table, cw, fed_data, args, cfg, device,
                   verbose=False):
    """Algorithm 2: build server graph and distill the all-client barycenter into it."""
    from flcore.fgd_cgu.grad_table import all_client_barycenter
    clients = sorted(store.keys())
    g_FL = all_client_barycenter(grad_table, cw, clients, fed_data.num_classes)
    server_graph = init_server_graph(store, fed_data, args, cfg, device)
    distill_into_server_graph(
        server_graph, g_FL, theta_hist, fed_data, args, cfg, device,
        steps=cfg.E_server_graph, lr=cfg.lr_server_graph, update_phi=True,
        verbose=verbose, tag="Alg2")
    return server_graph, g_FL
