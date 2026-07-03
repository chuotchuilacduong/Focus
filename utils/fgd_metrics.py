"""Evaluation metrics for FGD-CGU (README section 11).

``FA`` is kept as a legacy held-out forget-client test accuracy for compatibility.
For client unlearning, do not minimize that number directly: it does not measure the
forgotten training members.  The direct diagnostics are the ``FTrain*`` metrics and MIA.
T2F / communication / computation costs are measured by the orchestrator and merged into
the report there.
"""
import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import (
    make_model, normalized_adj, build_adj_from_mlp, class_masked_loss,
    grad_wrt_model, flatten_grads,
)
from torch_geometric.utils import to_dense_adj


def _model_from_weights(W, num_feats, num_classes, args, device):
    model = make_model(num_feats, num_classes, args, device)
    model.load_state_dict(W)
    model.eval()
    return model


def _dense_norm_adj(edge_index, num_nodes, device):
    adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].to(device)
    adj = ((adj + adj.t()) > 0).float()
    adj.fill_diagonal_(0.0)
    return normalized_adj(adj)


@torch.no_grad()
def _accuracy_on(model, x, y, edge_index, mask, device):
    if int(mask.sum()) == 0:
        return float("nan")
    adj_norm = _dense_norm_adj(edge_index, x.size(0), device)
    logits = model.forward(x, adj_norm)
    pred = logits[mask].argmax(dim=1)
    return float((pred == y[mask]).float().mean().item())


@torch.no_grad()
def _classification_stats_on(model, x, y, edge_index, mask, device):
    """Accuracy/confidence/NLL on one explicit node mask."""
    count = int(mask.sum())
    if count == 0:
        return {
            "Acc": float("nan"),
            "MaxConf": float("nan"),
            "TrueConf": float("nan"),
            "NLL": float("nan"),
            "Count": 0,
        }
    adj_norm = _dense_norm_adj(edge_index, x.size(0), device)
    logits = model.forward(x, adj_norm)
    idx = mask.nonzero().view(-1)
    probs = logits[idx].exp()
    labels = y[idx]
    row = torch.arange(idx.numel(), device=device)
    pred = probs.argmax(dim=1)
    return {
        "Acc": float((pred == labels).float().mean().item()),
        "MaxConf": float(probs.max(dim=1).values.mean().item()),
        "TrueConf": float(probs[row, labels].mean().item()),
        "NLL": float((-logits[idx, labels]).mean().item()),
        "Count": count,
    }


def evaluate_accuracies(W, fed_data, forget_client_id, args, device):
    """Return scenario-aware accuracies plus explicit forgotten-member diagnostics.

    Legacy keys:
      RA = retain-client held-out test accuracy.
      FA = forget-client held-out test accuracy, not a direct forgetting score.
      TA = global held-out test accuracy.
    """
    model = _model_from_weights(W, fed_data.num_feats, fed_data.num_classes, args, device)
    ra_vals, fa, forget_client = [], None, None
    for c in fed_data.clients:
        acc = _accuracy_on(model, c.x, c.y, c.edge_index, c.test_mask, device)
        if c.client_id == forget_client_id:
            forget_client = c
            fa = acc
        else:
            ra_vals.append(acc)
    ta = _accuracy_on(model, fed_data.global_x, fed_data.global_y,
                      fed_data.global_edge_index, fed_data.global_test_mask, device)
    ra = sum(ra_vals) / len(ra_vals) if ra_vals else 0.0
    fa = fa if fa is not None else float("nan")
    out = {
        "RA": ra,
        "FA": fa,
        "TA": ta,
        "RetainEvalAcc": ra,
        "ForgetEvalAcc": fa,
        "GlobalTestAcc": ta,
        "RetainClientTestAcc": ra,
        "ForgetClientTestAcc": fa,
    }
    if forget_client is not None:
        stats = _classification_stats_on(
            model, forget_client.x, forget_client.y, forget_client.edge_index,
            forget_client.train_mask, device)
        out.update({
            "FTrainAcc": stats["Acc"],
            "FTrainMaxConf": stats["MaxConf"],
            "FTrainTrueConf": stats["TrueConf"],
            "FTrainNLL": stats["NLL"],
            "ForgetCount": stats["Count"],
            "ForgetTrainAcc": stats["Acc"],
            "ForgetTrainMaxConf": stats["MaxConf"],
            "ForgetTrainTrueConf": stats["TrueConf"],
            "ForgetTrainNLL": stats["NLL"],
        })
    return out


def _auc(scores, labels):
    """ROC-AUC via rank statistic (labels in {0,1}). 0.5 == no separability."""
    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float, device=scores.device)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc.item())


@torch.no_grad()
def membership_inference_auc(W, client, fed_data, args, device):
    """Confidence-based MIA on one client: members = train nodes, non-members = test nodes.

    Attack score = model confidence (max softmax prob).  Returns AUC; ~0.5 means the model
    no longer distinguishes the forget client's members (good forgetting).
    """
    model = _model_from_weights(W, fed_data.num_feats, fed_data.num_classes, args, device)
    adj_norm = _dense_norm_adj(client.edge_index, client.x.size(0), device)
    logits = model.forward(client.x, adj_norm)
    conf = logits.exp().max(dim=1).values  # max prob
    train_idx = client.train_mask.nonzero().view(-1)
    test_idx = client.test_mask.nonzero().view(-1)
    if train_idx.numel() == 0 or test_idx.numel() == 0:
        return 0.5
    scores = torch.cat([conf[train_idx], conf[test_idx]])
    labels = torch.cat([torch.ones(len(train_idx), device=device),
                        torch.zeros(len(test_idx), device=device)])
    return _auc(scores, labels)


def cos_alignment(server_graph, theta_hist, grad_table, cw, retain_clients,
                  forget_client, fed_data, args, device):
    """cos(g_syn, g_R) and cos(g_syn, g_F) averaged over classes at the last checkpoint.

    g_syn is the server graph's class-masked synthetic gradient; g_R the retain
    barycenter; g_F the forget client's gradient.
    """
    from flcore.fgd_cgu.grad_table import all_client_barycenter
    num_classes = fed_data.num_classes
    m = len(theta_hist) - 1
    g_R = all_client_barycenter(grad_table, cw, retain_clients, num_classes)[m]
    model = make_model(fed_data.num_feats, num_classes, args, device)
    model.load_state_dict(theta_hist[m])
    model.train()
    if server_graph.phi is not None:
        adj_norm = normalized_adj(build_adj_from_mlp(server_graph.x, server_graph.phi))
    else:
        adj_norm = normalized_adj(server_graph.adj)

    cos_R, cos_F, n_R, n_F = 0.0, 0.0, 0, 0
    per_ckpt = grad_table[m]
    for c in range(num_classes):
        loss_sc = class_masked_loss(model, adj_norm, server_graph.x, server_graph.y, c)
        if loss_sc is None:
            continue
        g_syn = flatten_grads(grad_wrt_model(loss_sc, model, create_graph=False)).detach()
        if c in g_R:
            gr = flatten_grads(g_R[c])
            cos_R += float(F.cosine_similarity(g_syn, gr, dim=0, eps=1e-12)); n_R += 1
        if forget_client in per_ckpt and c in per_ckpt[forget_client]:
            gf = flatten_grads(per_ckpt[forget_client][c])
            cos_F += float(F.cosine_similarity(g_syn, gf, dim=0, eps=1e-12)); n_F += 1
    return {
        "cos_g_syn_g_R": cos_R / n_R if n_R else 0.0,
        "cos_g_syn_g_F": cos_F / n_F if n_F else 0.0,
    }


def deltas(before, after):
    """Signed deltas relative to a reference (e.g. no-unlearning B0)."""
    out = {}
    for key in ("RA", "FA", "TA", "MIA", "FTrainAcc", "FTrainMaxConf",
                "FTrainTrueConf", "FTrainNLL"):
        if key in before and key in after:
            out[f"Delta_{key}"] = after[key] - before[key]
    # Backward-compatible aliases used by older tables/scripts.
    if "Delta_RA" in out:
        out["Delta_R"] = out["Delta_RA"]
    if "Delta_FA" in out:
        out["Delta_F"] = out["Delta_FA"]
    return out
