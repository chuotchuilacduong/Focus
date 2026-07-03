"""Evaluation for RF-GM-CGU (flow.md section 13).

A fresh broadcast GNN f_w is trained from scratch on the (repaired) server graph and then
scored.  RA / FA / TA are kept as legacy scenario-aware metrics for compatibility.
For full-client forgetting, FA is the forgotten clients' held-out test accuracy, not a
direct measurement on the forgotten training members; the ForgetTrain* metrics below are
the direct target diagnostics.
"""
import torch
import torch.nn.functional as F

from model.fgd_graphs import CondensedGraph
from utils.fgd_gnn_utils import make_model, build_adj_from_mlp, copy_state_dict
from utils.fgd_metrics import _model_from_weights, _dense_norm_adj, _accuracy_on, _auc
from flcore.fgd_cgu.alg1_fl_train import local_train_on_condensed


def train_broadcast(sg, fed_data, args, cfg, device, init_state_dict=None):
    """Stage D: train/repair the broadcast GNN on the condensed graph.

    ``init_state_dict=None`` gives the previous fresh-materialization behavior.
    Passing ``W_orig`` warm-starts from the pre-unlearn model and fine-tunes on S_u.
    """
    with torch.no_grad():
        adj = build_adj_from_mlp(sg.x, sg.phi).detach()
    S = CondensedGraph(x=sg.x.detach(), y=sg.y.detach(), adj=adj, client_id=-1)
    if init_state_dict is None:
        init = copy_state_dict(make_model(fed_data.num_feats, fed_data.num_classes, args, device).state_dict())
    else:
        init = copy_state_dict(init_state_dict)
    return local_train_on_condensed(
        init, S, fed_data.num_feats, fed_data.num_classes, args, device,
        epochs=cfg.broadcast_epochs, lr=cfg.broadcast_lr,
        weight_decay=cfg.broadcast_weight_decay)


@torch.no_grad()
def _global_class_acc(model, fed_data, classes, complement, device):
    adj_norm = _dense_norm_adj(fed_data.global_edge_index, fed_data.global_x.size(0), device)
    logits = model.forward(fed_data.global_x, adj_norm)
    test, y = fed_data.global_test_mask, fed_data.global_y
    in_cls = torch.zeros_like(test)
    for c in classes:
        in_cls |= (y == c)
    sel = test & (~in_cls if complement else in_cls)
    if int(sel.sum()) == 0:
        return float("nan")
    pred = logits[sel].argmax(dim=1)
    return float((pred == y[sel]).float().mean().item())


def _add_metric_aliases(metrics, scenario):
    """Add explicit names while preserving legacy RA/FA/TA keys."""
    out = dict(metrics)
    out.update({
        "RetainEvalAcc": metrics["RA"],
        "ForgetEvalAcc": metrics["FA"],
        "GlobalTestAcc": metrics["TA"],
    })
    if scenario == "full_client":
        out.update({
            "RetainClientTestAcc": metrics["RA"],
            "ForgetClientTestAcc": metrics["FA"],
        })
    elif scenario == "class_forget":
        out.update({
            "RetainClassTestAcc": metrics["RA"],
            "ForgetClassTestAcc": metrics["FA"],
        })
    else:
        out["ForgetTargetAcc"] = metrics["FA"]
    if "FTrainAcc" in metrics:
        out.update({
            "ForgetTrainAcc": metrics["FTrainAcc"],
            "ForgetTrainMaxConf": metrics["FTrainMaxConf"],
            "ForgetTrainTrueConf": metrics["FTrainTrueConf"],
            "ForgetTrainNLL": metrics["FTrainNLL"],
        })
    return out


def evaluate_unlearn(W, fed_data, forget_request, splits, args, device):
    """Return legacy RA/FA/TA plus explicit evaluation names."""
    model = _model_from_weights(W, fed_data.num_feats, fed_data.num_classes, args, device)
    ta = _accuracy_on(model, fed_data.global_x, fed_data.global_y,
                      fed_data.global_edge_index, fed_data.global_test_mask, device)
    scenario = forget_request["scenario"]

    if scenario == "full_client":
        fc = set(forget_request["forget_clients"])
        ra_vals, fa_vals = [], []
        for c in fed_data.clients:
            acc = _accuracy_on(model, c.x, c.y, c.edge_index, c.test_mask, device)
            (fa_vals if c.client_id in fc else ra_vals).append(acc)
        ra = sum(ra_vals) / len(ra_vals) if ra_vals else 0.0
        fa = sum(fa_vals) / len(fa_vals) if fa_vals else float("nan")

    elif scenario == "class_forget":
        fa = _global_class_acc(model, fed_data, forget_request["forget_classes"], False, device)
        ra = _global_class_acc(model, fed_data, forget_request["forget_classes"], True, device)

    else:  # partial_node / partial_edge / subgraph: FA on forgotten nodes, RA on retained test
        correct, total = 0, 0
        for s in splits:
            for c, idx in s.forget_idx_by_class.items():
                if idx.numel() == 0:
                    continue
                logits = model.forward(s.x, s.forget_adj_norm)
                pred = logits[idx].argmax(dim=1)
                correct += int((pred == s.y[idx]).sum()); total += int(idx.numel())
        fa = correct / total if total else float("nan")
        ra_vals = [_accuracy_on(model, c.x, c.y, c.edge_index, c.test_mask, device)
                   for c in fed_data.clients]
        ra = sum(ra_vals) / len(ra_vals) if ra_vals else 0.0

    metrics = {"RA": ra, "FA": fa, "TA": ta,
               **_forgotten_train_stats(model, splits)}
    return _add_metric_aliases(metrics, scenario)


@torch.no_grad()
def _forgotten_train_stats(model, splits):
    """Direct diagnostics on forgotten train nodes, independent of scenario-specific FA."""
    correct, total = 0, 0
    max_conf_sum, true_conf_sum, nll_sum = 0.0, 0.0, 0.0
    for s in splits:
        forget_nodes = [idx for idx in s.forget_idx_by_class.values() if idx.numel() > 0]
        if not forget_nodes:
            continue
        idx = torch.cat(forget_nodes)
        logits = model.forward(s.x, s.forget_adj_norm)
        probs = logits[idx].exp()
        y = s.y[idx]
        pred = probs.argmax(dim=1)
        correct += int((pred == y).sum())
        total += int(idx.numel())
        max_conf_sum += float(probs.max(dim=1).values.sum())
        true_conf_sum += float(probs[torch.arange(idx.numel(), device=idx.device), y].sum())
        nll_sum += float((-logits[idx, y]).sum())
    if total == 0:
        return {
            "FTrainAcc": float("nan"),
            "FTrainMaxConf": float("nan"),
            "FTrainTrueConf": float("nan"),
            "FTrainNLL": float("nan"),
            "ForgetCount": 0,
        }
    return {
        "FTrainAcc": correct / total,
        "FTrainMaxConf": max_conf_sum / total,
        "FTrainTrueConf": true_conf_sum / total,
        "FTrainNLL": nll_sum / total,
        "ForgetCount": total,
    }


def _pair_stats(logp_a, logp_b, y=None):
    if logp_a.numel() == 0:
        return {}
    pa, pb = logp_a.exp(), logp_b.exp()
    sym_kl = 0.5 * (
        F.kl_div(logp_b, pa, reduction="none").sum(dim=1)
        + F.kl_div(logp_a, pb, reduction="none").sum(dim=1)
    )
    out = {
        "PredAgree": float((logp_a.argmax(dim=1) == logp_b.argmax(dim=1)).float().mean()),
        "SymKL": float(sym_kl.mean()),
        "ProbL1": float((pa - pb).abs().sum(dim=1).mean()),
        "ProbL2": float(torch.sqrt(((pa - pb) ** 2).sum(dim=1)).mean()),
        "MaxConfAbsDiff": float((pa.max(dim=1).values - pb.max(dim=1).values).abs().mean()),
        "Count": int(logp_a.size(0)),
    }
    if y is not None:
        row = torch.arange(y.numel(), device=y.device)
        out["TrueConfAbsDiff"] = float((pa[row, y] - pb[row, y]).abs().mean())
    return out


@torch.no_grad()
def compare_model_outputs(W_a, W_b, fed_data, splits, args, device):
    """Pairwise output distances. Lower distance / higher agreement means closer models.

    The forgotten-train slice is the main unlearning counterfactual check: an unlearned
    model should be closer to retrain than no-unlearn on this slice while retaining
    reasonable closeness on global/retain test slices.
    """
    ma = _model_from_weights(W_a, fed_data.num_feats, fed_data.num_classes, args, device)
    mb = _model_from_weights(W_b, fed_data.num_feats, fed_data.num_classes, args, device)
    out = {}

    def add(prefix, logp_a, logp_b, y=None):
        for k, v in _pair_stats(logp_a, logp_b, y).items():
            out[f"{prefix}_{k}"] = v

    # Forgotten training nodes under each client's forget graph/context.
    fa, fb, fy = [], [], []
    for s in splits:
        forget_nodes = [idx for idx in s.forget_idx_by_class.values() if idx.numel() > 0]
        if not forget_nodes:
            continue
        idx = torch.cat(forget_nodes)
        fa.append(ma.forward(s.x, s.forget_adj_norm)[idx])
        fb.append(mb.forward(s.x, s.forget_adj_norm)[idx])
        fy.append(s.y[idx])
    if fa:
        add("FTrain", torch.cat(fa), torch.cat(fb), torch.cat(fy))

    # Retain-client test nodes under local client graphs.
    ra, rb, ry = [], [], []
    for client, s in zip(fed_data.clients, splits):
        if s.has_forget:
            continue
        idx = client.test_mask.nonzero().view(-1)
        if idx.numel() == 0:
            continue
        adj_norm = _dense_norm_adj(client.edge_index, client.x.size(0), device)
        ra.append(ma.forward(client.x, adj_norm)[idx])
        rb.append(mb.forward(client.x, adj_norm)[idx])
        ry.append(client.y[idx])
    if ra:
        add("RetainTest", torch.cat(ra), torch.cat(rb), torch.cat(ry))

    # Global test nodes.
    idx = fed_data.global_test_mask.nonzero().view(-1)
    if idx.numel() > 0:
        adj_norm = _dense_norm_adj(fed_data.global_edge_index, fed_data.global_x.size(0), device)
        add("GlobalTest",
            ma.forward(fed_data.global_x, adj_norm)[idx],
            mb.forward(fed_data.global_x, adj_norm)[idx],
            fed_data.global_y[idx])
    return out


def train_broadcast_traced(sg, fed_data, forget_request, splits, args, cfg, device, n_points):
    """Train the broadcast model from scratch, recording an evaluation trajectory.

    The total ``broadcast_epochs`` are split into ``n_points`` segments; after each segment
    the model is evaluated.  Returns (final_state_dict, trajectory) where trajectory is a
    list of metric dicts of length ``n_points`` (x = 0..n_points-1).  Used for the
    shared-axis "retrain from scratch" curve.
    """
    import torch.nn.functional as F
    from utils.fgd_gnn_utils import (
        make_model, normalized_adj, build_adj_from_mlp, copy_state_dict,
    )
    with torch.no_grad():
        adj_norm = normalized_adj(build_adj_from_mlp(sg.x, sg.phi).detach())
    x, y = sg.x.detach(), sg.y.detach()
    model = make_model(fed_data.num_feats, fed_data.num_classes, args, device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.broadcast_lr,
                           weight_decay=cfg.broadcast_weight_decay)
    total = cfg.broadcast_epochs
    base, rem = divmod(total, n_points)
    traj = []
    for i in range(n_points):
        ep = base + (1 if i < rem else 0)
        model.train()
        for _ in range(ep):
            opt.zero_grad()
            loss = F.nll_loss(model.forward(x, adj_norm), y)
            loss.backward()
            opt.step()
        W = copy_state_dict(model.state_dict())
        acc = evaluate_unlearn(W, fed_data, forget_request, splits, args, device)
        keep = ("FA", "RA", "TA", "RetainEvalAcc", "ForgetEvalAcc",
                "GlobalTestAcc", "FTrainAcc", "FTrainTrueConf", "FTrainNLL",
                "ForgetTrainAcc", "ForgetTrainTrueConf", "ForgetTrainNLL")
        traj.append({"x": i, **{k: acc[k] for k in keep if k in acc}})
    return copy_state_dict(model.state_dict()), traj


@torch.no_grad()
def membership_auc(W, fed_data, splits, args, device):
    """Confidence-attack AUC: members = forgotten train nodes, non-members = test nodes.

    AUC ~0.5 means the model no longer distinguishes forgotten members (good forgetting).
    """
    model = _model_from_weights(W, fed_data.num_feats, fed_data.num_classes, args, device)
    mem, non = [], []
    for client, s in zip(fed_data.clients, splits):
        forget_nodes = [idx for idx in s.forget_idx_by_class.values() if idx.numel() > 0]
        if not forget_nodes:
            continue
        forget_nodes = torch.cat(forget_nodes)
        adj_norm = _dense_norm_adj(client.edge_index, client.x.size(0), device)
        conf = model.forward(client.x, adj_norm).exp().max(dim=1).values
        mem.append(conf[forget_nodes])
        non.append(conf[client.test_mask.nonzero().view(-1)])
    if not mem:
        return 0.5
    scores = torch.cat(mem + non)
    labels = torch.cat([torch.ones(sum(m.numel() for m in mem), device=scores.device),
                        torch.zeros(sum(n.numel() for n in non), device=scores.device)])
    return _auc(scores, labels)
