"""Part IV -- fresh model training + full Focus (FOCUS-TR v2) orchestration.

``focus_unlearn`` ties Parts I-III together for one deletion request and trains a fresh
global model from scratch on the committed graph.  If the fixed budget cannot host every
retained class (B < |Y_R|), it falls back to reconstructing the deployed graph from the
retained bank alone.
"""
import time

import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import make_model, normalized_adj, copy_state_dict

from .types import DeployedGraph, GroupDistribution, UnlearnInfo
from .stats import compute_group_distribution, multihop_features
from .init_graph import (
    build_deployed_graph, allocate_budget, node_class_cost, balanced_sinkhorn,
    round_assignment, partition_and_init, init_topology,
)
from .directions import build_directions
from .refine import refine_graph


# --------------------------------------------------------------------------------------
# fresh global model (TrainFresh)
# --------------------------------------------------------------------------------------
def _node_weights(labels, priors, device):
    Nc = {int(c): int((labels == c).sum()) for c in torch.unique(labels).tolist()}
    omega = torch.zeros(labels.size(0), device=device)
    for i in range(labels.size(0)):
        c = int(labels[i])
        omega[i] = priors.get(c, 0.0) / max(1, Nc.get(c, 1))
    total = omega.sum()
    return omega / total if total > 0 else omega


def train_fresh_global_model(state: DeployedGraph, priors, num_feats, num_classes,
                             args, cfg, device, seed):
    torch.manual_seed(seed)
    adj_norm = normalized_adj(state.adjacency().detach())
    x = state.x.detach()
    y = state.labels
    omega = _node_weights(y, priors, device)

    model = make_model(num_feats, num_classes, args, device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.fresh_model_lr,
                           weight_decay=cfg.fresh_model_weight_decay)
    for _ in range(cfg.fresh_model_epochs):
        opt.zero_grad()
        logits = model.forward(x, adj_norm)
        per_node = F.nll_loss(logits, y, reduction="none")
        (omega * per_node).sum().backward()
        opt.step()
    return copy_state_dict(model.state_dict())


def _empty_distribution(device) -> GroupDistribution:
    return GroupDistribution(classes=[], mass={}, pi={}, mu={}, var={},
                             R=torch.zeros(0, 0, device=device), class_index={})


# --------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------
def focus_unlearn(deployed: DeployedGraph, bank, forget_clients, num_feats, num_classes,
                  args, cfg, device, seed, retain_eval_fn=None, verbose=True):
    t0 = time.perf_counter()
    forgotten = set(forget_clients)
    R_graphs = [bank[k] for k in sorted(bank) if k not in forgotten]
    F_graphs = [bank[k] for k in sorted(bank) if k in forgotten]

    distR = compute_group_distribution(R_graphs, num_classes, cfg)
    B = deployed.num_nodes

    # ---- budget feasibility (before allocation) -------------------------------------
    if B < len(distR.classes):
        if verbose:
            print(f"[Focus] InfeasibleBudget: B={B} < |Y_R|={len(distR.classes)} "
                  f"-> reconstruct from retained bank")
        S_u = build_deployed_graph(R_graphs, cfg, device)
        W_u = train_fresh_global_model(S_u, distR.pi, num_feats, num_classes, args, cfg,
                                       device, seed + 4242)
        info = UnlearnInfo(path="reconstruction", forgotten=sorted(forgotten),
                           retained_count=len(R_graphs), feasible=False,
                           time=time.perf_counter() - t0)
        return S_u, W_u, info

    distF = compute_group_distribution(F_graphs, num_classes, cfg) if F_graphs \
        else _empty_distribution(device)

    # ---- Part I: distribution-guided init -------------------------------------------
    budgets = allocate_budget(distR, B)
    H_b = multihop_features(deployed.x, deployed.adjacency(), cfg.K)
    D = node_class_cost(H_b, deployed.labels, distR, cfg)
    budgets_vec = torch.tensor([float(budgets[c]) for c in distR.classes], device=device)
    Q = balanced_sinkhorn(D, budgets_vec, cfg)
    assign_col, q_i = round_assignment(Q, budgets_vec)
    X0, Y0, reset_mask, tags = partition_and_init(
        H_b, deployed, assign_col, q_i, distR, distF, cfg, seed + 7, R_graphs=R_graphs)
    M_cand, L0 = init_topology(deployed, X0, Q, distR, reset_mask, cfg)

    if verbose:
        print(f"[Focus] init: budgets={budgets}  keep={tags['keep']} "
              f"transfer={tags['transfer']} reset={tags['reset']} "
              f"forced_reset={tags['forced_reset']}  cand_edges={int(M_cand.sum()//2)}")

    # ---- Part II: conflict-guided target directions ---------------------------------
    targets, probe_states = build_directions(
        R_graphs, F_graphs, distR, distF, num_feats, num_classes, args, cfg, device, seed + 20)

    # ---- Part III: unified refinement -----------------------------------------------
    Xr, Lr, Mr, rmetrics = refine_graph(
        X0, L0, M_cand, Y0, distR, targets, probe_states, num_feats, num_classes,
        args, cfg, device, seed + 40)

    S_u = DeployedGraph(x=Xr, logits=Lr, mask=Mr, labels=Y0, version=deployed.version + 1)
    S_u.check_invariants()

    if verbose:
        print(f"[Focus] refined: edges={rmetrics['n_edges']} "
              f"field={rmetrics['phase2_field']:.4f} dist={rmetrics['phase2_dist']:.4f}")

    # ---- Part IV: fresh model -------------------------------------------------------
    W_u = train_fresh_global_model(S_u, distR.pi, num_feats, num_classes, args, cfg,
                                   device, seed + 4242)

    # ---- acceptance gate: refined graph vs retained-bank reconstruction --------------
    path = "focus"
    gate = None
    if cfg.gate_enabled and retain_eval_fn is not None:
        S_recon = build_deployed_graph(R_graphs, cfg, device)
        S_recon.version = deployed.version + 1
        W_recon = train_fresh_global_model(S_recon, distR.pi, num_feats, num_classes,
                                           args, cfg, device, seed + 4242)
        focus_val = retain_eval_fn(W_u)
        recon_val = retain_eval_fn(W_recon)
        # prefer the refined graph unless the reconstruction is strictly better
        # (NaN scores never win a comparison, so a candidate without validation
        #  signal cannot displace the other)
        use_recon = recon_val == recon_val and not (focus_val == focus_val
                                                    and focus_val >= recon_val)
        gate = {"focus_val": focus_val, "recon_val": recon_val,
                "chosen": "reconstruction" if use_recon else "focus"}
        if verbose:
            print(f"[Focus] gate: focus_val={focus_val:.4f} recon_val={recon_val:.4f} "
                  f"-> {gate['chosen']}")
        if use_recon:
            S_u, W_u = S_recon, W_recon
            path = "focus_gated_reconstruction"

    info = UnlearnInfo(
        path=path, forgotten=sorted(forgotten), retained_count=len(R_graphs),
        feasible=True, n_reset=tags["reset"], n_keep=tags["keep"],
        n_transfer=tags["transfer"], n_forced_reset=tags["forced_reset"],
        class_budget=budgets, refine_metrics=rmetrics, gate=gate,
        time=time.perf_counter() - t0)
    return S_u, W_u, info
