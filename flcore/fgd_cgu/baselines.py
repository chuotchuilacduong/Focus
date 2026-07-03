"""Baselines B0-B7 (README section 10).

Each baseline is a variation of the unlearning step:

    B0  No unlearning                          (server graph from Algorithm 2, S_f kept)
    B1  Delete S_f, run Algorithm 4 only       (no server-graph edit)
    B2  Retain-only server graph condensation  (target = retain barycenter)
    B3  Projection target g_R - kappa g_F       (specific-direction subtraction)
    B4  FOUL target with fixed (uniform) gamma
    B5  FOUL target with learned gamma          (the full method; also runs Algorithm 4)
    B6  Update X~ only                          (learned-gamma FOUL, phi frozen)
    B7  Update X~ + Phi                         (learned-gamma FOUL, phi trained)

All run on independent deep copies of the Algorithm-2 store and server graph.
"""
import copy
import time

import torch

from flcore.fgd_cgu.grad_table import all_client_barycenter
from utils.fgd_gnn_utils import grad_norm
from flcore.fgd_cgu.alg3_unlearn import run_algorithm3
from flcore.fgd_cgu.alg4_refresh import fl_weight_refresh
from utils.fgd_eval_utils import weights_from_server_graph
import utils.fgd_metrics as M


# ------------------------------------------------------------------ target builders
def _retain_only_target(cw, num_classes):
    def builder(grad_table, g_FL, _cw, retain_clients, forget_client):
        return all_client_barycenter(grad_table, cw, retain_clients, num_classes)
    return builder


def _projection_target(cw, num_classes, kappa):
    """g_star = g_R - kappa * g_f (per layer)."""
    def builder(grad_table, g_FL, _cw, retain_clients, forget_client):
        g_R = all_client_barycenter(grad_table, cw, retain_clients, num_classes)
        out = []
        for m, per_ckpt in enumerate(grad_table):
            cur = {}
            for c in g_R[m]:
                base = g_R[m][c]
                if forget_client in per_ckpt and c in per_ckpt[forget_client]:
                    gf = per_ckpt[forget_client][c]
                    cur[c] = tuple(a - kappa * b for a, b in zip(base, gf))
                else:
                    cur[c] = base
            out.append(cur)
        return out
    return builder


def _fixed_gamma_target(cw, num_classes, cfg):
    """FOUL target with uniform gamma over retain clients (no learning)."""
    from flcore.fgd_cgu.alg3_unlearn import build_foul_target
    def builder(grad_table, g_FL, _cw, retain_clients, forget_client):
        retain_present = {c: [u for u in retain_clients if u in cw[c]]
                          for c in range(num_classes)}
        gamma_logits = {c: torch.zeros(len(retain_present[c]))
                        for c in range(num_classes) if len(retain_present[c]) >= 1}
        # build_foul_target uses softmax(logits); zeros -> uniform.
        return build_foul_target(grad_table, g_FL, gamma_logits, retain_present,
                                 forget_client, num_classes, cfg)
    return builder


# ------------------------------------------------------------------ baseline specs
def baseline_specs(cw, num_classes, cfg):
    return {
        "B0": dict(do_unlearn=False, delete_only=False, run_alg4=False),
        "B1": dict(do_unlearn=False, delete_only=True, run_alg4=True),
        "B2": dict(do_unlearn=True, target=_retain_only_target(cw, num_classes),
                   update_phi=True),
        "B3": dict(do_unlearn=True, target=_projection_target(cw, num_classes, cfg.kappa),
                   update_phi=True),
        "B4": dict(do_unlearn=True, target=_fixed_gamma_target(cw, num_classes, cfg),
                   update_phi=True),
        "B5": dict(do_unlearn=True, target=None, update_phi=True, run_alg4=True),
        "B6": dict(do_unlearn=True, target=None, update_phi=False),
        "B7": dict(do_unlearn=True, target=None, update_phi=True),
    }


def run_baseline(name, spec, store, server_graph_alg2, theta_hist, grad_table, cw,
                 fed_data, args, cfg, device, forget_client_id, ref_metrics=None,
                 verbose=False):
    """Run a single baseline; return a metrics dict."""
    store_b = copy.deepcopy(store)
    sg_b = copy.deepcopy(server_graph_alg2)
    retain = [k for k in sorted(store.keys()) if k != forget_client_id]

    t0 = time.perf_counter()
    if spec.get("do_unlearn"):
        run_algorithm3(store_b, sg_b, theta_hist, grad_table, cw, fed_data, args, cfg,
                       device, forget_client_id, update_phi=spec.get("update_phi", True),
                       target_override=spec.get("target"), verbose=verbose)
    elif spec.get("delete_only"):
        if forget_client_id in store_b:
            del store_b[forget_client_id]
    t2f = time.perf_counter() - t0   # time-to-forget (graph-space unlearning op)

    # primary deployed model: GCN trained on the (possibly edited) server graph.
    W_graph = weights_from_server_graph(sg_b, fed_data, args, cfg, device)
    acc = M.evaluate_accuracies(W_graph, fed_data, forget_client_id, args, device)
    mia = M.membership_inference_auc(
        W_graph, fed_data.clients[forget_client_id], fed_data, args, device)

    result = {"baseline": name, **acc, "MIA": mia, "T2F": t2f}

    # cosine alignment of the server graph gradients (only when a graph exists).
    try:
        result.update(M.cos_alignment(sg_b, theta_hist, grad_table, cw, retain,
                                      forget_client_id, fed_data, args, device))
    except Exception as e:  # robustness for degenerate graphs
        result.update({"cos_g_syn_g_R": float("nan"), "cos_g_syn_g_F": float("nan")})
        if verbose:
            print(f"  [{name}] cos_alignment skipped: {e}")

    # optional weight-space refresh (Algorithm 4)
    if spec.get("run_alg4"):
        W_ref = fl_weight_refresh(store_b, fed_data, args, cfg, device,
                                  forget_client_id, verbose=verbose)
        acc_ref = M.evaluate_accuracies(W_ref, fed_data, forget_client_id, args, device)
        result.update({f"refresh_{k}": v for k, v in acc_ref.items()})

    if ref_metrics is not None:
        result.update(M.deltas(ref_metrics, result))
    return result
