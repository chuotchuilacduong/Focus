"""Algorithm 3 - Graph-FOUL unlearning (README section 6).

When client f requests unlearning we (1) build a FOUL-style target gradient g_star from
the stored teachers, (2) delete S_f, then (3) distill g_star into the server graph
parameters psi = (X~, Phi).

Single-forget-client case: U_F = {f}, so gamma_F is fixed (g_{Gamma_F} = g_f) and only
the retain coefficients Gamma_R (a per-class softmax over retain clients) are learned.
"""
import math
import torch
import torch.nn as nn

from utils.fgd_gnn_utils import flatten_grads, grad_norm, grad_sub
from flcore.fgd_cgu.grad_table import all_client_barycenter
from flcore.fgd_cgu.server_distill import distill_into_server_graph


def _combine_retain(per_ckpt, c, retain_present, gamma):
    """g_{Gamma_R,c}^(m) = sum_u gamma_u g_{u,c}^(m), differentiable in gamma."""
    layers = None
    for w, u in zip(gamma, retain_present):
        g = per_ckpt[u][c]
        if layers is None:
            layers = [w * t for t in g]
        else:
            layers = [acc + w * t for acc, t in zip(layers, g)]
    return tuple(layers)


def learn_gamma(grad_table, g_FL, cw, retain_clients, forget_client, num_classes,
                cfg, device, verbose=False):
    """Learn per-class softmax coefficients over retain clients.

    Returns (logits_by_class, classes_used) where logits_by_class[c] are raw logits over
    ``retain_present_by_class[c]``.
    """
    # which retain clients carry each class (consistent across checkpoints)
    retain_present = {c: [u for u in retain_clients if u in cw[c]] for c in range(num_classes)}
    classes_used = [c for c in range(num_classes) if len(retain_present[c]) >= 1]

    logits = {c: nn.Parameter(torch.zeros(len(retain_present[c]), device=device))
              for c in classes_used}
    opt = torch.optim.Adam([logits[c] for c in classes_used], lr=cfg.lr_gamma)
    kappa = cfg.kappa

    for step in range(cfg.E_gamma):
        opt.zero_grad()
        total = torch.zeros((), device=device)
        for m, per_ckpt in enumerate(grad_table):
            for c in classes_used:
                if c not in g_FL[m]:
                    continue
                gamma = torch.softmax(logits[c], dim=0)
                g_R = _combine_retain(per_ckpt, c, retain_present[c], gamma)
                # forget combination (fixed): g_f if present else zero
                if forget_client in per_ckpt and c in per_ckpt[forget_client]:
                    delta = grad_sub(g_R, per_ckpt[forget_client][c])
                else:
                    delta = g_R
                delta_flat = flatten_grads(delta)
                gfl_flat = flatten_grads(g_FL[m][c]).detach()
                term = torch.dot(delta_flat, gfl_flat) \
                    + math.sqrt(kappa) * gfl_flat.norm() * delta_flat.norm()
                total = total + term
        total.backward()
        opt.step()
        if verbose and step % max(1, cfg.E_gamma // 5) == 0:
            print(f"  [Alg3/gamma] step {step} obj {total.item():.4f}")

    return {c: logits[c].detach() for c in classes_used}, retain_present


def build_foul_target(grad_table, g_FL, gamma_logits, retain_present,
                      forget_client, num_classes, cfg):
    """g_star,c^(m) = g_FL + (kappa ||g_FL|| / (||Delta|| + eps)) Delta."""
    kappa, eps = cfg.kappa, cfg.eps
    g_star = []
    for m, per_ckpt in enumerate(grad_table):
        cur = {}
        for c in g_FL[m]:
            if c not in gamma_logits:
                # no retain coefficients for this class -> keep base barycenter
                cur[c] = g_FL[m][c]
                continue
            gamma = torch.softmax(gamma_logits[c], dim=0)
            g_R = _combine_retain(per_ckpt, c, retain_present[c], gamma)
            if forget_client in per_ckpt and c in per_ckpt[forget_client]:
                delta = grad_sub(g_R, per_ckpt[forget_client][c])
            else:
                delta = g_R
            delta = tuple(t.detach() for t in delta)
            g_fl = g_FL[m][c]
            scale = (kappa * grad_norm(g_fl) / (grad_norm(delta) + eps)).item()
            cur[c] = tuple(a + scale * b for a, b in zip(g_fl, delta))
        g_star.append(cur)
    return g_star


def run_algorithm3(store, server_graph, theta_hist, grad_table, cw, fed_data, args, cfg,
                   device, forget_client_id, update_phi=True, target_override=None,
                   verbose=False):
    """Full Algorithm 3.  Returns (store, server_graph) with S_f deleted.

    ``target_override`` lets baselines inject a different per-(m,c) target (e.g. retain-
    only barycenter for B2, or projection target for B3); when None the learned-gamma
    FOUL target is built (B5 / main method).
    """
    clients = sorted(store.keys())
    retain_clients = [k for k in clients if k != forget_client_id]
    num_classes = fed_data.num_classes

    # Step 1-2: all-client base barycenter (computed before deletion).
    g_FL = all_client_barycenter(grad_table, cw, clients, num_classes)

    if target_override is not None:
        g_star = target_override(grad_table, g_FL, cw, retain_clients, forget_client_id)
    else:
        # Step 2-3: learn gamma and build FOUL target.
        gamma_logits, retain_present = learn_gamma(
            grad_table, g_FL, cw, retain_clients, forget_client_id, num_classes,
            cfg, device, verbose=verbose)
        g_star = build_foul_target(
            grad_table, g_FL, gamma_logits, retain_present, forget_client_id,
            num_classes, cfg)

    # Step 4: delete the forget artifact (after the target is built).
    if forget_client_id in store:
        del store[forget_client_id]

    # Step 5: distill g_star into psi.
    distill_into_server_graph(
        server_graph, g_star, theta_hist, fed_data, args, cfg, device,
        steps=cfg.E_graph_unlearn, lr=cfg.lr_graph_unlearn, update_phi=update_phi,
        verbose=verbose, tag="Alg3/distill")

    # Step 7: drop temporary target.
    del g_star
    return store, server_graph
