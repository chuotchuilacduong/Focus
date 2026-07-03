"""Calibration of a materialized candidate (spec section 18).

Three gates, identical acceptance semantics on common anchor probes and a fresh
stage-specific probe subset:

* field    -- per-class held-out field error E_c, global E_global = sum_c pi_c E_c, plus a
              worst-class ratio max_c E_c / tau_c;
* rollout  -- blockwise distance between an H-step retained rollout and an H-step synthetic
              rollout from an identical initial model + optimizer;
* structural -- symmetry, zero diagonal, finiteness, degree cap, isolated-node fraction.

A failed candidate never changes persistent state (handled by the orchestrator).
"""
import torch

from utils.fgd_gnn_utils import make_model, normalized_adj
from .probes import (
    model_from_state, aggregate_retained_field,
    optimizer_step_from_external_gradients, _make_probe_optimizer, detach_list,
)
from .field import synthetic_class_gradient
from .distance import d_tau, block_vector
from .materialize import degree_stats
from .types import CalibrationResult


def _candidate_adj_norm(candidate):
    A = candidate.mask.float() * torch.sigmoid(candidate.logits)
    return normalized_adj(A)


# --------------------------------------------------------------------------------------
# 18.1 field calibration
# --------------------------------------------------------------------------------------
def field_calibration(candidate, probes, stats, blocks, tau, num_feats, num_classes,
                      args, cfg, device):
    adj_norm = _candidate_adj_norm(candidate)
    x = candidate.x
    E_c = {}
    for c in stats.retained_classes:
        errs = []
        for ckpt in probes:
            if c not in ckpt.class_gradients:
                continue
            model = model_from_state(ckpt.model_state, num_feats, num_classes, args, device)
            model.eval()
            g_S = synthetic_class_gradient(model, x, adj_norm, candidate_labels(candidate),
                                           c, create_graph=False)
            if g_S is None:
                continue
            errs.append(float(d_tau(g_S, ckpt.class_gradients[c], blocks, tau, cfg).item()))
        if errs:
            E_c[c] = sum(errs) / len(errs)
    E_global = sum(stats.retained_class_priors[c] * E_c[c]
                   for c in E_c) if E_c else float("nan")
    return E_global, E_c


def candidate_labels(candidate):
    # labels are carried by the persistent graph; the candidate stores x/logits/mask only,
    # so the orchestrator attaches labels onto the candidate object before calibration.
    return candidate._labels


# --------------------------------------------------------------------------------------
# 18.2 rollout calibration
# --------------------------------------------------------------------------------------
def _synthetic_total_field(model, candidate, stats):
    adj_norm = _candidate_adj_norm(candidate)
    labels = candidate._labels
    grads, weights = [], []
    for c in stats.retained_classes:
        g = synthetic_class_gradient(model, candidate.x, adj_norm, labels, c,
                                     create_graph=False)
        if g is not None:
            grads.append(detach_list(g))
            weights.append(stats.retained_class_priors[c])
    if not grads:
        return None
    out = None
    for g, w in zip(grads, weights):
        out = [w * t for t in g] if out is None else [a + w * t for a, t in zip(out, g)]
    return out


def rollout_calibration(candidate, retained_clients, stats, blocks, num_feats, num_classes,
                        args, cfg, device, n_rollouts, seed_base):
    horizon = cfg.train_horizon
    tau_roll_sq = max(cfg.grad_scale_min ** 2, 1e-12)
    errs = []
    for r in range(n_rollouts):
        torch.manual_seed(seed_base + r)
        model_R = make_model(num_feats, num_classes, args, device)
        psi0 = [p.detach().clone() for p in model_R.parameters()]
        model_U = make_model(num_feats, num_classes, args, device)
        model_U.load_state_dict({k: v.detach().clone() for k, v in model_R.state_dict().items()})
        model_R.train()
        model_U.train()
        opt_R = _make_probe_optimizer(model_R, cfg)
        opt_U = _make_probe_optimizer(model_U, cfg)
        for _ in range(horizon):
            _, gR = aggregate_retained_field(model_R, retained_clients, stats)
            optimizer_step_from_external_gradients(model_R, opt_R, gR, cfg)
            gU = _synthetic_total_field(model_U, candidate, stats)
            if gU is None:
                break
            optimizer_step_from_external_gradients(model_U, opt_U, gU, cfg)

        psiR = [p.detach() for p in model_R.parameters()]
        psiU = [p.detach() for p in model_U.parameters()]
        block_err = []
        for block_idx in blocks:
            vR = block_vector(psiR, block_idx)
            vU = block_vector(psiU, block_idx)
            v0 = block_vector(psi0, block_idx)
            num = ((vU - vR) ** 2).sum().item()
            den = max(((vR - v0) ** 2).sum().item(), tau_roll_sq)
            block_err.append(num / den)
        errs.append(sum(block_err) / len(block_err))
    return sum(errs) / len(errs) if errs else float("nan")


# --------------------------------------------------------------------------------------
# 18.3 structural calibration
# --------------------------------------------------------------------------------------
def structural_calibration(candidate, cfg):
    mask = candidate.mask
    reasons = []
    ok = True
    if not torch.equal(mask, mask.t()):
        ok = False; reasons.append("support not symmetric")
    if torch.any(torch.diag(mask)):
        ok = False; reasons.append("nonzero diagonal")
    if not torch.isfinite(candidate.logits[mask]).all():
        ok = False; reasons.append("non-finite on-support logits")
    stats = degree_stats(mask)
    if stats["max_degree"] > cfg.max_degree:
        ok = False; reasons.append(f"max_degree {stats['max_degree']} > {cfg.max_degree}")
    if stats["isolated_fraction"] > cfg.max_isolated_fraction:
        ok = False
        reasons.append(f"isolated_fraction {stats['isolated_fraction']:.3f} "
                       f"> {cfg.max_isolated_fraction}")
    return ok, stats, reasons


# --------------------------------------------------------------------------------------
# combined acceptance
# --------------------------------------------------------------------------------------
def _field_gate_ok(E_global, E_c, cfg):
    if E_global != E_global:    # nan
        return False
    if E_global > cfg.global_field_threshold:
        return False
    for c, e in E_c.items():
        tau_c = cfg.class_field_thresholds.get(c, cfg.default_class_field_threshold)
        if e / (tau_c + 1e-12) > 1.0:
            return False
    return True


def calibrate_candidate(candidate, labels, anchor_probes, fresh_probes, retained_clients,
                        stats, blocks, tau, num_feats, num_classes, args, cfg, device,
                        seed_base):
    candidate._labels = labels

    a_global, a_class = field_calibration(candidate, anchor_probes, stats, blocks, tau,
                                          num_feats, num_classes, args, cfg, device)
    f_global, f_class = field_calibration(candidate, fresh_probes, stats, blocks, tau,
                                          num_feats, num_classes, args, cfg, device)

    a_roll = rollout_calibration(candidate, retained_clients, stats, blocks, num_feats,
                                 num_classes, args, cfg, device,
                                 cfg.num_anchor_cal_trajectories, seed_base)
    f_roll = rollout_calibration(candidate, retained_clients, stats, blocks, num_feats,
                                 num_classes, args, cfg, device,
                                 cfg.num_fresh_cal_trajectories_per_stage, seed_base + 777)

    struct_ok, struct_stats, reasons = structural_calibration(candidate, cfg)

    fresh_field_ok = _field_gate_ok(f_global, f_class, cfg)
    fresh_roll_ok = (f_roll == f_roll) and f_roll <= cfg.rollout_threshold
    anchor_field_ok = _field_gate_ok(a_global, a_class, cfg)
    anchor_roll_ok = (a_roll == a_roll) and a_roll <= cfg.rollout_threshold

    passed = struct_ok and fresh_field_ok and fresh_roll_ok
    if cfg.anchor_required:
        passed = passed and anchor_field_ok and anchor_roll_ok

    if not struct_ok:
        reasons.append("structural gate failed")
    if not fresh_field_ok:
        reasons.append(f"fresh field gate failed (E_global={f_global:.3f})")
    if not fresh_roll_ok:
        reasons.append(f"fresh rollout gate failed (E_roll={f_roll:.3f})")
    if cfg.anchor_required and not anchor_field_ok:
        reasons.append(f"anchor field gate failed (E_global={a_global:.3f})")
    if cfg.anchor_required and not anchor_roll_ok:
        reasons.append(f"anchor rollout gate failed (E_roll={a_roll:.3f})")

    return CalibrationResult(
        passed=passed,
        anchor_global_field=a_global,
        fresh_global_field=f_global,
        anchor_class_field=a_class,
        fresh_class_field=f_class,
        anchor_rollout=a_roll,
        fresh_rollout=f_roll,
        isolated_fraction=struct_stats["isolated_fraction"],
        max_degree=struct_stats["max_degree"],
        mean_degree=struct_stats["mean_degree"],
        reasons=reasons,
    )
