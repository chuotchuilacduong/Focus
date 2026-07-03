"""FOCUS-TR request orchestrator (spec section 23).

Given the persistent graph and a forgotten-client set, run the exact class-support gate, the
Gamma1..Gamma4 capacity ladder (each: soft optimize -> save soft checkpoint -> materialize
-> fixed-support refine -> calibrate, with full rollback on failure), and either commit the
first passing candidate or fall back to retained reconstruction.  A fresh global model is
then trained from scratch and the sequential drift state is updated (rebasing if needed).
"""
import time

import torch

from utils.fgd_gnn_utils import make_model
from .class_stats import compute_retained_class_statistics
from .probes import (
    build_retained_clients, collect_retained_trajectories, param_blocks,
)
from .distance import estimate_block_thresholds
from .field import build_probe_models, FieldContext
from .sampling import build_field_sampler
from .support import build_candidate_support, build_expanded_support
from .stages import (
    init_feature_only, transition_to_stage2, transition_to_stage3, transition_to_stage4,
    optimize_soft_stage, restore_soft_checkpoint,
)
from .refine import feature_only_refine, fixed_support_refine
from .materialize import materialize_degree_capped
from .calibration import calibrate_candidate
from .fresh_model import train_fresh_global_model
from .reconstruct import run_reconstruction
from .sequential import make_reference, compute_drift, needs_rebase
from .types import PersistentGraphState


def _commit(persistent, candidate):
    new = PersistentGraphState(
        x=candidate.x.detach().clone(),
        logits=candidate.logits.detach().clone(),
        mask=candidate.mask.detach().clone(),
        labels=persistent.labels.detach().clone(),
        version=persistent.version + 1,
    )
    new.check_invariants()
    return new


def _finalize(new_state, stats, retained_data, rebase_reference, num_feats, num_classes,
              args, cfg, device, seed, info):
    """Train the fresh model, update sequential drift state (rebasing if required)."""
    rebased = False
    if rebase_reference is None:
        rebase_reference = make_reference(new_state)
    if info.get("path") == "fast":
        rebase_reference.accepted_fast_requests += 1
        drift = compute_drift(new_state, rebase_reference)
        do_rebase, reason = needs_rebase(rebase_reference, drift, cfg)
        info["drift"] = drift
        if do_rebase:
            new_state = run_reconstruction(retained_data, num_feats, num_classes, args, cfg,
                                           device, seed + 9000)
            rebase_reference = make_reference(new_state)
            info["rebase_reason"] = reason
            rebased = True
    fresh_W = train_fresh_global_model(new_state, stats, num_feats, num_classes, args, cfg,
                                       device, seed + 4242)
    info["rebased"] = rebased
    return new_state, fresh_W, rebase_reference, info


def focus_tr_unlearn(persistent, forgotten_client_ids, all_client_data, num_feats,
                     num_classes, args, cfg, device, rebase_reference, seed, verbose=True):
    t0 = time.perf_counter()
    forgotten = set(forgotten_client_ids)
    retained_data = [c for c in all_client_data if c.client_id not in forgotten]

    retained = build_retained_clients(retained_data, num_classes, device)
    stats = compute_retained_class_statistics(retained, persistent.labels, num_classes)

    log = {"forgotten": sorted(forgotten), "retained_count": len(retained_data),
           "gate_passes": stats.gate_passes, "stage_logs": []}

    # ---- exact class-support gate (spec 5) ------------------------------------------
    if not stats.gate_passes:
        if verbose:
            print(f"[FOCUS-TR] class-support gate FAILED "
                  f"(C_R={sorted(stats.retained_classes)} != C_b={sorted(stats.synthetic_classes)})"
                  f" -> reconstruction")
        new_state = run_reconstruction(retained_data, num_feats, num_classes, args, cfg,
                                       device, seed + 1000, verbose=verbose)
        info = {"path": "reconstruction", "reason": "scope_gate_fail",
                "accepted_stage": None, "log": log, "time": time.perf_counter() - t0}
        return _finalize(new_state, stats, retained_data, rebase_reference, num_feats,
                         num_classes, args, cfg, device, seed, info)

    # ---- retained probe splits (disjoint seeds) -------------------------------------
    train_probes = collect_retained_trajectories(
        retained, stats, num_feats, num_classes, args, cfg, device,
        cfg.num_train_trajectories, cfg.train_horizon, seed + 10)
    anchor_probes = collect_retained_trajectories(
        retained, stats, num_feats, num_classes, args, cfg, device,
        cfg.num_anchor_cal_trajectories, cfg.train_horizon, seed + 20)
    fresh_probes = {
        s: collect_retained_trajectories(
            retained, stats, num_feats, num_classes, args, cfg, device,
            cfg.num_fresh_cal_trajectories_per_stage, cfg.train_horizon, seed + 30 + s)
        for s in range(4)
    }

    blocks = param_blocks(make_model(num_feats, num_classes, args, device))
    tau = estimate_block_thresholds(train_probes, blocks, cfg)
    probe_models = build_probe_models(train_probes, num_feats, num_classes, args, device)
    sampler = build_field_sampler(train_probes, stats, cfg)
    ctx = FieldContext(probe_models, train_probes, sampler, blocks, tau, persistent.labels, cfg)

    c0 = build_candidate_support(persistent.mask, persistent.x, cfg.sim_candidates_c0,
                                 cfg.random_candidates_c0, seed + 100)

    runtime = None
    stage1_features = None
    latest_c0_features = None

    for s in range(4):
        if s == 0:
            runtime = init_feature_only(persistent, cfg, device)
        elif s == 1:
            runtime = transition_to_stage2(persistent, runtime, c0, cfg, device)
        elif s == 2:
            runtime = transition_to_stage3(persistent, runtime, c0, cfg, device)
        else:
            c1 = build_expanded_support(persistent.mask, c0, stage1_features,
                                        latest_c0_features, cfg.sim_candidates_c1,
                                        cfg.random_candidates_c1, seed + 200)
            runtime = transition_to_stage4(persistent, runtime, c0, c1, cfg, device)

        soft_ckpt = optimize_soft_stage(persistent, runtime, ctx, cfg)

        if s == 0:
            stage1_features = runtime.soft_features_detached()
        if s in (1, 2):
            latest_c0_features = runtime.soft_features_detached()

        if s == 0:
            candidate = feature_only_refine(persistent, runtime, ctx, cfg)
        else:
            soft_logits = runtime.soft_logits().detach()
            mask, edges = materialize_degree_capped(
                soft_logits, runtime.candidate_mask, persistent.mask,
                cfg.p_min, cfg.max_degree, cfg.tie_tolerance)
            candidate = fixed_support_refine(persistent, runtime, mask, edges, ctx, cfg)

        calib = calibrate_candidate(
            candidate, persistent.labels, anchor_probes, fresh_probes[s], retained, stats,
            blocks, tau, num_feats, num_classes, args, cfg, device, seed + 500 + s)

        stage_log = {
            "stage": s + 1,
            "soft_field": soft_ckpt.soft_metrics.get("soft_field"),
            "refine_field": candidate.refinement_metrics.get("field"),
            "anchor_global_field": calib.anchor_global_field,
            "fresh_global_field": calib.fresh_global_field,
            "worst_class_field": (max(calib.fresh_class_field.values())
                                  if calib.fresh_class_field else float("nan")),
            "fresh_rollout": calib.fresh_rollout,
            "anchor_rollout": calib.anchor_rollout,
            "n_edges": int(candidate.selected_edges.size(0)),
            "isolated_fraction": calib.isolated_fraction,
            "max_degree": calib.max_degree,
            "mean_degree": calib.mean_degree,
            "passed": calib.passed,
            "reasons": calib.reasons,
        }
        log["stage_logs"].append(stage_log)
        if verbose:
            print(f"[FOCUS-TR] stage {s + 1}: soft_field={stage_log['soft_field']} "
                  f"fresh_global={calib.fresh_global_field:.3f} "
                  f"rollout={calib.fresh_rollout:.3f} edges={stage_log['n_edges']} "
                  f"-> {'PASS' if calib.passed else 'fail'}")

        if calib.passed:
            new_state = _commit(persistent, candidate)
            info = {"path": "fast", "accepted_stage": s + 1, "log": log,
                    "time": time.perf_counter() - t0}
            return _finalize(new_state, stats, retained_data, rebase_reference, num_feats,
                             num_classes, args, cfg, device, seed, info)

        runtime = restore_soft_checkpoint(runtime, soft_ckpt)

    # ---- all fast-path stages failed -> reconstruction ------------------------------
    if verbose:
        print("[FOCUS-TR] all stages failed calibration -> reconstruction")
    new_state = run_reconstruction(retained_data, num_feats, num_classes, args, cfg, device,
                                   seed + 2000, verbose=verbose)
    info = {"path": "reconstruction", "reason": "all_stages_failed",
            "accepted_stage": None, "log": log, "time": time.perf_counter() - t0}
    return _finalize(new_state, stats, retained_data, rebase_reference, num_feats,
                     num_classes, args, cfg, device, seed, info)
