"""RF-GM-CGU end-to-end orchestration (flow.md section 11 stages A-D + section 16 report).

    Stage A  FedGM-style training      -> teachers S_k, server graph S_g, broadcast f_w
    Stage B  forget request            -> per-client retain/forget split
    Stage C  retain-forget graph repair-> unlearned server graph S_u
    Stage D  broadcast regeneration    -> fresh f_w_new on S_u, then evaluate
    (+)      retrain oracle reference   -> rerun Stage A on retained data only
"""
import copy
import math
import time
from contextlib import contextmanager
from collections import Counter

import torch

from flcore.fgd_cgu.data_prep import load_federated_data
from flcore.fgd_cgu.alg0_condense import run_algorithm0
from utils.fgd_gnn_utils import make_model

from flcore.rfgm_cgu.data_split import (
    build_forget_request, split_all_clients,
)
from flcore.rfgm_cgu.server_graph import build_server_graph, init_unlearned_graph
from flcore.rfgm_cgu.unlearn import train_server_graph, retain_forget_repair
from flcore.rfgm_cgu.evaluate import (
    train_broadcast, train_broadcast_traced, evaluate_unlearn, membership_auc,
    compare_model_outputs,
)
from flcore.rfgm_cgu.config import config_to_dict


@contextmanager
def _torch_seed(seed):
    """Run a block with an isolated torch RNG seed, then restore the caller RNG state."""
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _num_weight_params(fed_data, args, device):
    return sum(p.numel() for p in make_model(fed_data.num_feats, fed_data.num_classes,
                                             args, device).parameters())


def _no_forget_request():
    return {"scenario": "full_client", "forget_clients": [], "forget_classes": [],
            "forget_nodes_by_client": {}, "forget_subgraph": {}, "l_hop_context": 2}


def _retain_only_fed_data(fed_data, forget_request, device):
    """Shallow copy of fed_data with forgotten training signal removed (retrain oracle)."""
    scenario = forget_request["scenario"]
    new = copy.copy(fed_data)
    clients = []
    for c in fed_data.clients:
        if scenario == "full_client" and c.client_id in forget_request["forget_clients"]:
            continue  # forgotten client does not participate in retraining
        c2 = copy.copy(c)
        if scenario == "class_forget":
            affected = forget_request["forget_clients"] or None
            if affected is None or c.client_id in affected:
                tm = c.train_mask.clone()
                for cf in forget_request["forget_classes"]:
                    tm &= (c.y != cf)
                c2.train_mask = tm
        elif scenario in ("partial_node", "partial_edge"):
            nodes = forget_request["forget_nodes_by_client"].get(c.client_id, [])
            if nodes:
                tm = c.train_mask.clone()
                idx = torch.as_tensor(nodes, dtype=torch.long, device=device)
                idx = idx[idx < tm.numel()]
                tm[idx] = False
                c2.train_mask = tm
        elif scenario == "subgraph":
            spec = forget_request["forget_subgraph"].get(c.client_id)
            if spec:
                from flcore.rfgm_cgu.data_split import _ego_subgraph
                ego = _ego_subgraph(spec, c.edge_index, c.x.size(0),
                                    forget_request["l_hop_context"], device)
                tm = c.train_mask.clone()
                tm[ego] = False  # drop the subgraph region's training members
                c2.train_mask = tm
        clients.append(c2)
    new.clients = clients
    return new


def _run_stage_a(fed_data, args, cfg, device, verbose):
    """Condense clients, build + train the server graph.  Returns (store, server_graph, meta)."""
    store = run_algorithm0(fed_data, args, cfg, device, verbose=verbose)
    sg, meta = build_server_graph(store, fed_data, args, cfg, device)
    full_splits = split_all_clients(fed_data, _no_forget_request(), device)
    train_server_graph(sg, full_splits, fed_data, args, cfg, device, verbose=verbose)
    return store, sg, meta


def _is_num(v):
    return isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))


def _metric(m, *keys, default=float("nan")):
    for k in keys:
        if isinstance(m, dict) and k in m:
            return m[k]
    return default


def _relative_distance_scores(no_vs_retrain, final_vs_retrain):
    """Positive score => RF-GM-CGU is closer to retrain than no-unlearn."""
    scores = {}
    for slice_name in ("FTrain", "RetainTest", "GlobalTest"):
        for metric in ("SymKL", "ProbL1", "ProbL2", "MaxConfAbsDiff", "TrueConfAbsDiff"):
            key = f"{slice_name}_{metric}"
            base = no_vs_retrain.get(key)
            final = final_vs_retrain.get(key)
            if _is_num(base) and _is_num(final):
                scores[f"{key}_closeness_gain"] = (base - final) / max(abs(base), 1e-12)
        key = f"{slice_name}_PredAgree"
        base = no_vs_retrain.get(key)
        final = final_vs_retrain.get(key)
        if _is_num(base) and _is_num(final):
            scores[f"{key}_gain"] = final - base
    return scores


def _mask_to_global_set(client, mask):
    idx = mask.nonzero().view(-1)
    if idx.numel() == 0:
        return set()
    return set(client.global_node_ids[idx].detach().cpu().tolist())


def _label_distribution(global_y, ids):
    if not ids:
        return {}
    labels = global_y.detach().cpu()
    counts = Counter(int(labels[i]) for i in ids)
    total = sum(counts.values())
    return {c: {"count": counts[c], "ratio": counts[c] / total}
            for c in sorted(counts)}


def _evaluation_audit(fed_data, forget_request):
    """Explain what FA/RA/TA evaluate for full-client forgetting."""
    if forget_request["scenario"] != "full_client":
        return {"note": "audit currently implemented for full_client scenario"}
    forget_ids = set(forget_request["forget_clients"])
    sets = {
        "forget_train": set(), "forget_val": set(), "forget_test": set(),
        "retain_train": set(), "retain_val": set(), "retain_test": set(),
    }
    for c in fed_data.clients:
        side = "forget" if c.client_id in forget_ids else "retain"
        sets[f"{side}_train"] |= _mask_to_global_set(c, c.train_mask)
        sets[f"{side}_val"] |= _mask_to_global_set(c, c.val_mask)
        sets[f"{side}_test"] |= _mask_to_global_set(c, c.test_mask)

    fa = set(sets["forget_test"])
    ra = set(sets["retain_test"])
    ta = fa | ra
    eval_sets = {"FA": fa, "RA": ra, "TA": ta}
    audit = {
        "sizes": {k: len(v) for k, v in sets.items()},
        "eval_sizes": {k: len(v) for k, v in eval_sets.items()},
        "overlap_with_forget_train": {
            k: len(v & sets["forget_train"]) for k, v in eval_sets.items()
        },
        "overlap_with_retain_train": {
            k: len(v & sets["retain_train"]) for k, v in eval_sets.items()
        },
        "TA_forget_test_ratio": len(fa) / max(1, len(ta)),
        "TA_retain_test_ratio": len(ra) / max(1, len(ta)),
        "label_distribution": {
            "forget_train": _label_distribution(fed_data.global_y, sets["forget_train"]),
            "forget_test_FA": _label_distribution(fed_data.global_y, fa),
            "retain_train": _label_distribution(fed_data.global_y, sets["retain_train"]),
            "retain_test_RA": _label_distribution(fed_data.global_y, ra),
        },
    }
    return audit


def _metric_semantics(scenario):
    note = {
        "RA": "legacy retain-side evaluation accuracy",
        "FA": "legacy forget-side evaluation accuracy",
        "TA": "legacy global held-out test accuracy",
        "RetainEvalAcc": "utility accuracy on the retained evaluation slice",
        "ForgetEvalAcc": "legacy forget evaluation slice; not always the forgotten members",
        "GlobalTestAcc": "held-out global test accuracy",
        "FTrainAcc": "accuracy on the forgotten training members",
        "FTrainTrueConf": "mean probability assigned to the true label on forgotten training members",
        "FTrainNLL": "NLL on forgotten training members; compare to retrain, not blindly maximize",
        "FTrain_SymKL_closeness_gain":
            ">0 means RF-GM-CGU outputs are closer to retrain than no-unlearn on forgotten train",
    }
    if scenario == "full_client":
        note["FA"] = (
            "legacy forgotten-client held-out test accuracy; this does not overlap "
            "forgotten training members"
        )
        note["ForgetClientTestAcc"] = note["FA"]
        note["RetainClientTestAcc"] = "retained-client held-out test accuracy"
    return note


def _distance_to_retrain(report, variant, metric="FTrain_SymKL"):
    if report.get("retrain_reference") is None:
        return float("nan")
    if variant == "retrain":
        return 0.0
    key = "no_unlearn_vs_retrain" if variant == "no_unlearn" else "RF-GM-CGU_vs_retrain"
    return report.get("model_distances", {}).get(key, {}).get(metric, float("nan"))


def _results_table(report):
    """A clean wandb.Table with primary unlearning metrics plus legacy test FA."""
    import wandb
    columns = ["variant", "RetainEvalAcc", "FTrainAcc", "FTrainNLL", "MIA",
               "FTrain_SymKL_to_retrain", "LegacyFA", "GlobalTestAcc"]
    table = wandb.Table(columns=columns)
    for name, key in (("no_unlearn", "no_unlearn"),
                      ("RF-GM-CGU", "final_metrics"),
                      ("retrain", "retrain_reference")):
        m = report.get(key)
        if isinstance(m, dict):
            vals = [
                _metric(m, "RetainEvalAcc", "RA"),
                _metric(m, "FTrainAcc"),
                _metric(m, "FTrainNLL"),
                _metric(m, "MIA"),
                _distance_to_retrain(report, name),
                _metric(m, "FA"),
                _metric(m, "GlobalTestAcc", "TA"),
            ]
            table.add_data(name, *[(round(v, 4) if _is_num(v) else None) for v in vals])
    return table


def log_wandb(run, report):
    """Log per-round curves (step=round) and a flat summary of the final/reference metrics."""
    for entry in report["per_round"]:
        payload = {f"round/{k}": v for k, v in entry.items()
                   if k != "round" and _is_num(v)}
        if payload:
            run.log(payload, step=int(entry["round"]))
    summary = {}
    for grp in ("no_unlearn", "final_metrics", "retrain_reference", "gaps_to_retrain",
                "distance_scores"):
        d = report.get(grp)
        if isinstance(d, dict):
            for k, v in d.items():
                if _is_num(v):
                    summary[f"{grp}/{k}"] = v
    for k, v in report.get("costs", {}).items():
        if _is_num(v):
            summary[f"cost/{k}"] = v
    run.summary.update(summary)
    run.log({"results_table": _results_table(report)})


def log_wandb_shared(report, project, entity, group, mode, pre_rounds=10):
    """Log no_unlearn / RF-GM-CGU / retrain as 3 grouped runs on a shared round axis.

    Layout (x = round):
      * no_unlearn : its own from-scratch training curve on [0, pre_rounds); the original
                     model is only trained up to the forget point and STOPS there.
      * RF-GM-CGU  : shares the no_unlearn pre-curve on [0, pre_rounds), then its real
                     per-round unlearning trajectory on [pre_rounds, pre_rounds + T).
      * retrain    : from-scratch trajectory across [0, pre_rounds + T).
    One panel per metric. FTrain* metrics are the direct forgotten-member checks; legacy
    FA/RA/TA are still logged for comparison with older runs.
    """
    import wandb
    metrics = ["FTrainAcc", "FTrainNLL", "RetainEvalAcc", "GlobalTestAcc", "FA", "RA", "TA"]
    no_un = report.get("no_unlearn") or {}
    final = report.get("final_metrics") or {}
    retr = report.get("retrain_reference") or {}
    per_round = report.get("per_round") or []
    rf_traj = [e for e in per_round if _is_num(e.get("FA"))]
    T = (max(e["round"] for e in per_round) + 1) if per_round else 0
    width = pre_rounds + T
    retr_traj = report.get("retrain_trajectory") or []
    cfg = dict(report.get("config", {}))
    cfg.update({"scenario": report.get("scenario"), "dataset": report.get("dataset")})

    def _vals(d):
        return {f"round/{k}": d[k] for k in metrics if _is_num(d.get(k))}

    # no_unlearn pre-forget training curve (fallback: flat at its final value)
    nu_traj = report.get("no_unlearn_trajectory") or []
    if nu_traj:
        nu_points = [(int(pt["x"]), _vals(pt)) for pt in nu_traj]
    else:
        nu_points = [(x, _vals(no_un)) for x in range(pre_rounds)]

    # --- run 1: no_unlearn (trained up to the forget point, then stops) ---
    r = wandb.init(project=project, entity=entity, name=f"{group}-no_unlearn",
                   group=group, job_type="no_unlearn", mode=mode,
                   config={**cfg, "variant": "no_unlearn"}, reinit=True)
    for x, vals in nu_points:
        r.log(vals, step=x)
    r.summary.update({k: v for k, v in no_un.items() if _is_num(v)})
    r.finish()

    # --- run 2: RF-GM-CGU (shares the no_unlearn pre-curve, then unlearning trajectory) ---
    r = wandb.init(project=project, entity=entity, name=f"{group}-RF-GM-CGU",
                   group=group, job_type="RF-GM-CGU", mode=mode,
                   config={**cfg, "variant": "RF-GM-CGU"}, reinit=True)
    for x, vals in nu_points:
        r.log(vals, step=x)
    for e in rf_traj:
        r.log({f"round/{k}": e[k] for k in metrics if _is_num(e.get(k))},
              step=pre_rounds + int(e["round"]))
    r.summary.update({k: v for k, v in final.items() if _is_num(v)})
    r.log({"results_table": _results_table(report)})   # 3-variant summary table
    r.finish()

    # --- run 3: retrain (from scratch across the whole width) ---
    r = wandb.init(project=project, entity=entity, name=f"{group}-retrain",
                   group=group, job_type="retrain", mode=mode,
                   config={**cfg, "variant": "retrain"}, reinit=True)
    for pt in retr_traj:                       # trajectory has exactly `width` points
        r.log({f"round/{k}": pt[k] for k in metrics if _is_num(pt.get(k))}, step=int(pt["x"]))
    r.summary.update({k: v for k, v in retr.items() if _is_num(v)})
    r.finish()
    print(f"[shared-axis] 3 runs in group '{group}' (width={width}, pre={pre_rounds}, T={T})")


def run(args, cfg, device, verbose=True, wandb_run=None):
    timings = {}
    forget_request = build_forget_request(cfg)

    # ---- data ------------------------------------------------------------------
    t = time.perf_counter()
    fed_data = load_federated_data(args, device)
    timings["data"] = time.perf_counter() - t
    n_w = _num_weight_params(fed_data, args, device)

    # ---- Stage A ---------------------------------------------------------------
    t = time.perf_counter()
    store, sg, meta = _run_stage_a(fed_data, args, cfg, device, verbose)
    timings["stageA"] = time.perf_counter() - t

    # no-unlearn reference (original graph, before any repair).  Traced over pre_rounds
    # so the shared-axis figure shows the original model being *trained up to the forget
    # point* (it stops there - it is not maintained during unlearning).
    splits = split_all_clients(fed_data, forget_request, device)
    broadcast_seed = int(args.seed) + 100000
    with _torch_seed(broadcast_seed):
        W_orig, no_unlearn_trajectory = train_broadcast_traced(
            sg, fed_data, forget_request, splits, args, cfg, device, max(1, cfg.pre_rounds))
    no_unlearn = evaluate_unlearn(W_orig, fed_data, forget_request, splits, args, device)
    if cfg.compute_mia:
        no_unlearn["MIA"] = membership_auc(W_orig, fed_data, splits, args, device)

    # ---- Stage B + C -----------------------------------------------------------
    t = time.perf_counter()
    sg_u, meta_u, X_anchor, A_anchor = init_unlearned_graph(
        sg, meta, forget_request, fed_data, args, cfg, device)

    eval_fn = None
    if cfg.eval_every > 0:
        eval_counter = {"n": 0}

        def eval_fn(graph):
            if cfg.broadcast_init == "warm_start":
                W = train_broadcast(graph, fed_data, args, cfg, device,
                                    init_state_dict=W_orig)
            elif cfg.broadcast_init == "reuse_old" or not cfg.train_fresh_broadcast_model:
                W = W_orig
            else:
                with _torch_seed(int(args.seed) + 300000 + eval_counter["n"]):
                    W = train_broadcast(graph, fed_data, args, cfg, device)
            eval_counter["n"] += 1
            return evaluate_unlearn(W, fed_data, forget_request, splits, args, device)

    sg_u, per_round = retain_forget_repair(
        sg_u, splits, X_anchor, A_anchor, fed_data, args, cfg, device,
        eval_fn=eval_fn, verbose=verbose)
    timings["stageC_repair"] = time.perf_counter() - t

    # ---- Stage D ---------------------------------------------------------------
    t = time.perf_counter()
    if cfg.broadcast_init == "fresh":
        with _torch_seed(broadcast_seed):
            W_new = train_broadcast(sg_u, fed_data, args, cfg, device)
    elif cfg.broadcast_init == "warm_start":
        W_new = train_broadcast(sg_u, fed_data, args, cfg, device,
                                init_state_dict=W_orig)
    elif cfg.broadcast_init == "reuse_old" or not cfg.train_fresh_broadcast_model:
        W_new = W_orig
    else:
        raise ValueError(f"unknown broadcast_init {cfg.broadcast_init!r}")
    final = evaluate_unlearn(W_new, fed_data, forget_request, splits, args, device)
    if cfg.compute_mia:
        final["MIA"] = membership_auc(W_new, fed_data, splits, args, device)
    if per_round:
        for k in ("GradDiv_cos_retain", "GradDiv_cos_forget", "GradDiv_gap"):
            if k in per_round[-1]:
                final[k] = per_round[-1][k]
    timings["stageD_broadcast"] = time.perf_counter() - t

    # ---- retrain oracle reference ---------------------------------------------
    retrain = None
    retrain_trajectory = None
    model_distances = {}
    distance_scores = {}
    if cfg.compute_retrain_reference:
        t = time.perf_counter()
        rd = _retain_only_fed_data(fed_data, forget_request, device)
        with _torch_seed(int(args.seed) + 200000):
            _, sg_r, _ = _run_stage_a(rd, args, cfg, device, verbose=False)
        # traced training -> from-scratch trajectory for the shared-axis figure
        n_pts = cfg.pre_rounds + cfg.rounds
        with _torch_seed(broadcast_seed):
            W_r, retrain_trajectory = train_broadcast_traced(
                sg_r, fed_data, forget_request, splits, args, cfg, device, n_pts)
        retrain = evaluate_unlearn(W_r, fed_data, forget_request, splits, args, device)
        if cfg.compute_mia:
            retrain["MIA"] = membership_auc(W_r, fed_data, splits, args, device)
        model_distances["no_unlearn_vs_retrain"] = compare_model_outputs(
            W_orig, W_r, fed_data, splits, args, device)
        model_distances["RF-GM-CGU_vs_retrain"] = compare_model_outputs(
            W_new, W_r, fed_data, splits, args, device)
        model_distances["RF-GM-CGU_vs_no_unlearn"] = compare_model_outputs(
            W_new, W_orig, fed_data, splits, args, device)
        distance_scores = _relative_distance_scores(
            model_distances["no_unlearn_vs_retrain"],
            model_distances["RF-GM-CGU_vs_retrain"])
        timings["retrain_oracle"] = time.perf_counter() - t

    # ---- T2F slope (flow.md 13.7) ---------------------------------------------
    fa_series = [(r["round"], r["FA"]) for r in per_round if "FA" in r]
    t2f_slope = None
    if len(fa_series) >= 2:
        fa0 = fa_series[0][1]
        t_last, fa_last = fa_series[-1]
        t2f_slope = max(0.0, fa0 - fa_last) / max(1, t_last)
    ftrain_series = [(r["round"], r["FTrainAcc"]) for r in per_round if "FTrainAcc" in r]
    t2f_ftrain_slope = None
    if len(ftrain_series) >= 2:
        f0 = ftrain_series[0][1]
        t_last, f_last = ftrain_series[-1]
        t2f_ftrain_slope = max(0.0, f0 - f_last) / max(1, t_last)

    # ---- communication cost (approx, flow.md 13.5) ----------------------------
    # per round: server->clients psi (n_w) ; clients->server retain+forget class grads.
    present = fed_data.num_classes
    grads_per_round = len(fed_data.clients) * present * n_w * 2  # retain + forget upper bound
    comm_floats = cfg.rounds * (n_w + grads_per_round) + n_w  # + final broadcast
    comm_total_MB = comm_floats * 4 / 1e6

    gaps = {}
    if retrain is not None:
        for k in ("RA", "FA", "TA", "RetainEvalAcc", "ForgetEvalAcc",
                  "GlobalTestAcc", "MIA", "FTrainAcc", "FTrainMaxConf",
                  "FTrainTrueConf", "FTrainNLL", "ForgetTrainAcc",
                  "ForgetTrainTrueConf", "ForgetTrainNLL"):
            if k in final and k in retrain:
                gaps[f"{k}_gap"] = abs(final[k] - retrain[k])

    report = {
        "method": "RF-GM-CGU",
        "dataset": args.dataset,
        "scenario": cfg.scenario,
        "forget_target": {
            "clients": list(cfg.forget_clients),
            "classes": list(cfg.forget_classes),
            "nodes": cfg.forget_nodes_by_client,
            "subgraph": cfg.forget_subgraph,
        },
        "seed": args.seed,
        "config": config_to_dict(cfg),
        "no_unlearn": no_unlearn,
        "final_metrics": {
            **final,
            "T2F_slope": t2f_slope,
            "T2F_FTrainAcc_slope": t2f_ftrain_slope,
        },
        "retrain_reference": retrain,
        "gaps_to_retrain": gaps,
        "model_distances": model_distances,
        "distance_scores": distance_scores,
        "metric_semantics": _metric_semantics(cfg.scenario),
        "evaluation_audit": _evaluation_audit(fed_data, forget_request),
        "costs": {
            "params": n_w,
            "comm_total_MB": comm_total_MB,
            "wall_clock_seconds": sum(timings.values()),
        },
        "timings": timings,
        "per_round": per_round,
        "no_unlearn_trajectory": no_unlearn_trajectory,
        "retrain_trajectory": retrain_trajectory,
        "pre_rounds": cfg.pre_rounds,
    }
    if wandb_run is not None:
        log_wandb(wandb_run, report)
    return report


def print_report(report):
    print("\n" + "=" * 78)
    print(f"RF-GM-CGU  dataset={report['dataset']}  scenario={report['scenario']}  "
          f"forget={report['forget_target']}")
    print("=" * 78)
    rows = [("no_unlearn", report["no_unlearn"]),
            ("RF-GM-CGU", report["final_metrics"])]
    if report["retrain_reference"] is not None:
        rows.append(("retrain", report["retrain_reference"]))
    print("Primary metrics")
    show_mia = any(isinstance(m, dict) and "MIA" in m for _, m in rows)
    if show_mia:
        print(f"{'variant':<14}{'RetEval':>9}{'FTrAcc':>9}{'FTrNLL':>9}{'MIA':>8}{'FTrKL->R':>10}")
        print("-" * 59)
    else:
        print(f"{'variant':<14}{'RetEval':>9}{'FTrAcc':>9}{'FTrNLL':>9}{'FTrKL->R':>10}")
        print("-" * 51)
    for name, m in rows:
        dist = _distance_to_retrain(report, name)
        line = (f"{name:<14}{_metric(m, 'RetainEvalAcc', 'RA'):>9.3f}"
                f"{_metric(m, 'FTrainAcc'):>9.3f}"
                f"{_metric(m, 'FTrainNLL'):>9.3f}")
        if show_mia:
            line += f"{_metric(m, 'MIA'):>8.3f}"
        line += f"{dist:>10.3f}"
        print(line)
    print("-" * (59 if show_mia else 51))
    print("Legacy held-out test metrics (not direct forgotten-member checks)")
    print(f"{'variant':<14}{'RA':>8}{'FA':>8}{'TA':>8}")
    print("-" * 38)
    for name, m in rows:
        print(f"{name:<14}{m.get('RA', float('nan')):>8.3f}{m.get('FA', float('nan')):>8.3f}"
              f"{m.get('TA', float('nan')):>8.3f}")
    print("-" * 38)
    if report["gaps_to_retrain"]:
        g = report["gaps_to_retrain"]
        focus = ("RetainEvalAcc_gap", "FTrainAcc_gap", "FTrainTrueConf_gap",
                 "FTrainNLL_gap", "MIA_gap", "FA_gap", "TA_gap")
        shown = [f"{k}={g[k]:.3f}" for k in focus if k in g]
        if shown:
            print("focused gaps to retrain: " + "  ".join(shown))
    ds = report.get("distance_scores") or {}
    if ds:
        key = "FTrain_SymKL_closeness_gain"
        if key in ds:
            print(f"{key}: {ds[key]:.3f}  (>0 closer to retrain than no_unlearn)")
        key = "GlobalTest_SymKL_closeness_gain"
        if key in ds:
            print(f"{key}: {ds[key]:.3f}  (>0 closer to retrain than no_unlearn)")
    ts = report["final_metrics"].get("T2F_slope")
    if ts is not None:
        print(f"legacy T2F_slope(FA): {ts:.4f}")
    ts_f = report["final_metrics"].get("T2F_FTrainAcc_slope")
    if ts_f is not None:
        print(f"T2F_FTrainAcc_slope: {ts_f:.4f}")
    if show_mia:
        print("Forgetting is judged by closeness to retrain on FTrain and MIA->0.5; "
              "legacy FA is held-out forget-side test accuracy.")
    else:
        print("MIA was skipped; judge forgetting by closeness to retrain on FTrain. "
              "Legacy FA is held-out forget-side test accuracy.")
    print("\nTimings (s):")
    for k, v in report["timings"].items():
        print(f"  {k:<20}{v:>8.2f}")
    print(f"  {'comm_total_MB':<20}{report['costs']['comm_total_MB']:>8.2f}")
