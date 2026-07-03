"""FOCUS-TR end-to-end orchestration and reporting.

    Setup   : condense all clients -> fused persistent graph S_b; train W_all (no-unlearn).
    Unlearn : focus_tr_unlearn (Gamma1..Gamma4 ladder + calibration / fallback) -> S_u, W_u.
    Audit   : RA/FA/TA, forgotten-train diagnostics, MIA -- raw metrics only.

Evaluation reuses the RF-GM-CGU scenario-aware metrics so FOCUS-TR is comparable to the
other methods in this repo.  The retrain baseline is an *independent* algorithm now
(``run_retrain.py --style field_match``); it is never computed in here.
"""
import time

import torch

from flcore.fgd_cgu.data_prep import load_federated_data
from flcore.rfgm_cgu.data_split import split_all_clients
from flcore.rfgm_cgu.evaluate import evaluate_unlearn, membership_auc

from .config import config_to_dict
from .class_stats import compute_retained_class_statistics
from .probes import build_retained_clients
from .graph_setup import build_persistent_graph
from .fresh_model import train_fresh_global_model
from .sequential import make_reference
from .orchestrator import focus_tr_unlearn


def _forget_request(cfg):
    return {"scenario": "full_client", "forget_clients": list(cfg.forget_clients),
            "forget_classes": [], "forget_nodes_by_client": {}, "forget_subgraph": {},
            "l_hop_context": 2}


def _stats_for(client_data, labels, num_classes, device):
    rc = build_retained_clients(client_data, num_classes, device)
    return compute_retained_class_statistics(rc, labels, num_classes)


def run(args, cfg, device, verbose=True):
    timings = {}
    seed = int(args.seed)
    forget_request = _forget_request(cfg)

    t = time.perf_counter()
    fed_data = load_federated_data(args, device)
    nf, nc = fed_data.num_feats, fed_data.num_classes
    splits = split_all_clients(fed_data, forget_request, device)
    timings["data"] = time.perf_counter() - t

    # ---- setup: initial fused persistent graph + no-unlearn model -------------------
    t = time.perf_counter()
    persistent = build_persistent_graph(fed_data.clients, nf, nc, args, cfg, device,
                                        seed, verbose=verbose)
    timings["setup_graph"] = time.perf_counter() - t

    stats_all = _stats_for(fed_data.clients, persistent.labels, nc, device)
    W_all = train_fresh_global_model(persistent, stats_all, nf, nc, args, cfg, device,
                                     seed + 1)
    no_unlearn = evaluate_unlearn(W_all, fed_data, forget_request, splits, args, device)
    if cfg.compute_mia:
        no_unlearn["MIA"] = membership_auc(W_all, fed_data, splits, args, device)

    # ---- unlearning request ---------------------------------------------------------
    t = time.perf_counter()
    init_ref = make_reference(persistent)
    new_state, W_minus, _ref, info = focus_tr_unlearn(
        persistent, cfg.forget_clients, fed_data.clients, nf, nc, args, cfg, device,
        init_ref, seed + 50, verbose=verbose)
    timings["unlearn"] = time.perf_counter() - t

    final = evaluate_unlearn(W_minus, fed_data, forget_request, splits, args, device)
    if cfg.compute_mia:
        final["MIA"] = membership_auc(W_minus, fed_data, splits, args, device)

    report = {
        "method": "FOCUS-TR",
        "dataset": args.dataset,
        "scenario": "full_client",
        "forget_clients": list(cfg.forget_clients),
        "seed": seed,
        "config": config_to_dict(cfg),
        "unlearn_path": info.get("path"),
        "accepted_stage": info.get("accepted_stage"),
        "rebased": info.get("rebased", False),
        "stage_logs": info.get("log", {}).get("stage_logs", []),
        "persistent_graph": {
            "num_nodes_before": int(persistent.num_nodes),
            "num_edges_before": int(persistent.mask.sum().item() // 2),
            "num_nodes_after": int(new_state.num_nodes),
            "num_edges_after": int(new_state.mask.sum().item() // 2),
            "version_after": new_state.version,
        },
        "no_unlearn": no_unlearn,
        "final_metrics": final,
        "timings": timings,
        "costs": {"wall_clock_seconds": sum(timings.values())},
    }
    return report


def _m(d, *keys, default=float("nan")):
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
    return default


def print_report(report):
    print("\n" + "=" * 78)
    print(f"FOCUS-TR  dataset={report['dataset']}  forget_clients={report['forget_clients']}")
    print(f"path={report['unlearn_path']}  accepted_stage={report['accepted_stage']}  "
          f"rebased={report['rebased']}")
    print("=" * 78)
    pg = report["persistent_graph"]
    print(f"graph: nodes {pg['num_nodes_before']}->{pg['num_nodes_after']}  "
          f"edges {pg['num_edges_before']}->{pg['num_edges_after']}  "
          f"version={pg['version_after']}")
    print("\nstage ladder:")
    for sl in report["stage_logs"]:
        print(f"  Gamma{sl['stage']}: fresh_global_field={sl['fresh_global_field']:.3f} "
              f"worst_class={sl['worst_class_field']:.3f} rollout={sl['fresh_rollout']:.3f} "
              f"edges={sl['n_edges']} iso={sl['isolated_fraction']:.3f} "
              f"-> {'PASS' if sl['passed'] else 'fail'}")
        if not sl["passed"] and sl["reasons"]:
            print(f"          reasons: {sl['reasons']}")

    rows = [("no_unlearn", report["no_unlearn"]), ("FOCUS-TR", report["final_metrics"])]
    show_mia = any(isinstance(m, dict) and "MIA" in m for _, m in rows)
    print("\nPrimary metrics")
    header = f"{'variant':<12}{'RetEval':>9}{'FTrAcc':>9}{'FTrNLL':>9}{'TA':>8}"
    if show_mia:
        header += f"{'MIA':>8}"
    print(header)
    print("-" * len(header))
    for name, m in rows:
        line = (f"{name:<12}{_m(m, 'RetainEvalAcc', 'RA'):>9.3f}"
                f"{_m(m, 'FTrainAcc'):>9.3f}{_m(m, 'FTrainNLL'):>9.3f}"
                f"{_m(m, 'GlobalTestAcc', 'TA'):>8.3f}")
        if show_mia:
            line += f"{_m(m, 'MIA'):>8.3f}"
        print(line)

    print("\nLegacy held-out test metrics")
    print(f"{'variant':<12}{'RA':>8}{'FA':>8}{'TA':>8}")
    for name, m in rows:
        print(f"{name:<12}{m.get('RA', float('nan')):>8.3f}{m.get('FA', float('nan')):>8.3f}"
              f"{m.get('TA', float('nan')):>8.3f}")
    print("\nTimings (s):")
    for k, v in report["timings"].items():
        print(f"  {k:<18}{v:>8.2f}")
