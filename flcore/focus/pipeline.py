"""Focus (FOCUS-TR v2) end-to-end orchestration and reporting.

    Setup   : condense every client into a bank; fuse -> deployed graph S_b; train W_all.
    Unlearn : focus_unlearn (Part I init -> Part II directions -> Part III refine -> W_u).
    Audit   : RA/FA/TA, forgotten-train diagnostics, MIA -- raw metrics only.

Evaluation reuses the RF-GM-CGU scenario-aware metrics so Focus is directly comparable to
the legacy ``focus_tr`` method and the other methods in this repo.  The retrain baseline is
an *independent* algorithm now (``run_retrain.py``); it is never computed in here.
"""
import time

from flcore.fgd_cgu.data_prep import load_federated_data
from flcore.rfgm_cgu.data_split import split_all_clients
from flcore.rfgm_cgu.evaluate import evaluate_unlearn, membership_auc

from .config import config_to_dict
from .stats import build_condensed_bank, class_priors
from .init_graph import build_deployed_graph
from .algorithm import focus_unlearn, train_fresh_global_model
from .gate import retained_val_accuracy


def _forget_request(cfg):
    return {"scenario": "full_client", "forget_clients": list(cfg.forget_clients),
            "forget_classes": [], "forget_nodes_by_client": {}, "forget_subgraph": {},
            "l_hop_context": 2}


def run(args, cfg, device, verbose=True):
    timings = {}
    seed = int(args.seed)
    forget_request = _forget_request(cfg)

    t = time.perf_counter()
    fed_data = load_federated_data(args, device)
    nf, nc = fed_data.num_feats, fed_data.num_classes
    splits = split_all_clients(fed_data, forget_request, device)
    timings["data"] = time.perf_counter() - t

    # ---- setup: per-client bank + deployed fused graph + no-unlearn model ------------
    t = time.perf_counter()
    bank = build_condensed_bank(fed_data.clients, nf, nc, args, cfg, device, verbose=verbose)
    all_graphs = [bank[k] for k in sorted(bank)]
    deployed = build_deployed_graph(all_graphs, cfg, device)
    timings["setup_graph"] = time.perf_counter() - t

    W_all = train_fresh_global_model(deployed, class_priors(all_graphs), nf, nc, args, cfg,
                                     device, seed + 1)
    no_unlearn = evaluate_unlearn(W_all, fed_data, forget_request, splits, args, device)
    if cfg.compute_mia:
        no_unlearn["MIA"] = membership_auc(W_all, fed_data, splits, args, device)

    # ---- unlearning request ---------------------------------------------------------
    t = time.perf_counter()

    def retain_eval_fn(W):
        return retained_val_accuracy(W, fed_data, cfg.forget_clients, args, device)

    S_u, W_u, info = focus_unlearn(deployed, bank, cfg.forget_clients, nf, nc, args, cfg,
                                   device, seed + 50, retain_eval_fn=retain_eval_fn,
                                   verbose=verbose)
    timings["unlearn"] = time.perf_counter() - t

    final = evaluate_unlearn(W_u, fed_data, forget_request, splits, args, device)
    if cfg.compute_mia:
        final["MIA"] = membership_auc(W_u, fed_data, splits, args, device)

    report = {
        "method": "Focus",
        "dataset": args.dataset,
        "scenario": "full_client",
        "forget_clients": list(cfg.forget_clients),
        "seed": seed,
        "config": config_to_dict(cfg),
        "unlearn_path": info.path,
        "feasible": info.feasible,
        "gate": info.gate,
        "partition": {"keep": info.n_keep, "transfer": info.n_transfer,
                      "reset": info.n_reset, "forced_reset": info.n_forced_reset},
        "class_budget": info.class_budget,
        "refine_metrics": info.refine_metrics,
        "deployed_graph": {
            "num_nodes_before": int(deployed.num_nodes),
            "num_edges_before": int(deployed.mask.sum().item() // 2),
            "num_nodes_after": int(S_u.num_nodes),
            "num_edges_after": int(S_u.mask.sum().item() // 2),
            "version_after": S_u.version,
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
    print(f"Focus (FOCUS-TR v2)  dataset={report['dataset']}  "
          f"forget_clients={report['forget_clients']}")
    print(f"path={report['unlearn_path']}  feasible={report['feasible']}")
    print("=" * 78)
    pg = report["deployed_graph"]
    print(f"graph: nodes {pg['num_nodes_before']}->{pg['num_nodes_after']}  "
          f"edges {pg['num_edges_before']}->{pg['num_edges_after']}  "
          f"version={pg['version_after']}")
    p = report["partition"]
    print(f"partition: keep={p['keep']} transfer={p['transfer']} reset={p['reset']} "
          f"forced_reset={p['forced_reset']}  budget={report['class_budget']}")
    if report["refine_metrics"]:
        rm = report["refine_metrics"]
        print(f"refine: valid_targets={rm['n_valid_targets']} edges={rm['n_edges']} "
              f"field(p1->p2)={rm['phase1_field']:.4f}->{rm['phase2_field']:.4f} "
              f"dist={rm['phase2_dist']:.4f}")
    if report.get("gate"):
        g = report["gate"]
        print(f"gate: focus_val={g['focus_val']:.4f} recon_val={g['recon_val']:.4f} "
              f"-> chosen={g['chosen']}")

    rows = [("no_unlearn", report["no_unlearn"]), ("Focus", report["final_metrics"])]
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
