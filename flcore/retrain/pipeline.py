"""Standalone retrain-on-retained-clients pipeline.

    Data    : load federation, split forget/retain per the forget request.
    Build   : condense the *retained* clients only and build a server graph
              (``fuse`` or ``field_match`` style).
    Train   : fresh global model from scratch on that graph.
    Audit   : RA/FA/TA, forgotten-train diagnostics, MIA -- raw metrics only.

The forgotten clients' data is never used to build the graph or train the model; it is
touched only by the evaluation (that is what makes the FTrain*/MIA numbers meaningful).
"""
import time

from flcore.fgd_cgu.data_prep import load_federated_data
from flcore.rfgm_cgu.data_split import split_all_clients
from flcore.rfgm_cgu.evaluate import evaluate_unlearn, membership_auc


def _forget_request(forget_clients):
    return {"scenario": "full_client", "forget_clients": list(forget_clients),
            "forget_classes": [], "forget_nodes_by_client": {}, "forget_subgraph": {},
            "l_hop_context": 2}


def _build_fuse(retained_clients, nf, nc, args, cfg, device, seed, verbose):
    from flcore.focus.stats import build_condensed_bank, class_priors
    from flcore.focus.init_graph import build_deployed_graph
    from flcore.focus.algorithm import train_fresh_global_model

    bank = build_condensed_bank(retained_clients, nf, nc, args, cfg, device, verbose=verbose)
    graphs = [bank[k] for k in sorted(bank)]
    state = build_deployed_graph(graphs, cfg, device)
    W = train_fresh_global_model(state, class_priors(graphs), nf, nc, args, cfg,
                                 device, seed + 1)
    return W, int(state.num_nodes), int(state.mask.sum().item() // 2)


def _build_field_match(retained_clients, nf, nc, args, cfg, device, seed, verbose):
    from flcore.focus_tr.graph_setup import build_persistent_graph
    from flcore.focus_tr.fresh_model import train_fresh_global_model
    from flcore.focus_tr.probes import build_retained_clients
    from flcore.focus_tr.class_stats import compute_retained_class_statistics

    state = build_persistent_graph(retained_clients, nf, nc, args, cfg, device, seed,
                                   verbose=verbose)
    rc = build_retained_clients(retained_clients, nc, device)
    stats = compute_retained_class_statistics(rc, state.labels, nc)
    W = train_fresh_global_model(state, stats, nf, nc, args, cfg, device, seed + 1)
    return W, int(state.num_nodes), int(state.mask.sum().item() // 2)


def run(args, cfg, device, style, verbose=True):
    timings = {}
    seed = int(args.seed)
    forget_clients = list(cfg.forget_clients)
    forget_request = _forget_request(forget_clients)
    forgotten = set(forget_clients)

    t = time.perf_counter()
    fed_data = load_federated_data(args, device)
    nf, nc = fed_data.num_feats, fed_data.num_classes
    splits = split_all_clients(fed_data, forget_request, device)
    timings["data"] = time.perf_counter() - t

    retained_clients = [c for c in fed_data.clients if c.client_id not in forgotten]

    t = time.perf_counter()
    build = _build_fuse if style == "fuse" else _build_field_match
    W, n_nodes, n_edges = build(retained_clients, nf, nc, args, cfg, device, seed + 3000,
                                verbose)
    timings["retrain"] = time.perf_counter() - t

    metrics = evaluate_unlearn(W, fed_data, forget_request, splits, args, device)
    if cfg.compute_mia:
        metrics["MIA"] = membership_auc(W, fed_data, splits, args, device)

    return {
        "method": "Retrain",
        "style": style,
        "dataset": args.dataset,
        "scenario": "full_client",
        "forget_clients": forget_clients,
        "seed": seed,
        "config": _config_dict(cfg),
        "graph": {"num_nodes": n_nodes, "num_edges": n_edges},
        "metrics": metrics,
        "timings": timings,
        "costs": {"wall_clock_seconds": sum(timings.values())},
    }


def _config_dict(cfg):
    from dataclasses import asdict
    return asdict(cfg)


def _m(d, *keys, default=float("nan")):
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
    return default


def print_report(report):
    print("\n" + "=" * 78)
    print(f"Retrain (style={report['style']})  dataset={report['dataset']}  "
          f"forget_clients={report['forget_clients']}")
    print("=" * 78)
    g = report["graph"]
    print(f"graph: nodes={g['num_nodes']}  edges={g['num_edges']}")

    m = report["metrics"]
    show_mia = "MIA" in m
    print("\nPrimary metrics")
    header = f"{'variant':<12}{'RetEval':>9}{'FTrAcc':>9}{'FTrNLL':>9}{'TA':>8}"
    if show_mia:
        header += f"{'MIA':>8}"
    print(header)
    print("-" * len(header))
    line = (f"{'retrain':<12}{_m(m, 'RetainEvalAcc', 'RA'):>9.3f}"
            f"{_m(m, 'FTrainAcc'):>9.3f}{_m(m, 'FTrainNLL'):>9.3f}"
            f"{_m(m, 'GlobalTestAcc', 'TA'):>8.3f}")
    if show_mia:
        line += f"{_m(m, 'MIA'):>8.3f}"
    print(line)

    print("\nLegacy held-out test metrics")
    print(f"{'variant':<12}{'RA':>8}{'FA':>8}{'TA':>8}")
    print(f"{'retrain':<12}{m.get('RA', float('nan')):>8.3f}"
          f"{m.get('FA', float('nan')):>8.3f}{m.get('TA', float('nan')):>8.3f}")

    print("\nTimings (s):")
    for k, v in report["timings"].items():
        print(f"  {k:<18}{v:>8.2f}")
