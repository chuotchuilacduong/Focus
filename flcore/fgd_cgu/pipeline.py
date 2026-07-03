"""Sequential FGD-CGU orchestrator (README section 2 flow).

    load data
      -> Algorithm 0  client condensation              (store of teachers S_k)
      -> Algorithm 1  FL weight training                (W_all, theta_hist)
      -> gradient table + class weights
      -> Algorithm 2  server gradient barycenter graph  (server_graph, g_FL)
      -> baselines B0-B7 (each wraps Algorithm 3 / 4 variants) + metrics
"""
import time

import torch

from flcore.fgd_cgu.data_prep import load_federated_data
from flcore.fgd_cgu.alg0_condense import run_algorithm0
from flcore.fgd_cgu.alg1_fl_train import fl_weight_training
from flcore.fgd_cgu.grad_table import compute_gradient_table, class_weights
from flcore.fgd_cgu.server_distill import run_algorithm2
from flcore.fgd_cgu.baselines import baseline_specs, run_baseline
from utils.fgd_gnn_utils import make_model


def _num_weight_params(fed_data, args, device):
    model = make_model(fed_data.num_feats, fed_data.num_classes, args, device)
    return sum(p.numel() for p in model.parameters())


def _store_upload_size(store):
    total = 0
    for S in store.values():
        total += S.x.numel() + S.adj.numel() + S.y.numel()
    return int(total)


def run_full(args, cfg, device, baselines_to_run=None, verbose=True):
    timings, comm = {}, {}
    report = {"config": vars(args), "fgd_config": cfg.__dict__, "results": []}

    # ---- data ------------------------------------------------------------------
    t = time.perf_counter()
    fed_data = load_federated_data(args, device)
    timings["data"] = time.perf_counter() - t
    forget = cfg.forget_client_id
    n_w = _num_weight_params(fed_data, args, device)

    # ---- Algorithm 0 -----------------------------------------------------------
    t = time.perf_counter()
    store = run_algorithm0(fed_data, args, cfg, device, verbose=verbose)
    timings["alg0_condense"] = time.perf_counter() - t
    comm["alg0_upload_floats"] = _store_upload_size(store)

    # ---- Algorithm 1 -----------------------------------------------------------
    t = time.perf_counter()
    W_all, theta_hist = fl_weight_training(store, fed_data, args, cfg, device, verbose=verbose)
    timings["alg1_fl_train"] = time.perf_counter() - t
    comm["alg1_weight_floats"] = 2 * cfg.R_fl_training * len(store) * n_w

    # ---- gradient table --------------------------------------------------------
    t = time.perf_counter()
    grad_table = compute_gradient_table(store, theta_hist, fed_data.num_feats,
                                        fed_data.num_classes, args, device)
    cw = class_weights(store, fed_data.num_classes)
    timings["grad_table"] = time.perf_counter() - t

    # ---- Algorithm 2 -----------------------------------------------------------
    t = time.perf_counter()
    server_graph, g_FL = run_algorithm2(store, theta_hist, grad_table, cw, fed_data,
                                        args, cfg, device, verbose=verbose)
    timings["alg2_server_condense"] = time.perf_counter() - t
    comm["alg2_client_comm"] = 0  # server-side only

    # ---- baselines + metrics ---------------------------------------------------
    specs = baseline_specs(cw, fed_data.num_classes, cfg)
    if baselines_to_run is not None:
        specs = {k: v for k, v in specs.items() if k in baselines_to_run}

    # B0 first (reference for Delta_R / Delta_F).
    ref_metrics = None
    ordered = sorted(specs.keys())
    if "B0" in ordered:
        ordered.remove("B0")
        ordered = ["B0"] + ordered

    for name in ordered:
        if verbose:
            print(f"\n===== Baseline {name} =====")
        t = time.perf_counter()
        res = run_baseline(name, specs[name], store, server_graph, theta_hist,
                           grad_table, cw, fed_data, args, cfg, device, forget,
                           ref_metrics=ref_metrics, verbose=verbose)
        res["wall_time_s"] = time.perf_counter() - t
        report["results"].append(res)
        if name == "B0":
            ref_keys = ("RA", "FA", "TA", "MIA", "FTrainAcc", "FTrainMaxConf",
                        "FTrainTrueConf", "FTrainNLL")
            ref_metrics = {k: res[k] for k in ref_keys if k in res}

    report["timings"] = timings
    report["communication_floats"] = comm
    report["num_weight_params"] = n_w
    return report


def print_report(report):
    print("\n" + "=" * 78)
    print("FGD-CGU results  (forget client =", report["fgd_config"]["forget_client_id"], ")")
    print("=" * 78)
    header = (
        f"{'base':<5}{'RetAcc':>8}{'FTrAcc':>8}{'FTrNLL':>9}"
        f"{'MIA':>8}{'FA*':>8}{'TA':>8}{'T2F(s)':>9}{'cosR':>8}{'cosF':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in report["results"]:
        print(f"{r['baseline']:<5}{r.get('RetainEvalAcc', r['RA']):>8.3f}"
              f"{r.get('FTrainAcc', float('nan')):>8.3f}"
              f"{r.get('FTrainNLL', float('nan')):>9.3f}"
              f"{r['MIA']:>8.3f}{r['FA']:>8.3f}{r['TA']:>8.3f}"
              f"{r['T2F']:>9.3f}"
              f"{r.get('cos_g_syn_g_R', float('nan')):>8.3f}"
              f"{r.get('cos_g_syn_g_F', float('nan')):>8.3f}")
    print("-" * len(header))
    print("FA* is legacy forget-client held-out test accuracy; do not minimize it as the")
    print("client-forgetting objective. Use FTrain* diagnostics, MIA->0.5, and retrain gaps")
    print("when a retrain oracle is available; higher RetAcc/TA remains better utility.")
    print("\nTimings (s):")
    for k, v in report["timings"].items():
        print(f"  {k:<24}{v:>8.2f}")
    print("Communication (float scalars exchanged):")
    for k, v in report["communication_floats"].items():
        print(f"  {k:<24}{v:>12,}")
    print(f"  weight params |W|       {report['num_weight_params']:>12,}")
