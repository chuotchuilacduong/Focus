"""Entry point for the standalone Retrain baseline (retrain-from-scratch on retained clients).

Retraining is an independent algorithm with its own report; it is no longer computed inside
the Focus / FOCUS-TR pipelines.  Run it on the same dataset / seed / forget request as the
method you want to compare against and place the reports side by side.

Examples
--------
Smoke run (fast), Focus-style fused graph:

    G:/conda/envs/gfl/python.exe run_retrain.py

Full config, legacy focus_tr-style field-matched graph, forget clients 0 and 1:

    G:/conda/envs/gfl/python.exe run_retrain.py --full --style field_match --forget_clients 0 1
"""
import argparse
import json
import os
import sys

import torch


def parse_args():
    p = argparse.ArgumentParser(description="Standalone retrain-on-retained runner")
    p.add_argument("--dataset", type=str, default="Cora")
    p.add_argument("--num_clients", type=int, default=5)
    p.add_argument("--model", type=str, default="gcn")
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--hid_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--root", type=str, default="./dataset")
    p.add_argument("--simulation_mode", type=str, default="subgraph_fl_louvain",
                   choices=["subgraph_fl_louvain", "subgraph_fl_label_skew"])
    p.add_argument("--louvain_resolution", type=float, default=1.0)
    p.add_argument("--dirichlet_alpha", type=float, default=10.0)
    p.add_argument("--dirichlet_try_cnt", type=int, default=100)
    p.add_argument("--least_samples", type=int, default=5)
    p.add_argument("--forget_clients", type=int, nargs="*", default=[0])
    p.add_argument("--style", type=str, default="fuse", choices=["fuse", "field_match"],
                   help="graph construction: fuse (Focus v2) or field_match (legacy focus_tr)")
    p.add_argument("--full", action="store_true", help="use full hyper-params (default: smoke)")
    p.add_argument("--no_mia", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out", type=str, default="retrain_report.json")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()

    sys.argv = [
        "run_retrain.py",
        "--scenario", "subgraph_fl",
        "--simulation_mode", a.simulation_mode,
        "--task", "node_cls",
        "--louvain_resolution", str(a.louvain_resolution),
        "--dirichlet_alpha", str(a.dirichlet_alpha),
        "--dirichlet_try_cnt", str(a.dirichlet_try_cnt),
        "--least_samples", str(a.least_samples),
        "--dataset", a.dataset,
        "--model", a.model,
        "--fl_algorithm", "fedgm",
        "--num_clients", str(a.num_clients),
        "--num_layers", str(a.num_layers),
        "--hid_dim", str(a.hid_dim),
        "--dropout", str(a.dropout),
        "--lr", str(a.lr),
        "--seed", str(a.seed),
        "--root", a.root,
        "--metrics", "accuracy",
        "--train_val_test", "default_split",
        "--evaluation_mode", "global_model_on_local_data",
    ]

    from config import args
    from utils.basic_utils import seed_everything
    if args.seed != 0:
        seed_everything(args.seed)

    device = torch.device(a.device) if a.device is not None \
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Retrain] device={device}  dataset={a.dataset}  clients={a.num_clients}  "
          f"forget={a.forget_clients}  style={a.style}  mode={'full' if a.full else 'smoke'}")

    overrides = dict(forget_clients=tuple(a.forget_clients), compute_mia=not a.no_mia)
    if a.style == "fuse":
        from flcore.focus.config import default_config, smoke_config
    else:
        from flcore.focus_tr.config import default_config, smoke_config
    cfg = default_config(**overrides) if a.full else smoke_config(**overrides)

    from flcore.retrain.pipeline import run, print_report
    report = run(args, cfg, device, a.style, verbose=not a.quiet)
    print_report(report)

    with open(a.out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[Retrain] report written to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
