"""Entry point for Focus (FOCUS-TR v2, ``FOCUS_TR_v2_refined_algorithm.md``).

This is the *refined* distribution-initialized, conflict-guided graph-transfer unlearning
method.  It is a separate algorithm from the legacy ``run_focus_tr.py`` (the Gamma1..Gamma4
ladder), kept alongside so the two can be compared on the same data / forget request.

Examples
--------
Smoke run (fast) on Cora / 5 clients, forget client 0:

    G:/conda/envs/gfl/python.exe run_focus.py

Full-config run, forget clients 0 and 1 on CiteSeer:

    G:/conda/envs/gfl/python.exe run_focus.py --full --dataset CiteSeer --forget_clients 0 1
"""
import argparse
import json
import os
import sys

import torch


def parse_args():
    p = argparse.ArgumentParser(description="Focus (FOCUS-TR v2) runner")
    p.add_argument("--dataset", type=str, default="Actor")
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
    p.add_argument("--full", action="store_true", help="use paper hyper-params (default: smoke)")
    p.add_argument("--no_mia", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out", type=str, default="focus_report.json")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()

    sys.argv = [
        "run_focus.py",
        "--scenario", "subgraph_fl",
        "--simulation_mode", a.simulation_mode,
        "--task", "node_cls",
        "--louvain_resolution", str(a.louvain_resolution),
        "--dirichlet_alpha", str(a.dirichlet_alpha),
        "--dirichlet_try_cnt", str(a.dirichlet_try_cnt),
        "--least_samples", str(a.least_samples),
        "--dataset", a.dataset,
        "--model", a.model,
        "--fl_algorithm", "focus",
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
    print(f"[Focus] device={device}  dataset={a.dataset}  clients={a.num_clients}  "
          f"forget={a.forget_clients}  mode={'full' if a.full else 'smoke'}")

    from flcore.focus.config import default_config, smoke_config
    overrides = dict(
        forget_clients=tuple(a.forget_clients),
        compute_mia=not a.no_mia,
    )
    cfg = default_config(**overrides) if a.full else smoke_config(**overrides)

    from flcore.focus.pipeline import run, print_report
    report = run(args, cfg, device, verbose=not a.quiet)
    print_report(report)

    with open(a.out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[Focus] report written to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
