"""Entry point for the FGD-CGU prototype.

Examples
--------
Smoke run (fast, reduced iterations) on Cora / 5 clients, all baselines:

    G:/conda/envs/gfl/python.exe run_fgd_cgu.py

Full-config run on CiteSeer, only the main method + no-unlearn reference:

    G:/conda/envs/gfl/python.exe run_fgd_cgu.py --full --dataset CiteSeer --baselines B0 B5
"""
import argparse
import json
import os
import sys

import torch


def parse_fgd_args():
    p = argparse.ArgumentParser(description="FGD-CGU prototype runner")
    p.add_argument("--dataset", type=str, default="Cora")
    p.add_argument("--num_clients", type=int, default=5)
    p.add_argument("--model", type=str, default="gcn")
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--hid_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--root", type=str, default="./dataset")
    p.add_argument("--louvain_resolution", type=float, default=1.0)
    # FGD-specific
    p.add_argument("--full", action="store_true", help="use README hyper-params (default: smoke)")
    p.add_argument("--forget_client", type=int, default=0)
    p.add_argument("--baselines", type=str, nargs="*", default=None,
                   help="subset of B0..B7 (default: all)")
    p.add_argument("--device", type=str, default=None, help="cuda:0 / cpu (auto if unset)")
    p.add_argument("--out", type=str, default="fgd_cgu_report.json")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main():
    fgd = parse_fgd_args()

    # Build the OpenFGL-style argv consumed by config.py's argparse.
    sys.argv = [
        "run_fgd_cgu.py",
        "--scenario", "subgraph_fl",
        "--simulation_mode", "subgraph_fl_louvain",
        "--task", "node_cls",
        "--louvain_resolution", str(fgd.louvain_resolution),
        "--dataset", fgd.dataset,
        "--model", fgd.model,
        "--fl_algorithm", "fedgm",
        "--num_clients", str(fgd.num_clients),
        "--num_layers", str(fgd.num_layers),
        "--hid_dim", str(fgd.hid_dim),
        "--dropout", str(fgd.dropout),
        "--lr", str(fgd.lr),
        "--seed", str(fgd.seed),
        "--root", fgd.root,
        "--metrics", "accuracy",
        "--train_val_test", "default_split",
        "--evaluation_mode", "global_model_on_local_data",
    ]

    from config import args
    from utils.basic_utils import seed_everything
    if args.seed != 0:
        seed_everything(args.seed)

    if fgd.device is not None:
        device = torch.device(fgd.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[FGD-CGU] device={device}  dataset={fgd.dataset}  clients={fgd.num_clients}  "
          f"mode={'full' if fgd.full else 'smoke'}")

    from flcore.fgd_cgu.fgd_config import default_config, smoke_config
    cfg = default_config(forget_client_id=fgd.forget_client) if fgd.full \
        else smoke_config(forget_client_id=fgd.forget_client)

    from flcore.fgd_cgu.pipeline import run_full, print_report
    report = run_full(args, cfg, device, baselines_to_run=fgd.baselines,
                      verbose=not fgd.quiet)
    print_report(report)

    with open(fgd.out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[FGD-CGU] report written to {os.path.abspath(fgd.out)}")


if __name__ == "__main__":
    main()
