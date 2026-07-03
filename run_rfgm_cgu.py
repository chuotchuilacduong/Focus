"""Entry point for RF-GM-CGU (flow.md).

Examples
--------
Smoke run (fast) on Cora / 5 clients, forget client 0:

    G:/conda/envs/gfl/python.exe run_rfgm_cgu.py

Full-config class-forget of class 3 on CiteSeer:

    G:/conda/envs/gfl/python.exe run_rfgm_cgu.py --full --dataset CiteSeer \
        --scenario class_forget --forget_classes 3

Ablation A4 (retain-only, optimise X and Phi, no forget gradient):

    G:/conda/envs/gfl/python.exe run_rfgm_cgu.py --no_forget_gradient
"""
import argparse
import json
import os
import sys

import torch


def parse_args():
    p = argparse.ArgumentParser(description="RF-GM-CGU runner")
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
                   choices=["subgraph_fl_louvain", "subgraph_fl_label_skew"],
                   help="federated split mode for homogeneous subgraph FL")
    p.add_argument("--louvain_resolution", type=float, default=1.0)
    p.add_argument("--dirichlet_alpha", type=float, default=10.0,
                   help="Dirichlet alpha for label-skew split; smaller = more skewed")
    p.add_argument("--dirichlet_try_cnt", type=int, default=100)
    p.add_argument("--least_samples", type=int, default=5)
    # forget request
    p.add_argument("--scenario", type=str, default="full_client",
                   choices=["full_client", "class_forget", "partial_node", "partial_edge",
                            "subgraph"])
    p.add_argument("--forget_clients", type=int, nargs="*", default=[0])
    p.add_argument("--forget_classes", type=int, nargs="*", default=[])
    p.add_argument("--forget_nodes", type=str, default=None,
                   help='JSON {client_id: [node_ids]} for partial_node/edge')
    p.add_argument("--forget_subgraph", type=str, default=None,
                   help='JSON {client_id: {"seed": node_id, "hops": k}} for subgraph')
    # method / ablation switches
    p.add_argument("--full", action="store_true", help="use flow.md hyper-params (default: smoke)")
    p.add_argument("--no_optimize_X", action="store_true")
    p.add_argument("--no_optimize_Phi", action="store_true")
    p.add_argument("--no_forget_gradient", action="store_true")
    p.add_argument("--no_forget_exclusive", action="store_true")
    p.add_argument("--no_fresh_broadcast", action="store_true")
    p.add_argument("--broadcast_init", type=str, default="fresh",
                   choices=["fresh", "warm_start", "reuse_old"],
                   help="Stage-D model init: random fresh, fine-tune W_old, or reuse W_old")
    p.add_argument("--no_retrain_reference", action="store_true")
    p.add_argument("--no_mia", action="store_true",
                   help="skip confidence-attack MIA computation/reporting")
    p.add_argument("--rounds", type=int, default=None,
                   help="override Stage-C unlearning rounds")
    p.add_argument("--eval_every", type=int, default=None,
                   help="RA/FA/TA eval every k rounds (1=every round; 0=start/end only)")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out", type=str, default="rfgm_cgu_report.json")
    p.add_argument("--quiet", action="store_true")
    # wandb logging
    p.add_argument("--wandb", action="store_true", help="log this run to Weights & Biases")
    p.add_argument("--wandb_project", type=str, default="FGUL")
    p.add_argument("--wandb_entity", type=str, default=None)
    p.add_argument("--wandb_name", type=str, default=None)
    p.add_argument("--wandb_mode", type=str, default="offline",
                   choices=["online", "offline", "disabled"],
                   help="offline (default) logs to ./wandb and can be synced later")
    p.add_argument("--shared_axis", action="store_true",
                   help="log no_unlearn/RF-GM-CGU/retrain as 3 grouped runs on a shared round axis")
    p.add_argument("--pre_rounds", type=int, default=None,
                   help="flat no_unlearn segment length before forget (shared-axis figure)")
    return p.parse_args()


def main():
    a = parse_args()

    # Build the OpenFGL-style argv consumed by config.py's argparse.
    sys.argv = [
        "run_rfgm_cgu.py",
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
    print(f"[RF-GM-CGU] device={device}  dataset={a.dataset}  clients={a.num_clients}  "
          f"scenario={a.scenario}  mode={'full' if a.full else 'smoke'}")

    from flcore.rfgm_cgu.config import default_config, smoke_config
    broadcast_init = "reuse_old" if a.no_fresh_broadcast else a.broadcast_init
    overrides = dict(
        scenario=a.scenario,
        forget_clients=a.forget_clients,
        forget_classes=a.forget_classes,
        forget_nodes_by_client={int(k): v for k, v in json.loads(a.forget_nodes).items()}
        if a.forget_nodes else {},
        forget_subgraph={int(k): v for k, v in json.loads(a.forget_subgraph).items()}
        if a.forget_subgraph else {},
        optimize_X=not a.no_optimize_X,
        optimize_Phi=not a.no_optimize_Phi,
        use_forget_gradient=not a.no_forget_gradient,
        use_forget_exclusive_projection=not a.no_forget_exclusive,
        train_fresh_broadcast_model=not a.no_fresh_broadcast,
        broadcast_init=broadcast_init,
        compute_retrain_reference=not a.no_retrain_reference,
        compute_mia=not a.no_mia,
    )
    if a.rounds is not None:
        overrides["rounds"] = a.rounds
    if a.eval_every is not None:
        overrides["eval_every"] = a.eval_every
    if a.pre_rounds is not None:
        overrides["pre_rounds"] = a.pre_rounds
    if a.shared_axis and (a.eval_every is None or a.eval_every == 0):
        overrides["eval_every"] = 1  # shared-axis needs the RF-GM-CGU per-round trajectory
    cfg = default_config(**overrides) if a.full else smoke_config(**overrides)

    from flcore.rfgm_cgu.config import config_to_dict
    # single-run wandb logging is skipped in shared-axis mode (which makes its own 3 runs)
    wandb_run = None
    if a.wandb and not a.shared_axis:
        import wandb
        run_name = a.wandb_name or f"{a.dataset}-{a.scenario}-{'full' if a.full else 'smoke'}-s{a.seed}"
        wandb_run = wandb.init(
            project=a.wandb_project, entity=a.wandb_entity, name=run_name,
            mode=a.wandb_mode,
            config={**{k: v for k, v in vars(a).items() if not k.startswith("wandb")},
                    **config_to_dict(cfg), "device": str(device)},
        )

    from flcore.rfgm_cgu.pipeline import run, print_report, log_wandb_shared
    report = run(args, cfg, device, verbose=not a.quiet, wandb_run=wandb_run)
    print_report(report)

    with open(a.out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[RF-GM-CGU] report written to {os.path.abspath(a.out)}")

    if wandb_run is not None:
        import wandb
        artifact = wandb.Artifact(f"rfgm_report_{a.scenario}", type="report")
        artifact.add_file(os.path.abspath(a.out))
        wandb_run.log_artifact(artifact)
        wandb_run.finish()
        print(f"[RF-GM-CGU] wandb run logged ({a.wandb_mode}). "
              f"Sync offline runs with: wandb sync wandb/latest-run")

    if a.shared_axis and a.wandb:
        group = a.wandb_name or f"{a.dataset}-{a.scenario}-shared"
        log_wandb_shared(report, a.wandb_project, a.wandb_entity, group,
                         a.wandb_mode, cfg.pre_rounds)
        print(f"[RF-GM-CGU] shared-axis 3-run group '{group}' logged ({a.wandb_mode}).")


if __name__ == "__main__":
    main()
