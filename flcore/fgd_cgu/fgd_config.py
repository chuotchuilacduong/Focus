"""FGD-CGU hyper-parameters (README section 12).

`default_config()` returns the first-prototype values from the README.  `smoke_config()`
returns drastically reduced iteration counts so the whole sequential pipeline runs in
seconds for end-to-end verification.
"""
from dataclasses import dataclass, asdict


@dataclass
class FGDConfig:
    # iteration counts
    E_client_condense: int = 500     # Algorithm 0
    R_fl_training: int = 50          # Algorithm 1
    E_server_graph: int = 300        # Algorithm 2
    E_gamma: int = 50                # Algorithm 3 step 2
    E_graph_unlearn: int = 100       # Algorithm 3 step 5
    Q_weight_refresh: int = 20       # Algorithm 4
    E_local: int = 10                # local epochs per FL round (Alg 1 / 4)

    # learning rates
    lr_condense: float = 1e-2
    lr_local: float = 1e-2
    lr_server_graph: float = 1e-2
    lr_gamma: float = 1e-2
    lr_graph_unlearn: float = 1e-3
    lr_local_refresh: float = 1e-2

    # method params
    kappa: float = 0.3
    M_batch: int = 3                 # theta checkpoints sampled per server step
    num_checkpoints: int = 5         # theta_hist size saved during Algorithm 1
    syn_nodes_per_class: int = 10    # synthetic nodes per class (Algorithm 0)
    server_nodes_per_class: int = 10 # synthetic nodes per class (server graph)
    eps: float = 1e-8                # epsilon in FOUL target denominator

    # model used to (re)train a downstream GCN on a condensed graph for evaluation
    eval_train_iters: int = 300

    forget_client_id: int = 0        # which client requests unlearning


def default_config(**overrides) -> FGDConfig:
    cfg = FGDConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def smoke_config(**overrides) -> FGDConfig:
    cfg = FGDConfig(
        E_client_condense=30,
        R_fl_training=8,
        E_server_graph=30,
        E_gamma=20,
        E_graph_unlearn=20,
        Q_weight_refresh=5,
        E_local=5,
        num_checkpoints=3,
        syn_nodes_per_class=4,
        server_nodes_per_class=4,
        eval_train_iters=60,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def config_to_dict(cfg: FGDConfig) -> dict:
    return asdict(cfg)
