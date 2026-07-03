"""RF-GM-CGU hyper-parameters (flow.md section 12).

``default_config`` mirrors the flow.md ``optimization`` / ``unlearning`` /
``broadcast_training`` blocks; ``smoke_config`` shrinks iteration counts so the whole
A->D flow runs in seconds for end-to-end verification.

The ``optimize_X`` / ``optimize_Phi`` / ``use_forget_gradient`` /
``use_forget_exclusive_projection`` / ``train_fresh_broadcast_model`` flags select the
ablation variants A0..A6 (flow.md section 18) and baselines (section 17).
"""
from dataclasses import dataclass, field, asdict
from typing import List, Dict


@dataclass
class RFGMConfig:
    # ---- forget request (flow.md sections 3,12) ----------------------------------
    scenario: str = "full_client"          # full_client | class_forget | partial_node | subgraph
    forget_clients: List[int] = field(default_factory=lambda: [0])
    forget_nodes_by_client: Dict[int, list] = field(default_factory=dict)
    forget_classes: List[int] = field(default_factory=list)
    # subgraph scenario: {client_id: {"seed": node_id, "hops": k}} -> k-hop ego subgraph
    forget_subgraph: Dict[int, dict] = field(default_factory=dict)
    l_hop_context: int = 2

    # ---- Stage A: FedGM-style training -------------------------------------------
    E_client_condense: int = 300           # client local condensation steps (Alg0)
    syn_nodes_per_class: int = 10          # synthetic nodes per class per client teacher
    lr_condense: float = 1e-2
    E_server_graph: int = 200              # server graph gradient-matching steps (Stage A.4)
    lr_server_graph: float = 1e-2

    # ---- Stage C: retain-forget graph repair (flow.md section 9) -----------------
    rounds: int = 50                       # T_unlearn
    distance: str = "cosine"
    lambda_f: float = 1.0
    tau: float = 0.0
    beta_x: float = 0.01
    beta_a: float = 0.01
    rho: float = 0.001
    eta_x: float = 0.01
    eta_phi: float = 0.002
    update_phi_every: int = 5
    gradient_clip_norm: float = 5.0
    normalize_gradients: bool = True
    omega: str = "sparsity_l1"             # sparsity_l1 | feature_smoothing

    # ---- Stage D: broadcast model repair/materialization ------------------------
    # fresh: random init -> train on S_u; warm_start: W_old -> fine-tune on S_u;
    # reuse_old: deploy W_old unchanged (ablation).
    broadcast_init: str = "fresh"
    broadcast_epochs: int = 200
    broadcast_lr: float = 1e-2
    broadcast_weight_decay: float = 5e-4

    # ---- ablation / baseline switches (flow.md sections 17-18) -------------------
    optimize_X: bool = True
    optimize_Phi: bool = True
    use_forget_gradient: bool = True
    use_forget_exclusive_projection: bool = True
    train_fresh_broadcast_model: bool = True

    # ---- evaluation --------------------------------------------------------------
    eval_every: int = 0                    # RA/FA/TA eval: 0 = start/end only; 1 = every round; k = every k
    pre_rounds: int = 10                   # shared-axis figure: flat no_unlearn segment before forget
    log_grad_divergence: bool = True       # per-round retain/forget client gradient cosine
    compute_retrain_reference: bool = True
    compute_mia: bool = True
    seed_psi_offset: int = 0               # added to round index when seeding psi_t


def default_config(**overrides) -> RFGMConfig:
    cfg = RFGMConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def smoke_config(**overrides) -> RFGMConfig:
    cfg = RFGMConfig(
        E_client_condense=30,
        syn_nodes_per_class=4,
        E_server_graph=25,
        rounds=15,
        broadcast_epochs=60,
        eval_every=5,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def config_to_dict(cfg: RFGMConfig) -> dict:
    return asdict(cfg)
