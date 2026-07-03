"""FOCUS-TR configuration (spec section 3).

One immutable config per experiment.  ``default_config`` mirrors the example YAML in the
spec; ``smoke_config`` shrinks iteration / trajectory counts so the full Gamma1..Gamma4
ladder + reconstruction fallback + fresh-model training runs in seconds on Cora/5 clients
for end-to-end verification.

The four-tuples (``soft_steps``, ``graph_lr``, ``lambda_*`` schedules, ...) are indexed by
stage s in {0,1,2,3} == {Gamma1, Gamma2, Gamma3, Gamma4}.
"""
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class FocusTRConfig:
    # ---- forget request -----------------------------------------------------------
    forget_clients: Tuple[int, ...] = (0,)

    # ---- probe trajectories (spec 3 / 6) ------------------------------------------
    num_train_trajectories: int = 4
    train_horizon: int = 5
    num_anchor_cal_trajectories: int = 2
    num_fresh_cal_trajectories_per_stage: int = 2
    num_audit_trajectories: int = 4

    # ---- probe optimizer ----------------------------------------------------------
    probe_optimizer: str = "sgd"
    probe_lr: float = 0.01
    probe_momentum: float = 0.0
    probe_weight_decay: float = 5e-4
    probe_grad_clip: Optional[float] = None

    # ---- low-rank adapters --------------------------------------------------------
    feature_rank: int = 4
    topology_factor_rank: int = 4
    feature_init_std: float = 0.01
    topology_init_std: float = 0.01

    # ---- candidate support --------------------------------------------------------
    sim_candidates_c0: int = 4
    random_candidates_c0: int = 2
    sim_candidates_c1: int = 8
    random_candidates_c1: int = 4
    p_min: float = 0.10
    off_logit_margin: float = 1.0

    # ---- materialization ----------------------------------------------------------
    max_degree: int = 8
    tie_tolerance: float = 1e-8
    max_isolated_fraction: float = 0.05
    logit_clip: float = 8.0

    # ---- stage optimization (per-stage 4-tuples) ----------------------------------
    soft_steps: Tuple[int, int, int, int] = (100, 150, 200, 250)
    refinement_steps: Tuple[int, int, int, int] = (30, 40, 50, 60)
    graph_lr: Tuple[float, float, float, float] = (0.01, 0.01, 0.005, 0.005)
    refinement_lr: Tuple[float, float, float, float] = (0.005, 0.005, 0.002, 0.002)
    tuple_batch_size: int = 4

    # ---- rare-class sampling ------------------------------------------------------
    rare_sampling_mix: float = 0.10

    # ---- gradient distance D_tau --------------------------------------------------
    grad_scale_quantile: float = 0.5
    grad_scale_min: float = 1e-6
    lambda_magnitude: float = 1.0
    lambda_zero_target: float = 1.0

    # ---- trust schedules (per-stage 4-tuples) -------------------------------------
    lambda_x: Tuple[float, float, float, float] = (1.0, 1.0, 0.5, 0.25)
    lambda_l: Tuple[float, float, float, float] = (0.0, 1.0, 0.5, 0.25)
    lambda_degree: Tuple[float, float, float, float] = (0.0, 1.0, 0.5, 0.25)
    lambda_continuity: Tuple[float, float, float, float] = (0.0, 1.0, 0.75, 0.50)
    lambda_factor: float = 1e-4
    lambda_sparse_edge: Tuple[float, float, float, float] = (0.0, 1e-3, 5e-4, 2.5e-4)
    lambda_refine_degree: Tuple[float, float, float, float] = (0.0, 0.5, 0.25, 0.10)
    edge_penalty_warmup_fraction: Tuple[float, float, float, float] = (0.0, 0.3, 0.3, 0.3)

    # ---- calibration thresholds ---------------------------------------------------
    global_field_threshold: float = 0.5
    class_field_thresholds: Dict[int, float] = field(default_factory=dict)
    default_class_field_threshold: float = 0.7
    rollout_threshold: float = 1.0
    anchor_required: bool = True

    # ---- sequential rebase --------------------------------------------------------
    max_fast_requests_before_rebase: int = 5
    max_feature_drift: float = 0.30
    max_adjacency_drift: float = 0.30
    max_support_drift: float = 0.50

    # ---- initial persistent graph construction (FOCUS bootstrap) ------------------
    # The spec assumes S_b already exists.  We build it once from ALL clients by the
    # same condense -> fuse -> field-match -> materialize machinery, restricted to a
    # no-forget request.  These control that bootstrap.
    E_client_condense: int = 300
    syn_nodes_per_class: int = 10
    lr_condense: float = 1e-2
    init_match_steps: int = 200
    init_match_lr: float = 1e-2
    init_sim_candidates: int = 6
    init_random_candidates: int = 2

    # ---- fresh model training (spec 21) -------------------------------------------
    fresh_model_epochs: int = 200
    fresh_model_lr: float = 1e-2
    fresh_model_weight_decay: float = 5e-4

    # ---- evaluation / reporting ---------------------------------------------------
    # (the retrain baseline is an independent algorithm: run_retrain.py --style field_match)
    compute_mia: bool = True
    run_audit: bool = True


def default_config(**overrides) -> FocusTRConfig:
    return replace(FocusTRConfig(), **overrides) if overrides else FocusTRConfig()


def smoke_config(**overrides) -> FocusTRConfig:
    base = FocusTRConfig(
        num_train_trajectories=2,
        train_horizon=3,
        num_anchor_cal_trajectories=1,
        num_fresh_cal_trajectories_per_stage=1,
        num_audit_trajectories=2,
        feature_rank=2,
        topology_factor_rank=2,
        sim_candidates_c0=3,
        random_candidates_c0=1,
        sim_candidates_c1=4,
        random_candidates_c1=2,
        soft_steps=(30, 40, 50, 60),
        refinement_steps=(10, 12, 15, 18),
        E_client_condense=30,
        syn_nodes_per_class=4,
        init_match_steps=25,
        init_sim_candidates=4,
        fresh_model_epochs=60,
        # smoke thresholds are intentionally loose so the fast path can demonstrably
        # accept; tighten with --full for the real acceptance gates.
        global_field_threshold=1.0,
        default_class_field_threshold=1.2,
        rollout_threshold=4.0,
    )
    return replace(base, **overrides) if overrides else base


def config_to_dict(cfg: FocusTRConfig) -> dict:
    return asdict(cfg)
