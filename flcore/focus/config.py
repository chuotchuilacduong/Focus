"""Focus (FOCUS-TR v2) configuration.

One immutable config per experiment.  ``default_config`` uses the paper defaults from the
hyperparameter table (algorithm md, section 16); ``smoke_config`` shrinks probe / condense /
refinement counts so a full end-to-end run finishes in seconds on Cora / 5 clients.
"""
from dataclasses import dataclass, asdict, replace
from typing import Tuple


@dataclass(frozen=True)
class FocusConfig:
    # ---- forget request -----------------------------------------------------------
    forget_clients: Tuple[int, ...] = (0,)

    # ---- fixed propagation operator (section 1) -----------------------------------
    K: int = 2                       # propagation hops
    prop_eps: float = 1e-8           # cos_epsilon floor

    # ---- distribution statistics (section 4) --------------------------------------
    gamma: float = 0.1               # diagonal covariance shrinkage
    var_floor: float = 1e-4          # floor on the (shrunk) diagonal variance

    # ---- budget assignment (section 5) --------------------------------------------
    tau_Q: float = 0.05              # Sinkhorn entropy
    lambda_switch_frac: float = 0.1  # label-switch cost = median(base D) * this
    sinkhorn_iters: int = 200

    # ---- keep / transfer / reset (section 6) --------------------------------------
    tau_q: float = 0.6               # confidence floor
    tau_F: float = 0.0               # forget-dominance keep margin
    tau_F_strong: float = 0.2        # strong-dominance forced-reset margin
    reset_init: str = "bank"         # "bank": copy retained condensed features; "gaussian": md section 6
    reset_bank_noise: float = 0.05   # noise scale (in per-dim sigma) added to bank-copied features

    # ---- candidate topology (section 7) -------------------------------------------
    knn_k: int = 5                   # kNN degree in concatenated multi-hop space
    class_k: int = 5                 # top-k compatible neighbours per node (class mask)
    p_reset: float = 0.3             # reinit probability for reset-incident edges
    p_new: float = 0.1               # init probability for new candidate edges
    logit_clip: float = 8.0

    # ---- probe trajectory / gradient oracle (section 2) ---------------------------
    num_probes: int = 8              # P
    horizon: int = 10                # H
    probe_lr: float = 0.05
    probe_momentum: float = 0.0
    probe_weight_decay: float = 5e-4
    delta_R: float = 1e-3            # retained-signal floor (relative)
    delta_F: float = 1e-3            # forget-residual floor (relative)

    # ---- conflict QP (section 9, Lemma 2) -----------------------------------------
    m_F: float = 0.1                 # conflict margin
    lambda_xi: float = 10.0          # slack penalty (retention<->forgetting dial)
    kappa_d: float = 2.0             # target-norm cap

    # ---- unified refinement objective (sections 10-13) ----------------------------
    lambda_mag: float = 0.1          # magnitude term inside the gradient distance D
    lambda_dist: float = 1.0
    lambda_cov: float = 0.1
    lambda_inter: float = 0.1
    lambda_deg: float = 1e-3         # degree-variance structural prior
    lambda_sp: float = 1e-3          # ||A||_1 sparsity
    field_samples_per_step: int = 8  # (p,h,c) tuples matched per optimization step

    refine_steps_phase1: int = 150
    refine_steps_phase2: int = 80
    refine_lr: float = 1e-2

    # ---- materialization ----------------------------------------------------------
    max_degree: int = 8
    p_min: float = 0.10

    # ---- per-client condensation (bank build) -------------------------------------
    syn_nodes_per_class: int = 10
    E_client_condense: int = 300
    lr_condense: float = 1e-2

    # ---- fresh model training (Part IV) -------------------------------------------
    fresh_model_epochs: int = 200
    fresh_model_lr: float = 1e-2
    fresh_model_weight_decay: float = 5e-4

    # ---- acceptance gate ------------------------------------------------------------
    # After refinement, compare the refined graph against a retained-bank reconstruction
    # on retained-client validation data and commit whichever trains the better model.
    gate_enabled: bool = True

    # ---- evaluation / reporting ---------------------------------------------------
    # (the retrain baseline is an independent algorithm: run_retrain.py)
    compute_mia: bool = True


def default_config(**overrides) -> FocusConfig:
    return replace(FocusConfig(), **overrides) if overrides else FocusConfig()


def smoke_config(**overrides) -> FocusConfig:
    base = FocusConfig(
        K=2,
        num_probes=2,
        horizon=3,
        field_samples_per_step=6,
        refine_steps_phase1=40,
        refine_steps_phase2=25,
        syn_nodes_per_class=4,
        E_client_condense=30,
        fresh_model_epochs=60,
    )
    return replace(base, **overrides) if overrides else base


def config_to_dict(cfg: FocusConfig) -> dict:
    return asdict(cfg)
