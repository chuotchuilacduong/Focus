"""Bootstrap / reconstruct the persistent fused condensed graph S_b = (X_b, L_b, M_b, Y_b).

The FOCUS-TR spec assumes S_b already exists.  We build it once from a set of clients with
the same machinery used during unlearning: condense each client into a teacher, fuse the
teacher features/labels, then learn a sparse topology by matching the federation training
field and materializing a degree-capped graph.  Restricting the client set to the retained
clients gives the reconstruction fallback (spec sections 4 / 11).

Features are kept fixed at the fused teacher features during bootstrap; only the topology
logits are learned (a dense symmetric parameter restricted to the candidate support -- the
low-rank adapters are an unlearning-time device, not needed to seed the graph).
"""
import torch
import torch.nn as nn

from flcore.fgd_cgu.alg0_condense import local_condense_client
from utils.fgd_gnn_utils import make_model, normalized_adj

from .types import PersistentGraphState
from .class_stats import compute_retained_class_statistics
from .probes import (
    build_retained_clients, collect_retained_trajectories, param_blocks,
)
from .distance import estimate_block_thresholds
from .field import build_probe_models, FieldContext
from .sampling import build_field_sampler
from .support import build_candidate_support
from .materialize import materialize_degree_capped


def build_persistent_graph(client_data, num_feats, num_classes, args, cfg, device,
                           seed, verbose=False):
    # 1. condense each client into a teacher and fuse.
    x_blocks, y_blocks = [], []
    for c in client_data:
        if verbose:
            print(f"[FOCUS-setup] condensing client {c.client_id} "
                  f"(train nodes={int(c.train_mask.sum())})")
        S = local_condense_client(c, num_feats, num_classes, args, cfg, device, verbose=False)
        x_blocks.append(S.x.detach())
        y_blocks.append(S.y.detach())
    X = torch.cat(x_blocks, dim=0)
    Y = torch.cat(y_blocks, dim=0)
    B = X.size(0)

    # 2. retained-field probes over these clients (all treated as retained for the bootstrap).
    retained = build_retained_clients(client_data, num_classes, device)
    stats = compute_retained_class_statistics(retained, Y, num_classes)
    probes = collect_retained_trajectories(
        retained, stats, num_feats, num_classes, args, cfg, device,
        cfg.num_train_trajectories, cfg.train_horizon, seed)

    blocks = param_blocks(make_model(num_feats, num_classes, args, device))
    tau = estimate_block_thresholds(probes, blocks, cfg)
    probe_models = build_probe_models(probes, num_feats, num_classes, args, device)
    sampler = build_field_sampler(probes, stats, cfg)
    ctx = FieldContext(probe_models, probes, sampler, blocks, tau, Y, cfg)

    # 3. candidate support over fused features (no persistent edges yet).
    empty_mask = torch.zeros(B, B, dtype=torch.bool, device=device)
    C = build_candidate_support(empty_mask, X, cfg.init_sim_candidates,
                                cfg.init_random_candidates, seed)

    # 4. learn a sparse topology by field matching (features fixed at fused teachers).
    #    Seed the candidate logits from feature similarity so that genuinely similar pairs
    #    start above p_min (an empty all-l_off init never lifts edges over the threshold
    #    under the weak topology field signal, yielding a degenerate edgeless graph).
    with torch.no_grad():
        xn = torch.nn.functional.normalize(X.detach(), dim=1, eps=1e-12)
        sim = xn @ xn.t()
        L0 = C.float() * (2.0 * sim)
        L0 = 0.5 * (L0 + L0.t())
    L = nn.Parameter(L0.clone())
    opt = torch.optim.Adam([L], lr=cfg.init_match_lr)
    Xc = X.detach()
    for step in range(cfg.init_match_steps):
        opt.zero_grad()
        Lsym = 0.5 * (L + L.t())
        A = C.float() * torch.sigmoid(Lsym)
        adj_norm = normalized_adj(A)
        floss, n = ctx.sampled_loss(Xc, adj_norm)
        if floss is None:
            break
        loss = floss + 1e-4 * (C.float() * Lsym).pow(2).sum()
        loss.backward()
        opt.step()
        if verbose and step % max(1, cfg.init_match_steps // 5) == 0:
            print(f"[FOCUS-setup] topology match step {step} field {float(floss.item()):.4f}")

    # 5. materialize a degree-capped persistent graph.
    with torch.no_grad():
        Lsym = 0.5 * (L + L.t())
        mask, _ = materialize_degree_capped(
            Lsym, C, empty_mask, cfg.p_min, cfg.max_degree, cfg.tie_tolerance)
        L_final = mask.float() * torch.clamp(Lsym, -cfg.logit_clip, cfg.logit_clip)

    state = PersistentGraphState(
        x=X.detach().clone(),
        logits=L_final.detach().clone(),
        mask=mask.detach().clone(),
        labels=Y.detach().clone(),
        version=0,
    )
    state.check_invariants()
    return state
