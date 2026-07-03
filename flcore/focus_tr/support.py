"""Candidate edge supports (spec section 9).

C^{(0)} unions the persistent support with feature-similarity candidates and a few random
candidates (off-diagonal, symmetric).  C^{(1)} additionally adds similarity candidates over
the stage-1 and latest-C0 feature states.  All supports are finite and exclude the diagonal.
The new-edge logit prior is ``logit(p_min) - margin``.
"""
import math

import torch


def _zero_diag_sym(mask: torch.Tensor) -> torch.Tensor:
    mask = mask | mask.t()
    mask.fill_diagonal_(False)
    return mask


def similarity_candidates(features: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k cosine-nearest neighbours per node (symmetrised, no self-loop)."""
    B = features.size(0)
    out = torch.zeros(B, B, dtype=torch.bool, device=features.device)
    if k <= 0 or B <= 1:
        return out
    xn = torch.nn.functional.normalize(features, dim=1, eps=1e-12)
    sim = xn @ xn.t()
    sim.fill_diagonal_(float("-inf"))
    kk = min(k, B - 1)
    nbr = sim.topk(kk, dim=1).indices
    rows = torch.arange(B, device=features.device).unsqueeze(1).expand(-1, kk)
    out[rows.reshape(-1), nbr.reshape(-1)] = True
    return _zero_diag_sym(out)


def random_candidates(B: int, r: int, seed: int, device) -> torch.Tensor:
    out = torch.zeros(B, B, dtype=torch.bool, device=device)
    if r <= 0 or B <= 1:
        return out
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    for i in range(B):
        picks = torch.randperm(B, generator=g)[: r + 1].to(device)
        picks = picks[picks != i][:r]
        out[i, picks] = True
    return _zero_diag_sym(out)


def build_candidate_support(base_mask, features, similarity_count, random_count, seed):
    B = base_mask.size(0)
    c = base_mask.clone().bool()
    c = c | similarity_candidates(features, similarity_count)
    c = c | random_candidates(B, random_count, seed, base_mask.device)
    return _zero_diag_sym(c)


def build_expanded_support(base_mask, c0, stage1_features, latest_c0_features,
                           similarity_count, random_count, seed):
    """C^{(1)} = C^{(0)} | sim(X_feat^{(1)}) | sim(X_feat^{(3)}) | rand."""
    B = base_mask.size(0)
    c = c0.clone().bool()
    if stage1_features is not None:
        c = c | similarity_candidates(stage1_features, similarity_count)
    if latest_c0_features is not None:
        c = c | similarity_candidates(latest_c0_features, similarity_count)
    c = c | random_candidates(B, random_count, seed, base_mask.device)
    return _zero_diag_sym(c)


def off_edge_logit(p_min: float, margin: float) -> float:
    """l_off = logit(p_min) - m: a small prior so new candidates start near 'absent'."""
    return math.log(p_min / (1.0 - p_min)) - margin
