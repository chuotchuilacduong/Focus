"""Stable blockwise gradient distance D_tau (spec section 7).

One block per trainable GNN layer (its weight + bias grouped).  For block j with d_j
parameters and subvector v, the RMS scale is r_j(v) = ||v||_2 / sqrt(d_j).  A per-block
scale tau_{g,j} is estimated from the empirical distribution of the retained per-class
field magnitudes (quantile, floored at tau_min).  The smooth gate s_j decides, per block,
whether to match direction+magnitude to the target (active) or to drive the synthetic
gradient block toward zero (the target field is near-zero there).
"""
from typing import List

import torch


def block_vector(grad_list: List[torch.Tensor], block_idx: List[int]) -> torch.Tensor:
    return torch.cat([grad_list[i].reshape(-1) for i in block_idx])


def block_rms(vec: torch.Tensor) -> torch.Tensor:
    d = vec.numel()
    return vec.norm() / (d ** 0.5)


def estimate_block_thresholds(train_probes, blocks, cfg) -> List[float]:
    """tau_{g,j} = max(quantile_alpha({r_j(bar g_{R,c}^{(p,h)})}), tau_min)."""
    J = len(blocks)
    samples = [[] for _ in range(J)]
    for ckpt in train_probes:
        for c, g in ckpt.class_gradients.items():
            for j, block_idx in enumerate(blocks):
                samples[j].append(block_rms(block_vector(g, block_idx)).item())
    tau = []
    for j in range(J):
        if samples[j]:
            q = torch.quantile(torch.tensor(samples[j]), cfg.grad_scale_quantile).item()
        else:
            q = cfg.grad_scale_min
        tau.append(max(q, cfg.grad_scale_min))
    return tau


def d_tau(g: List[torch.Tensor], h: List[torch.Tensor], blocks, tau, cfg,
          eps: float = 1e-12) -> torch.Tensor:
    """D_tau(g, h): g is the differentiable synthetic gradient, h the detached target.

    Returns a scalar tensor (averaged over blocks).
    """
    total = None
    J = len(blocks)
    for j, block_idx in enumerate(blocks):
        gj = block_vector(g, block_idx)
        hj = block_vector(h, block_idx)
        dj = gj.numel()
        tau_j = tau[j]

        r_h_sq = (hj.norm() ** 2) / dj                       # r_j(h)^2
        s_j = r_h_sq / (r_h_sq + tau_j ** 2 + eps)           # smooth gate (detached target)
        s_j = s_j.detach()

        cos = torch.dot(gj, hj) / (gj.norm() * hj.norm() + eps)
        mag = ((gj - hj).norm() ** 2 / dj) / max(r_h_sq.item(), tau_j ** 2)
        d_active = (1.0 - cos) + cfg.lambda_magnitude * mag

        d_zero = cfg.lambda_zero_target * ((gj.norm() ** 2 / dj) / (tau_j ** 2))

        contrib = s_j * d_active + (1.0 - s_j) * d_zero
        total = contrib if total is None else total + contrib
    return total / J


@torch.no_grad()
def d_tau_eval(g: List[torch.Tensor], h: List[torch.Tensor], blocks, tau, cfg,
               eps: float = 1e-12) -> float:
    """Non-differentiable D_tau for calibration / logging."""
    return float(d_tau(g, h, blocks, tau, cfg, eps).item())
