"""Low-rank feature/topology adapters, stage-base logits and the soft graph
(spec sections 10-12, 19).

A stage runtime carries the persistent graph (fixed), the stage candidate support C^{(s)},
the stage-base logits ``L_bar_s`` (old logits on old candidates, ``l_off`` on freshly
enabled candidates) and the trainable adapters:

* feature: ``Delta X = U_X V_X`` with ``U_X ~ N(0, sigma_X^2)``, ``V_X = 0`` (asymmetric
  zero-product init -> Delta X = 0 but gradient is non-zero);
* topology: ``Delta L = C^{(s)} (1-I) sym(U_A V_A^T)`` with ``U_A ~ N(0, sigma_A^2)``,
  ``V_A = 0``.

Stage 1 (``stage_index == 0``) is strictly feature-only: the adjacency equals the
persistent adjacency and no topology parameter exists.
"""
import torch
import torch.nn as nn

from utils.fgd_gnn_utils import normalized_adj
from .support import off_edge_logit


class StageRuntime:
    def __init__(self, persistent, stage_index, candidate_mask, stage_base_logits,
                 feature_rank, topology_rank, cfg, device):
        self.persistent = persistent          # PersistentGraphState (fixed during stage)
        self.stage_index = stage_index
        self.feature_only = (stage_index == 0)
        self.candidate_mask = candidate_mask.bool()
        self.stage_base_logits = stage_base_logits
        self.feature_rank = feature_rank
        self.topology_rank = topology_rank
        self.cfg = cfg
        self.device = device

        B, d = persistent.x.shape
        std_x, std_a = cfg.feature_init_std, cfg.topology_init_std
        # feature adapter (asymmetric zero-product init)
        self.ux = nn.Parameter(torch.randn(B, feature_rank, device=device) * std_x)
        self.vx = nn.Parameter(torch.zeros(feature_rank, d, device=device))
        # topology adapter (only used for stage >= 1)
        if self.feature_only:
            self.ua = None
            self.va = None
        else:
            self.ua = nn.Parameter(torch.randn(B, topology_rank, device=device) * std_a)
            self.va = nn.Parameter(torch.zeros(topology_rank, B, device=device))

    # -- parameter groups ----------------------------------------------------------
    def feature_params(self):
        return [self.ux, self.vx]

    def topology_params(self):
        return [] if self.feature_only else [self.ua, self.va]

    # -- graph pieces --------------------------------------------------------------
    def delta_x(self):
        return self.ux @ self.vx

    def features(self):
        return self.persistent.x + self.delta_x()

    def delta_l(self):
        if self.feature_only:
            return torch.zeros_like(self.stage_base_logits)
        P = self.ua @ self.va
        sym = 0.5 * (P + P.t())
        cmask = self.candidate_mask.float()
        eye = torch.eye(sym.size(0), device=sym.device)
        return cmask * (1.0 - eye) * sym

    def soft_logits(self):
        return self.stage_base_logits + self.delta_l()

    def soft_adjacency(self):
        """A_s^soft: persistent (fixed) for stage 1; C^{(s)} * sigmoid(L_s) otherwise."""
        if self.feature_only:
            return self.persistent.adjacency().detach()
        return self.candidate_mask.float() * torch.sigmoid(self.soft_logits())

    def soft_adj_norm(self):
        return normalized_adj(self.soft_adjacency())

    @torch.no_grad()
    def soft_features_detached(self):
        return self.features().detach().clone()


def make_stage_base_logits(persistent, candidate_mask, cfg):
    """L_bar_s: persistent logits on persistent support, l_off on newly enabled candidates."""
    l_off = off_edge_logit(cfg.p_min, cfg.off_logit_margin)
    base = torch.full_like(persistent.logits, float(l_off))
    base[persistent.mask] = persistent.logits[persistent.mask]
    base = base * candidate_mask.float()          # zero outside the candidate support
    # keep persistent on-support values even if (defensively) outside candidate mask
    base[persistent.mask] = persistent.logits[persistent.mask]
    return 0.5 * (base + base.t())


# --------------------------------------------------------------------------------------
# rank expansion (spec 19, stage 2 -> 3): preserve the current products by zero-padding
# new V rows while appending random U columns (asymmetric, so gradients are non-zero).
# --------------------------------------------------------------------------------------
def _expand_factor_pair(u, v, extra_rank, std, device):
    B = u.size(0)
    d = v.size(1)
    new_u = torch.cat([u.detach(), torch.randn(B, extra_rank, device=device) * std], dim=1)
    new_v = torch.cat([v.detach(), torch.zeros(extra_rank, d, device=device)], dim=0)
    return nn.Parameter(new_u), nn.Parameter(new_v)


def expand_ranks(runtime, new_feature_rank, new_topology_rank, cfg):
    """In place: grow feature and topology ranks, preserving U V products."""
    if new_feature_rank > runtime.feature_rank:
        runtime.ux, runtime.vx = _expand_factor_pair(
            runtime.ux, runtime.vx, new_feature_rank - runtime.feature_rank,
            cfg.feature_init_std, runtime.device)
        runtime.feature_rank = new_feature_rank
    if not runtime.feature_only and new_topology_rank > runtime.topology_rank:
        runtime.ua, runtime.va = _expand_factor_pair(
            runtime.ua, runtime.va, new_topology_rank - runtime.topology_rank,
            cfg.topology_init_std, runtime.device)
        runtime.topology_rank = new_topology_rank
