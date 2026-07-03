"""Deterministic degree-capped materialization (spec section 16).

Score s_ij = (sigma(L_ij) + sigma(L_ji)) / 2.  An undirected candidate is eligible iff
s_ij >= p_min.  Eligible edges are added greedily in order of (decreasing score; persistent
edge first only on score ties; increasing node indices), skipping any edge that would push
either endpoint past the degree cap.  Below-threshold edges are never forced.
"""
import torch


def materialize_degree_capped(logits, candidate_mask, base_mask, p_min, max_degree,
                              tie_tolerance):
    B = logits.size(0)
    device = logits.device
    prob = torch.sigmoid(logits)
    score = 0.5 * (prob + prob.t())

    iu, ju = torch.triu_indices(B, B, offset=1, device=device)
    cand = candidate_mask[iu, ju]
    iu, ju = iu[cand], ju[cand]
    s = score[iu, ju]

    elig = s >= p_min
    iu, ju, s = iu[elig], ju[elig], s[elig]
    persistent = base_mask[iu, ju]

    if tie_tolerance and tie_tolerance > 0:
        bucket = torch.round(s / tie_tolerance)
    else:
        bucket = s

    iu_l, ju_l = iu.tolist(), ju.tolist()
    b_l, p_l = bucket.tolist(), persistent.tolist()
    order = sorted(range(len(iu_l)),
                   key=lambda t: (-b_l[t], 0 if p_l[t] else 1, iu_l[t], ju_l[t]))

    deg = torch.zeros(B, dtype=torch.long)
    mask = torch.zeros(B, B, dtype=torch.bool, device=device)
    edges = []
    for t in order:
        i, j = iu_l[t], ju_l[t]
        if deg[i] < max_degree and deg[j] < max_degree:
            mask[i, j] = True
            mask[j, i] = True
            deg[i] += 1
            deg[j] += 1
            edges.append((i, j))

    if edges:
        edge_t = torch.tensor(edges, dtype=torch.long, device=device)
    else:
        edge_t = torch.zeros(0, 2, dtype=torch.long, device=device)
    return mask, edge_t


def degree_stats(mask: torch.Tensor):
    deg = mask.sum(dim=1)
    B = mask.size(0)
    isolated = int((deg == 0).sum())
    return {
        "isolated_fraction": isolated / max(1, B),
        "max_degree": int(deg.max().item()) if B > 0 else 0,
        "mean_degree": float(deg.float().mean().item()) if B > 0 else 0.0,
    }
