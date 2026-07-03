"""Stage A server-graph training and Stage C retain-forget graph repair (flow.md 9-11).

The repair loop is the heart of RF-GM-CGU.  Each round samples a fresh gradient-lens GNN
psi_t, gathers count-weighted retain / forget client gradients, extracts the forget-
exclusive component, computes the server graph's class-wise synthetic gradients, and
takes a step on::

    L_CGU = sum_c D(g^S_c, g^R_c)
          + lambda_f * sum_c relu(cos(g^S_c, g^F_ex_c) - tau)
          + beta_x * ||X' - X'_anchor||_2^2
          + beta_a * ||A'_Phi - A'_anchor||_F^2
          + rho   * Omega(A'_Phi)

X' is updated every round, Phi every ``update_phi_every`` rounds (flow.md 9.2).
"""
import torch
import torch.nn.functional as F

from utils.fgd_gnn_utils import (
    make_model, build_adj_from_mlp, normalized_adj, grad_distance, flatten_grads,
)
from flcore.fedgm.utils import feature_smoothing
from flcore.rfgm_cgu.gradients import (
    client_gradients, aggregate_gradients, forget_exclusive, server_class_gradients,
    client_full_gradient,
)


def _omega(adj: torch.Tensor, x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "sparsity_l1":
        return adj.abs().mean()
    if kind == "feature_smoothing":
        return feature_smoothing(adj, x)
    return adj.new_zeros(())


def _cos(a, b, eps=1e-12):
    return F.cosine_similarity(a, b, dim=0, eps=eps)


def gradient_divergence(psi, splits, clients, forget_ids):
    """Mean cosine between the global (count-weighted aggregate) gradient and each
    client's full-data gradient, averaged over retain vs forget clients.

    Returns (cos_retain, cos_forget, gap=cos_retain-cos_forget).  Forget clients should
    diverge from the global consensus (lower cosine) -> positive gap.
    """
    grads, counts = {}, {}
    for s, c in zip(splits, clients):
        tidx = c.train_mask.nonzero().view(-1)
        if tidx.numel() == 0:
            continue
        grads[c.client_id] = client_full_gradient(psi, s.x, s.forget_adj_norm, s.y, tidx)
        counts[c.client_id] = float(tidx.numel())
    if not grads:
        return float("nan"), float("nan"), float("nan")
    total = sum(counts.values())
    g_global = sum((counts[k] / total) * g for k, g in grads.items())
    r_cos, f_cos = [], []
    for k, g in grads.items():
        cs = float(_cos(g, g_global))
        (f_cos if k in forget_ids else r_cos).append(cs)
    mr = sum(r_cos) / len(r_cos) if r_cos else float("nan")
    mf = sum(f_cos) / len(f_cos) if f_cos else float("nan")
    gap = (mr - mf) if (r_cos and f_cos) else float("nan")
    return mr, mf, gap


def _psi(fed_data, args, device, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    m = make_model(fed_data.num_feats, fed_data.num_classes, args, device)
    m.train()
    return m


# --------------------------------------------------------------------------------------
# Stage A.4: optimise S_g to match the aggregated all-client gradients
# --------------------------------------------------------------------------------------
def train_server_graph(sg, full_splits, fed_data, args, cfg, device, verbose=False):
    """Gradient-match S_g against the all-client (no-forget) class gradients."""
    num_classes = fed_data.num_classes
    params = [sg.x] + list(sg.phi.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=cfg.lr_server_graph)

    for step in range(cfg.E_server_graph):
        psi = _psi(fed_data, args, device)
        packets = [client_gradients(psi, s, num_classes) for s in full_splits]
        g_all_c, _ = aggregate_gradients(packets, num_classes)
        adj_norm = normalized_adj(build_adj_from_mlp(sg.x, sg.phi))
        g_S_c = server_class_gradients(psi, sg.x, sg.y, adj_norm, num_classes, create_graph=True)

        loss = sg.x.new_zeros(())
        n = 0
        for c, gS in g_S_c.items():
            if c in g_all_c:
                loss = loss + grad_distance(gS, g_all_c[c])
                n += 1
        if n == 0:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose and step % max(1, cfg.E_server_graph // 5) == 0:
            print(f"  [StageA/server-graph] step {step} loss {loss.item():.4f}")
    return sg


# --------------------------------------------------------------------------------------
# Stage C: retain-forget graph repair
# --------------------------------------------------------------------------------------
def retain_forget_repair(sg_u, splits, X_anchor, A_anchor, fed_data, args, cfg, device,
                         eval_fn=None, verbose=False):
    """Repair S_u in place.  Returns (sg_u, per_round_logs)."""
    num_classes = fed_data.num_classes
    sg_u.x.requires_grad_(cfg.optimize_X)
    for p in sg_u.phi.parameters():
        p.requires_grad_(cfg.optimize_Phi)

    opt_x = torch.optim.Adam([sg_u.x], lr=cfg.eta_x) if cfg.optimize_X else None
    opt_phi = torch.optim.Adam(list(sg_u.phi.parameters()), lr=cfg.eta_phi) \
        if cfg.optimize_Phi else None

    x_anchor_norm = X_anchor.norm() + 1e-12
    a_anchor_norm = A_anchor.norm() + 1e-12
    forget_ids = {s.client_id for s in splits if s.has_forget}
    per_round = []
    fa0 = None
    ftrain0 = None

    for t in range(cfg.rounds):
        psi = _psi(fed_data, args, device, seed=cfg.seed_psi_offset + t)

        # client gradient collection + aggregation (sections 5-6)
        packets = [client_gradients(psi, s, num_classes) for s in splits]
        g_R_c, g_F_c = aggregate_gradients(packets, num_classes)

        # forget-exclusive extraction (section 7)
        if cfg.use_forget_gradient:
            g_F_ex = forget_exclusive(g_F_c, g_R_c, cfg.use_forget_exclusive_projection)
        else:
            g_F_ex = {}

        # server condensed-graph gradients (section 8)
        adj = build_adj_from_mlp(sg_u.x, sg_u.phi)
        adj_norm = normalized_adj(adj)
        g_S_c = server_class_gradients(psi, sg_u.x, sg_u.y, adj_norm, num_classes, create_graph=True)

        # L_CGU (section 9)
        retain_loss = sg_u.x.new_zeros(())
        forget_penalty = sg_u.x.new_zeros(())
        n_retain = 0
        for c, gS in g_S_c.items():
            if c in g_R_c:
                retain_loss = retain_loss + grad_distance(gS, g_R_c[c])
                n_retain += 1
        if cfg.use_forget_gradient:
            for c, gS in g_S_c.items():
                gfe = g_F_ex.get(c)
                if gfe is None:
                    continue
                cos = _cos(flatten_grads(gS), flatten_grads(gfe).detach())
                forget_penalty = forget_penalty + cfg.lambda_f * F.relu(cos - cfg.tau)
        x_anchor_loss = cfg.beta_x * ((sg_u.x - X_anchor) ** 2).sum()
        a_anchor_loss = cfg.beta_a * ((adj - A_anchor) ** 2).sum()
        omega_loss = cfg.rho * _omega(adj, sg_u.x, cfg.omega)
        loss = retain_loss + forget_penalty + x_anchor_loss + a_anchor_loss + omega_loss

        # update X' every round, Phi every m rounds (section 9.2)
        if opt_x is not None:
            opt_x.zero_grad()
        if opt_phi is not None:
            opt_phi.zero_grad()
        loss.backward()
        if cfg.gradient_clip_norm and cfg.gradient_clip_norm > 0:
            params = ([sg_u.x] if cfg.optimize_X else []) + \
                     (list(sg_u.phi.parameters()) if cfg.optimize_Phi else [])
            if params:
                torch.nn.utils.clip_grad_norm_(params, cfg.gradient_clip_norm)
        if opt_x is not None:
            opt_x.step()
        if opt_phi is not None and (t % cfg.update_phi_every == 0):
            opt_phi.step()

        # ---- gradient divergence: retain vs forget clients vs global ------------
        gd_r, gd_f, gd_gap = float("nan"), float("nan"), float("nan")
        if cfg.log_grad_divergence:
            gd_r, gd_f, gd_gap = gradient_divergence(psi, splits, fed_data.clients, forget_ids)

        # ---- diagnostics (section 14) -------------------------------------------
        with torch.no_grad():
            cos_R, cos_F, cos_Fex, nR, nF, nFex = 0.0, 0.0, 0.0, 0, 0, 0
            norm_R, norm_F, norm_Fex = 0.0, 0.0, 0.0
            for c, gS in g_S_c.items():
                fS = flatten_grads(gS).detach()
                if c in g_R_c:
                    fR = flatten_grads(g_R_c[c])
                    cos_R += float(_cos(fS, fR)); norm_R += float(fR.norm()); nR += 1
                if c in g_F_c:
                    fF = flatten_grads(g_F_c[c])
                    cos_F += float(_cos(fS, fF)); norm_F += float(fF.norm()); nF += 1
                gfe = g_F_ex.get(c)
                if gfe is not None:
                    fFex = flatten_grads(gfe)
                    cos_Fex += float(_cos(fS, fFex)); norm_Fex += float(fFex.norm()); nFex += 1
            new_adj = build_adj_from_mlp(sg_u.x, sg_u.phi).detach()
            x_drift = float((sg_u.x.detach() - X_anchor).norm() / x_anchor_norm)
            a_drift = float((new_adj - A_anchor).norm() / a_anchor_norm)

        entry = {
            "round": t,
            "loss": float(loss.item()),
            "loss_retain": float(retain_loss.detach().item()),
            "loss_forget": float(forget_penalty.detach().item()),
            "loss_x_anchor": float(x_anchor_loss.detach().item()),
            "loss_a_anchor": float(a_anchor_loss.detach().item()),
            "loss_omega": float(omega_loss.detach().item()),
            "RetainAlign_Cos": cos_R / nR if nR else 0.0,
            "ForgetLeak_Cos": cos_F / nF if nF else float("nan"),
            "ForgetExLeak_Cos": cos_Fex / nFex if nFex else float("nan"),
            "RetainGrad_Norm": norm_R / nR if nR else 0.0,
            "ForgetGrad_Norm": norm_F / nF if nF else float("nan"),
            "ForgetExGrad_Norm": norm_Fex / nFex if nFex else float("nan"),
            "X_Drift": x_drift,
            "A_Drift": a_drift,
            "GradDiv_cos_retain": gd_r,
            "GradDiv_cos_forget": gd_f,
            "GradDiv_gap": gd_gap,
        }

        # Per-round evaluation comes from one broadcast eval at every eval_every checkpoint
        # (use eval_every=1 for every round). RA/FA/TA are kept as legacy curves; FTrain*
        # tracks the direct forgotten training members.
        do_eval = eval_fn is not None and (
            t == 0 or (cfg.eval_every > 0 and (t + 1) % cfg.eval_every == 0)
            or t == cfg.rounds - 1)
        if do_eval:
            acc = eval_fn(sg_u)
            keep = ("FA", "RA", "TA", "RetainEvalAcc", "ForgetEvalAcc",
                    "GlobalTestAcc", "FTrainAcc", "FTrainTrueConf", "FTrainNLL",
                    "ForgetTrainAcc", "ForgetTrainTrueConf", "ForgetTrainNLL")
            entry.update({k: acc[k] for k in keep if k in acc})
            if fa0 is None:
                fa0 = acc["FA"]
            entry["T2F_slope"] = max(0.0, fa0 - acc["FA"]) / max(1, t)
            if "FTrainAcc" in acc:
                if ftrain0 is None:
                    ftrain0 = acc["FTrainAcc"]
                entry["T2F_FTrainAcc_slope"] = max(0.0, ftrain0 - acc["FTrainAcc"]) / max(1, t)
        per_round.append(entry)

        if verbose and (t % max(1, cfg.rounds // 5) == 0 or t == cfg.rounds - 1):
            msg = (f"  [StageC] round {t} loss {loss.item():.4f} "
                   f"alignR {entry['RetainAlign_Cos']:.3f} "
                   f"leakFex {entry['ForgetExLeak_Cos']:.3f} "
                   f"Xdrift {x_drift:.3f} Adrift {a_drift:.3f} "
                   f"gdiv(R{gd_r:.3f}/F{gd_f:.3f})")
            if "FA" in entry:
                msg += f" | FTrain {entry.get('FTrainAcc', float('nan')):.3f} "\
                       f"FA(test) {entry['FA']:.3f} RA {entry['RA']:.3f} TA {entry['TA']:.3f}"
            print(msg)

    return sg_u, per_round
