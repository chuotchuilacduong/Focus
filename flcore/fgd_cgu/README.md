# FGD-CGU prototype

Prototype implementation of the sequential algorithm in
[`../../README_FGD_CGU_algorithm.md`](../../README_FGD_CGU_algorithm.md), built **on top
of** the existing FedGM utilities rather than replacing them.

The code is distributed across the repo's conventional locations: the FL algorithms and
orchestration live here in `flcore/fgd_cgu/` (parallel to `flcore/fedgm/`), the generic
helpers in `utils/fgd_*.py`, and the model containers in `model/fgd_graphs.py`.

## Run

```bash
# smoke run (reduced iterations, ~25s on GPU): Cora / 5 clients, all baselines B0-B7
G:/conda/envs/gfl/python.exe run_fgd_cgu.py

# full README hyper-parameters, only the no-unlearn reference + full method
G:/conda/envs/gfl/python.exe run_fgd_cgu.py --full --baselines B0 B5

# other dataset / forget client
G:/conda/envs/gfl/python.exe run_fgd_cgu.py --dataset CiteSeer --forget_client 2
```

A JSON report is written to `fgd_cgu_report.json`.

## Module map

| README phase | module | reuses |
|---|---|---|
| helpers (§9) | `utils/fgd_gnn_utils.py` | `model.gcn.GCN_kipf`, `flcore.fedgm.pge.PGE`, `flcore.fedgm.utils.normalize_adj_tensor` |
| containers (§13.1) | `model/fgd_graphs.py` | — |
| Algorithm 0 | `flcore/fgd_cgu/alg0_condense.py` | PGE (edge gen), GCN, condensation init |
| Algorithm 1 | `flcore/fgd_cgu/alg1_fl_train.py` | GCN |
| gradient table (§5, §6.1) | `flcore/fgd_cgu/grad_table.py` | — |
| Algorithm 2 | `flcore/fgd_cgu/server_distill.py` | PGE, GCN |
| Algorithm 3 | `flcore/fgd_cgu/alg3_unlearn.py` + `server_distill.distill_into_server_graph` | — |
| Algorithm 4 | `flcore/fgd_cgu/alg4_refresh.py` (wraps Alg 1) | — |
| baselines B0-B7 (§10) | `flcore/fgd_cgu/baselines.py` | — |
| metrics (§11) | `utils/fgd_metrics.py`, `utils/fgd_eval_utils.py` | GCN |
| config (§12) | `flcore/fgd_cgu/fgd_config.py` | — |
| orchestrator | `flcore/fgd_cgu/pipeline.py`, `run_fgd_cgu.py` (repo root) | `FGLDataset`, `NodeClsTask` |

`Phi = h_Phi` is the existing `PGE` (symmetric sigmoid MLP edge generator). The model is
the existing 2-layer `GCN_kipf` (returns log-softmax; we use `nll_loss`).

## Where this differs from the README and from FedGM (verified in code)

These are the mismatches found while comparing the README spec, the FedGM code, and the
running prototype. Each was resolved with the smallest compatible adaptation.

1. **Broken `openfgl.*` imports.** `flcore/base.py` and `flcore/trainer.py` (both
   untracked) imported `openfgl.*`, which is **not installed** — the original FedGM
   pipeline could not even import. Local equivalents exist in `utils/basic_utils.py`,
   `data/distributed_dataset_loader.py`, `utils/logger.py`. Repointed the imports.

2. **FedGM ≠ README method.** The existing FedGM exchanges **class gradients** every
   round and condenses a server graph from client-sent gradients; it has **no** FedAvg
   weight-exchange phase, **no** `theta_hist`, and **no** unlearning. The README design is
   sequential and weight-exchange based. So FGD-CGU is a **new sequential pipeline** that
   reuses FedGM's building blocks (PGE, GCN, gradient-matching idea) — it does not modify
   the FedGM client/server.

3. **`build_adj_from_mlp` self-loop.** The README pseudocode adds `I` then calls
   `normalize_adj`. `PGE` already returns a symmetric zero-diagonal sigmoid adjacency, and
   `normalize_adj_tensor` adds `A + I` internally. We feed PGE's raw output to
   `normalize_adj_tensor` to avoid double self-loops.

4. **Teacher gradients precomputed.** README Algorithm 2/3 recompute teacher gradients
   inside every optimisation step. They are independent of `psi` (computed with
   `create_graph=False`), so we precompute the full table once (`grad_table.py`) and reuse
   it — mathematically identical, much faster.

5. **In-place-version fix.** A fresh GCN is instantiated per checkpoint inside the
   distillation loop; reusing one model and `load_state_dict` between accumulated autograd
   terms mutates tensors earlier terms need for backward (PyTorch in-place-version error).

6. **Real-graph class loss uses train nodes.** Algorithm 0's real-graph class-masked loss
   is restricted to the client's *train* nodes of class `c` (the README's
   `class_masked_loss` uses all nodes; we avoid using held-out labels in the teacher). The
   synthetic side uses all synthetic nodes of the class, as specified.

7. **Real adjacency is dense.** Algorithm 0 builds a dense normalised adjacency from
   `edge_index` (subgraphs are small here) instead of FedGM's neighbour sampler.

8. **Two evaluated models.** Unlearning edits the server graph `S~`, so the primary
   RA/FA/TA/MIA model is a GCN **trained on `S~`** (FedGM's evaluation style). Algorithm 4
   additionally produces a weight-space `W^{-f}`, reported under `refresh_*` for the
   baselines that run it (B1, B5).

## Metrics

`RA` / `RetainEvalAcc` is retain-client held-out test accuracy, and `TA` /
`GlobalTestAcc` is global held-out test accuracy. `FA` is retained only as a legacy
forget-client held-out test accuracy (`ForgetClientTestAcc`); for client unlearning it is
not a direct forgotten-member check and should not be minimized as "better forgetting".

The direct forgotten-member diagnostics are `FTrainAcc`, `FTrainMaxConf`,
`FTrainTrueConf`, and `FTrainNLL`, computed on the forgotten client's training nodes.
`MIA` is the confidence-attack AUC on the forget client (closer to `0.5` is better).
When a retrain oracle is available, rank methods by gaps to retrain on these direct
forgetting metrics plus retain/global utility. `T2F` is wall-clock time of the graph-space
unlearning op, and `cos(g_syn,g_R)`, `cos(g_syn,g_F)` report server-graph gradient
alignment. Communication (float-scalar counts) and per-phase computation time are in the
report.

> The smoke configuration uses tiny iteration counts and re-trains each baseline's
> evaluation model from a random init, so smoke numbers are noisy and **not** indicative
> of method efficacy — use `--full` for meaningful comparisons.
