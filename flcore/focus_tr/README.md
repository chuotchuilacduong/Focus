# FOCUS-TR

Implementation of `FOCUS_TR_Complete_Implementation_Specification.md`: approximate
client-level federated graph unlearning over a **fully fused condensed graph**.

The persistent server state is an explicit sparse graph `S_b = (X_b, L_b, M_b, Y_b)` with
deployed adjacency `A_b = M_b ⊙ σ(L_b)`. Because the graph is fused, the server cannot
delete a client's synthetic nodes; instead it **edits** the condensed graph so that a fresh
GNN trained on it follows the *training vector field* of the retained clients.

## Pipeline

```
all clients --condense--> fused S_b  (graph_setup)        # bootstrap persistent graph
forget request F
  -> exact class-support gate  C_R == C_b ?  (class_stats)
  -> retained probe trajectories (optimizer-aware)  (probes)
  -> capacity ladder, first passing stage commits:        (orchestrator + stages)
       Γ1  feature-only on M_b
       Γ2  C0 + small topology adapter
       Γ3  C0 + doubled ranks
       Γ4  C1 (expanded support) + doubled ranks
     each stage: soft optimize -> save soft checkpoint -> materialize (degree-capped)
                 -> fixed-support sparse refine -> calibrate (field/rollout/structural)
                 -> commit on pass, else roll back to the soft checkpoint
  -> if every stage fails / gate fails / drift too large: retained reconstruction (reconstruct)
  -> train a fresh global model from scratch (fresh_model)
  -> update sequential drift state, rebase if needed (sequential)
```

The graph is the source of truth; the old all-client model is discarded and a new model is
trained on the committed graph.

## Modules

| file | spec § | role |
|---|---|---|
| `config.py` | 3 | `FocusTRConfig` (frozen) + `default`/`smoke` |
| `types.py` | 2 | persistent state, probe / soft / candidate / calibration records |
| `class_stats.py` | 5 | retained class stats + exact support gate |
| `probes.py` | 6 | retained clients, optimizer-aware trajectory field |
| `distance.py` | 7 | stable blockwise gradient distance `D_τ` |
| `sampling.py` | 8 | rare-class importance-corrected sampling |
| `support.py` | 9 | candidate supports `C0`/`C1`, new-edge prior |
| `adapters.py` | 10-12,19 | low-rank adapters, stage-base logits, soft graph, rank expansion |
| `field.py` | 8,13 | synthetic class gradients (mixed 2nd-order) + field loss |
| `materialize.py` | 16 | deterministic degree-capped materialization |
| `refine.py` | 17 | feature-only + fixed-support sparse refinement |
| `stages.py` | 10-14,19 | soft optimization loop + Γ1→Γ4 transitions + rollback |
| `calibration.py` | 18 | field / rollout / structural gates |
| `fresh_model.py` | 21 | class-weighted fresh GNN training |
| `reconstruct.py` | 4,11 | retained reconstruction fallback |
| `sequential.py` | 22 | drift measurement + rebase decision |
| `graph_setup.py` | — | bootstrap S_b from clients (condense → fuse → field-match → materialize) |
| `orchestrator.py` | 23 | `focus_tr_unlearn` request control flow |
| `pipeline.py` | — | end-to-end `run` + report (reuses RF-GM-CGU evaluation) |

## Run

```bash
# smoke (Cora / 5 clients, forget client 0)  — loose thresholds so the fast path demonstrably accepts
G:/conda/envs/gfl/python.exe run_focus_tr.py

# full spec hyper-parameters, forget clients 0 and 1
G:/conda/envs/gfl/python.exe run_focus_tr.py --full --forget_clients 0 1

# invariant tests (spec §26)
G:/conda/envs/gfl/python.exe -m flcore.focus_tr.tests.test_invariants
```

## Reuse / deviations

Reuses the repo building blocks: `flcore.fgd_cgu.alg0_condense.local_condense_client`,
`utils.fgd_gnn_utils` (GCN/PGE factories, normalized adjacency, gradient helpers),
`utils.fgd_metrics`, and `flcore.rfgm_cgu.{data_split,evaluate}` for scenario-aware
RA/FA/TA/MIA + retrain-oracle comparison.

Pragmatic deviations from the spec (documented in code): per-stage adapter optimizers are
rebuilt rather than carrying Adam moments across transitions (the product-preserving rank
expansion is honoured); the persistent graph is bootstrapped here (the spec assumes it
already exists); calibration uses the deterministic threshold setting (§18.4), not the
stochastic type-I budget.
