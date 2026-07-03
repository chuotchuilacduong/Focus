"""FOCUS-TR: calibrated graph-transfer client unlearning over a fused condensed graph.

See ``FOCUS_TR_Complete_Implementation_Specification.md``.  The persistent server state is
an explicit sparse graph ``S_b = (X_b, L_b, M_b, Y_b)`` with ``A_b = M_b * sigmoid(L_b)``.
Client deletion is treated as a behavioural graph edit: measure the retained training
vector field, then try a finite ladder of increasingly expressive edits (feature-only,
joint feature/topology, rank expansion, support expansion), each materialized to the exact
deployed sparse graph, refined on its fixed support, and accepted only if it passes
held-out retained field / rollout / structural calibration.  On failure roll back; if no
edit succeeds, reconstruct from retained clients.  A fresh global model is then trained
from scratch on the committed graph.

Entry point: ``run_focus_tr.py`` at the repo root.
"""
