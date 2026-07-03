"""Focus: Distribution-Initialized Conflict-Guided Graph-Transfer Unlearning (FOCUS-TR v2).

This is the *refined* algorithm described in ``FOCUS_TR_v2_refined_algorithm.md``.  It is a
structurally different method from the legacy ``flcore.focus_tr`` module (the Gamma1..Gamma4
capacity ladder + calibration gates).  The two coexist so they can be compared directly.

Pipeline (single shot, no ladder / no acceptance gate):

    Part I   Distribution-guided init.  Condense every client into a per-client bank
             ``B = {S_k}``; build a deployed fused graph ``S_b``; re-label its fixed-budget
             nodes toward the *retained* class distribution by balanced OT, and
             keep / transfer / reset each node by confidence and multi-hop forget dominance.
    Part II  Conflict-guided target directions.  A zero-participation server-side gradient
             oracle (Mode P) reads class-masked gradients off the stored condensed graphs
             along a retained-only probe trajectory; per class the forget-private residual
             is suppressed by a closed-form conflict program (Lemma 2, lambda_sm = 0).
    Part III Unified refinement.  One objective matches the (conflict-corrected) retained
             field, the retained multi-hop distribution, and structural priors, refined in
             two phases (candidate support -> materialize -> fixed support).
    Part IV  A fresh global model is trained from scratch on the committed graph.

Entry point: ``run_focus.py`` at the repo root.
"""
