"""RF-GM-CGU: Retain-Forget Gradient Matching for Federated Condensed Graph Unlearning.

Implementation of the method specified in ``flow.md``.  Unlearning is performed by
optimizing the *server condensed graph* S = (A'_Phi, X', Y') so that its class-wise
synthetic gradients match the aggregated retain gradients while being repelled from the
forget-exclusive gradients; a fresh broadcast GNN is then trained on the repaired graph.

This is a separate method from ``flcore.fgd_cgu`` (which implements a FOUL gamma-
distillation pipeline).  It reuses FedGM building blocks via ``utils.fgd_gnn_utils`` and
the data / container / metric helpers shared with ``flcore.fgd_cgu``.
"""
