"""FGD-CGU: Federated Graph-condensation Distillation with Client Graph Unlearning.

A prototype implementation of the sequential algorithm described in
``README_FGD_CGU_algorithm.md``, built on top of the existing FedGM utilities
(``model.gcn.GCN_kipf``, ``flcore.fedgm.pge.PGE``, ``flcore.fedgm.utils``) and the
OpenFGL-style data loader (``data.distributed_dataset_loader.FGLDataset``).

The pipeline is sequential, not the round-based / gradient-exchange FedGM:

    Algorithm 0  client local graph condensation        -> S_k
    Algorithm 1  FL weight training on S_k               -> W_all, theta_hist
    Algorithm 2  server gradient barycenter condensation -> server graph (X~, Phi)
    Algorithm 3  Graph-FOUL unlearning                   -> edited server graph
    Algorithm 4  FL weight refresh on retained clients   -> W^{-f}
"""
