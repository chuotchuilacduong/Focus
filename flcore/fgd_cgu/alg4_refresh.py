"""Algorithm 4 - FL weight refresh after unlearning (README section 7).

Re-runs FedAvg weight training using only the retained clients (forget client f does not
participate).  Reuses the Algorithm 1 machinery.
"""
from flcore.fgd_cgu.alg1_fl_train import fl_weight_training


def fl_weight_refresh(store, fed_data, args, cfg, device, forget_client_id,
                      verbose=False):
    """Return W^{-f} trained on retained teachers only."""
    retained = [k for k in sorted(store.keys()) if k != forget_client_id]
    W, _ = fl_weight_training(
        store, fed_data, args, cfg, device,
        client_ids=retained, lr=cfg.lr_local_refresh, epochs=cfg.E_local,
        rounds=cfg.Q_weight_refresh, verbose=verbose)
    return W
