"""Acceptance gate — retained-client validation scoring.

After Part III refinement, the refined graph competes against a plain retained-bank
reconstruction: whichever trains the better fresh model on the retained clients'
*validation* nodes is committed.  Validation (not test) keeps the reported RA/TA metrics
selection-free; retained clients remain in the federation after unlearning, so querying
their validation accuracy is legitimate.
"""
import torch

from utils.fgd_metrics import _model_from_weights, _accuracy_on


@torch.no_grad()
def retained_val_accuracy(W, fed_data, forget_clients, args, device):
    """Mean validation accuracy of model weights ``W`` over the retained clients."""
    model = _model_from_weights(W, fed_data.num_feats, fed_data.num_classes, args, device)
    forgotten = set(forget_clients)
    vals = [_accuracy_on(model, c.x, c.y, c.edge_index, c.val_mask, device)
            for c in fed_data.clients if c.client_id not in forgotten]
    vals = [v for v in vals if v == v]        # drop NaN from empty val masks
    return sum(vals) / len(vals) if vals else float("nan")
