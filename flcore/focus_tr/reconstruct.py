"""Retained graph reconstruction fallback (spec sections 4 / 11 / 23).

When the exact class-support gate fails, or every fast-path stage fails calibration, or
sequential drift is too large, FOCUS-TR rebuilds a fixed-budget condensed graph from the
retained clients only.  This is just the bootstrap restricted to the retained client set.
"""
from .graph_setup import build_persistent_graph


def run_reconstruction(retained_client_data, num_feats, num_classes, args, cfg, device,
                       seed, verbose=False):
    return build_persistent_graph(retained_client_data, num_feats, num_classes, args, cfg,
                                  device, seed, verbose=verbose)
