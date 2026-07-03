"""Retrain-from-scratch on retained clients as an *independent* unlearning algorithm.

Previously each method's pipeline computed its own "retrain reference" inline and reported
gaps against it.  This module makes retraining a first-class standalone algorithm with its
own runner (``run_retrain.py``) and report, evaluated with the exact same scenario-aware
metrics (RA / FA / TA, FTrain*, MIA) as every other method, so results can be compared
across independent runs without mixing pipelines.

Two graph constructions are supported (matching the two Focus variants in this repo):

* ``fuse``        - condense each retained client and fuse block-diagonally
                    (the Focus / FOCUS-TR v2 deployed-graph construction).
* ``field_match`` - condense + fuse + field-matched sparse topology
                    (the legacy focus_tr ``build_persistent_graph`` construction).
"""
