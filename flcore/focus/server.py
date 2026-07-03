"""Focus server stub for the standard trainer dispatch.

Focus is a post-hoc unlearning algorithm inspired by FedGM's graph condensation; it does
not run through the round-based trainer loop.  Use ``run_focus.py``, which drives
``flcore.focus.pipeline.run`` directly.
"""
from flcore.base import BaseServer


class FocusServer(BaseServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)

    def execute(self):
        raise NotImplementedError(
            "Focus runs via run_focus.py -> flcore.focus.pipeline.run, not the trainer loop")

    def send_message(self):
        raise NotImplementedError(
            "Focus runs via run_focus.py -> flcore.focus.pipeline.run, not the trainer loop")
