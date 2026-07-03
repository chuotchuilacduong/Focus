"""Data loading for FGD-CGU.

Reuses the existing OpenFGL-style loader (``FGLDataset``) and ``NodeClsTask`` to obtain
each client's subgraph plus its train/val/test masks, and the global graph for the
test-accuracy (TA) metric.  Nothing here re-implements partitioning.
"""
from dataclasses import dataclass
from collections import Counter
import torch

from data.distributed_dataset_loader import FGLDataset
from utils.basic_utils import load_task


@dataclass
class ClientData:
    client_id: int
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    global_node_ids: torch.Tensor

    @property
    def num_train(self) -> int:
        return int(self.train_mask.sum())


@dataclass
class FederatedData:
    clients: list            # List[ClientData]
    num_feats: int
    num_classes: int
    global_x: torch.Tensor
    global_y: torch.Tensor
    global_edge_index: torch.Tensor
    global_test_mask: torch.Tensor
    device: torch.device


def load_federated_data(args, device) -> FederatedData:
    """Build the federated dataset and per-client splits."""
    fgl = FGLDataset(args)
    num_classes = int(fgl.global_data.num_global_classes)
    num_feats = fgl.local_data[0].x.shape[1]

    clients = []
    for cid in range(args.num_clients):
        task = load_task(args, cid, fgl.local_data[cid], fgl.processed_dir, device)
        sd = task.splitted_data
        data = sd["data"]
        clients.append(ClientData(
            client_id=cid,
            x=data.x.to(device),
            y=data.y.to(device),
            edge_index=data.edge_index.to(device),
            train_mask=sd["train_mask"].to(device),
            val_mask=sd["val_mask"].to(device),
            test_mask=sd["test_mask"].to(device),
            global_node_ids=torch.as_tensor(
                [data.global_map[i] for i in range(data.x.size(0))]
                if hasattr(data, "global_map") else list(range(data.x.size(0))),
                dtype=torch.long,
                device=device,
            ),
        ))

    # global graph + a global test mask (union of clients' global test ids).
    gdata = fgl.global_data
    n_global = gdata.x.shape[0]
    global_test_mask = torch.zeros(n_global, dtype=torch.bool)
    # Build the global server-side split from the saved glb_test pickles via a server task.
    server_task = load_task(args, None, gdata, fgl.processed_dir, device)
    global_test_mask = server_task.splitted_data["test_mask"].to(device)

    return FederatedData(
        clients=clients,
        num_feats=num_feats,
        num_classes=num_classes,
        global_x=gdata.x.to(device),
        global_y=gdata.y.to(device),
        global_edge_index=gdata.edge_index.to(device),
        global_test_mask=global_test_mask,
        device=device,
    )


def class_counts_in_mask(y: torch.Tensor, mask: torch.Tensor, num_classes: int) -> dict:
    labels = y[mask].tolist()
    counter = Counter(labels)
    return {c: counter.get(c, 0) for c in range(num_classes)}
