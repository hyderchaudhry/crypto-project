"""ECG classifiers, utility metrics, and synchronous federated training."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn


class TinyCNN(nn.Module):
    def __init__(self, adapter=False):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(1, 8, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, 16, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(32, 2)
        self.adapter = nn.Sequential(nn.Linear(32, 8), nn.ReLU(), nn.Linear(8, 32)) if adapter else None
        if self.adapter is not None:
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, inputs):
        features = self.backbone(inputs)
        if self.adapter is not None:
            features = features + self.adapter(features)
        return self.head(features)


def make_mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 2))


def make_cnn(mode, state=None):
    if mode not in {"full", "adapter", "head"}:
        raise ValueError(f"Unsupported CNN mode: {mode}")
    model = TinyCNN(adapter=mode == "adapter")
    if state is not None:
        if mode == "adapter":
            result = model.load_state_dict(state, strict=False)
            expected = {f"adapter.{name}" for name, _ in model.adapter.named_parameters()}
            if set(result.missing_keys) != expected or result.unexpected_keys:
                raise ValueError("Expected a full CNN checkpoint without an adapter.")
        else:
            model.load_state_dict(state)
    if mode != "full":
        model.backbone.requires_grad_(False)
    return model


def trainable(model):
    return {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}


def update_size(model):
    parameters = trainable(model).values()
    return {
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "payload_bytes": sum(parameter.numel() * parameter.element_size() for parameter in parameters),
    }


@torch.no_grad()
def evaluate(model, windows, labels, indices, batch_size):
    model.eval()
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    loss = 0.0
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        logits = model(windows[batch])
        targets = labels[batch]
        loss += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        confusion += torch.bincount(2 * targets + logits.argmax(dim=1), minlength=4).reshape(2, 2)

    correct = confusion.diag()
    class_f1 = 2 * correct / (confusion.sum(dim=0) + confusion.sum(dim=1)).clamp_min(1)
    return {
        "samples": len(indices),
        "loss": loss / len(indices),
        "accuracy": correct.sum().item() / len(indices),
        "macro_f1": class_f1.mean().item(),
        "confusion_matrix": confusion.tolist(),
    }


def sample_clients(clients, participants, rng):
    return rng.choice(sorted(clients), participants, replace=False).tolist()


def federated_round(model, windows, labels, clients, selected, *, batch_size, steps, lr, rng):
    """Apply one synchronous round of sample-weighted local SGD model deltas."""
    if not selected or len(set(selected)) != len(selected) or batch_size < 1 or steps < 1:
        raise ValueError("Provide distinct clients and positive batch and step counts.")

    original = trainable(model)
    sums = {name: torch.zeros_like(parameter) for name, parameter in original.items()}
    samples = 0
    for client in selected:
        batch = torch.from_numpy(rng.choice(clients[client], batch_size, replace=False))
        local = deepcopy(model).train()
        local_parameters = trainable(local)
        optimizer = torch.optim.SGD(local_parameters.values(), lr=lr)
        inputs, targets = windows[batch], labels[batch]
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(local(inputs), targets)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            for name, parameter in local_parameters.items():
                sums[name].add_(parameter - original[name], alpha=len(batch))
        samples += len(batch)

    with torch.no_grad():
        for name, parameter in original.items():
            parameter.add_(sums[name] / samples)
    return {"clients": list(selected), "samples": samples, "batch_size": batch_size, "local_steps": steps}
