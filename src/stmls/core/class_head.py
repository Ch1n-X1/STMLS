"""Train and evaluate the classifier on low-dimensional expression features."""

from __future__ import annotations

import copy
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from .. import _defaults as defaults
from .split import spatial_split


class LatentClassHead(nn.Module):
    """STMLS classifier trained on the compact expression representation."""

    def __init__(self, latent_dim: int, classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(latent_dim)),
            nn.Linear(int(latent_dim), 128),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(128, int(classes)),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit_class_head(
    latent: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray,
    slices: np.ndarray,
    classes: int,
    seed: int = defaults.CLASS_HEAD_SEED,
    maximum_epochs: int = defaults.CLASS_EPOCHS,
    *,
    device: str | torch.device | None = None,
) -> tuple[LatentClassHead, pd.DataFrame, dict]:
    """Fit the classifier with a 5 × 5 spatial block split of the input cells."""

    started = time.perf_counter()
    latent = np.asarray(latent, np.float32)
    labels = np.asarray(labels, np.int64)
    coords = np.asarray(coords, np.float32)
    slices = np.asarray(slices).astype(str)
    classes = int(classes)
    if latent.ndim != 2 or coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError("latent and coordinates must be two-dimensional")
    if (
        len(latent) != len(labels)
        or len(latent) != len(coords)
        or len(latent) != len(slices)
    ):
        raise ValueError("class-head arrays must share the direct-pool row space")
    if np.any(labels < 0) or np.any(labels >= classes):
        raise ValueError("class-head labels exceed the declared class space")
    if int(maximum_epochs) < 1:
        raise ValueError("maximum_epochs must be positive")
    train, valid = spatial_split(coords, slices, np.ones(len(latent), bool))

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    execution_device = _resolve_device(device)
    model = LatentClassHead(latent.shape[1], classes).to(execution_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
    generator = torch.Generator().manual_seed(int(seed))
    best = np.inf
    best_epoch = 0
    best_state = None
    patience = 0
    history: list[dict] = []
    for epoch in range(1, int(maximum_epochs) + 1):
        order = train[torch.randperm(len(train), generator=generator).numpy()]
        model.train()
        total = 0.0
        for start in range(0, len(order), defaults.CLASS_BATCH_SIZE):
            ids = order[start : start + defaults.CLASS_BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(latent[ids]).to(execution_device))
            loss = F.cross_entropy(
                logits, torch.from_numpy(labels[ids]).long().to(execution_device)
            )
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * len(ids)
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(latent[valid]).to(execution_device))
            target = torch.from_numpy(labels[valid]).long().to(execution_device)
            value = float(F.cross_entropy(logits, target).cpu())
            accuracy = float((logits.argmax(1) == target).float().mean().cpu())
        history.append(
            {
                "epoch": epoch,
                "train_cross_entropy": total / len(order),
                "validation_cross_entropy": value,
                "validation_acc": accuracy,
            }
        )
        if value < best - 1.0e-6:
            best = value
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if patience >= 6:
            break
    if best_state is None:
        raise RuntimeError("class head produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    audit = {
        "method": "latent_class_head",
        "latent_dimension": int(latent.shape[1]),
        "device": str(execution_device),
        "training_rows": int(len(train)),
        "validation_rows": int(len(valid)),
        "best_epoch": int(best_epoch),
        "epochs_executed": int(len(history)),
        "best_validation_cross_entropy": float(best),
        "best_validation_acc": float(history[best_epoch - 1]["validation_acc"]),
        "parameter_count": int(
            sum(parameter.numel() for parameter in model.parameters())
        ),
        "fit_seconds": float(time.perf_counter() - started),
        "checkpoint_rule": "minimum validation cross-entropy on held-out spatial blocks",
    }
    return model, pd.DataFrame(history), audit


def infer_class(
    model: LatentClassHead,
    latent: np.ndarray,
    classes: int | None = None,
    batch_size: int = 2048,
) -> np.ndarray:
    """Infer row-normalized class probabilities in deterministic batches."""

    latent = np.asarray(latent, np.float32)
    if latent.ndim != 2:
        raise ValueError("latent must be two-dimensional")
    if classes is None:
        classes = int(model.net[-1].out_features)
    logits = np.empty((len(latent), int(classes)), np.float32)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for start in range(0, len(latent), int(batch_size)):
            stop = min(len(latent), start + int(batch_size))
            logits[start:stop] = (
                model(torch.from_numpy(latent[start:stop]).to(device)).cpu().numpy()
            )
    logits -= logits.max(axis=1, keepdims=True)
    probability = np.exp(logits)
    probability /= probability.sum(axis=1, keepdims=True)
    return probability.astype(np.float32)
