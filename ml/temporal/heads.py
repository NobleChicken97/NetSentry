"""Prediction heads for virality and time-to-peak."""
from __future__ import annotations

from typing import Any


def build_heads(input_dim: int, *, num_classes: int = 3, dropout: float = 0.1) -> "MultiTaskHead":
    """Build classification and regression heads."""
    return MultiTaskHead(input_dim=input_dim, num_classes=num_classes, dropout=dropout)


class MultiTaskHead:
    """Multi-head predictor for virality class and time-to-peak."""

    def __init__(self, *, input_dim: int, num_classes: int = 3, dropout: float = 0.1) -> None:
        torch, nn = _require_torch()
        self._torch = torch
        self.module = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(input_dim, num_classes)
        self.regressor = nn.Linear(input_dim, 1)

    def parameters(self):
        return list(self.module.parameters()) + list(self.classifier.parameters()) + list(
            self.regressor.parameters()
        )

    def train(self, mode: bool = True) -> None:
        self.module.train(mode)
        self.classifier.train(mode)
        self.regressor.train(mode)

    def eval(self) -> None:
        self.train(False)

    def to(self, device: str) -> "MultiTaskHead":
        self.module.to(device)
        self.classifier.to(device)
        self.regressor.to(device)
        return self

    def __call__(self, embeddings: Any) -> tuple[Any, Any]:
        hidden = self.module(embeddings)
        logits = self.classifier(hidden)
        reg = self.regressor(hidden)
        return logits, reg


def _require_torch() -> tuple[Any, Any]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("torch is required for model heads") from exc
    return torch, nn
