from typing import Optional
import torch
import torch.nn.functional as F
from torch import nn


class WeightedCrossEntropyLoss(nn.Module):
    """Cross-entropy where each class is weighted by 1 / sqrt(n_c), so rare classes count more."""
    POWER = 0.5

    def __init__(self, class_counts: list[int], label_smoothing: float = 0.0) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float)
        self.class_weights = counts.pow(-self.POWER)
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        weight = self.class_weights.to(logits.device)
        return F.cross_entropy(logits, target, weight=weight, label_smoothing=self.label_smoothing)


class LogitAdjustedLoss(nn.Module):
    """Cross-entropy on logits + tau * log(prior), so rare classes get a larger margin (Menon et al., 2021)."""
    # tau = 1: the paper's default
    TAU = 1.0

    def __init__(self, class_counts: list[int], label_smoothing: float = 0.0) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float)
        self.log_prior = torch.log(counts / counts.sum())
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        adjusted = logits + self.TAU * self.log_prior.to(logits)
        return F.cross_entropy(adjusted, target, label_smoothing=self.label_smoothing)


class ClassBalancedFocalLoss(nn.Module):
    """Sigmoid focal loss where each class is weighted by 1 / effective number of samples (Cui et al., 2019)."""
    BETA = 0.999
    GAMMA = 0.5

    def __init__(self, class_counts: list[int]) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float)
        weights = (1.0 - self.BETA) / (1.0 - self.BETA ** counts)
        weights = weights / weights.sum() * len(class_counts)
        self.class_weights = weights

    def forward(self, logits, target):
        logits = logits.float()
        labels = F.one_hot(target, logits.size(1)).float()
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        modulator = torch.exp(-self.GAMMA * labels * logits - self.GAMMA * F.softplus(-logits))
        alpha = self.class_weights.to(logits.device)[target].unsqueeze(1)
        return (alpha * modulator * bce).sum() / labels.sum()


def build_criterion(
    name: str,
    class_counts: Optional[list[int]] = None,
    label_smoothing: float = 0.0,
) -> nn.Module:
    if name == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == "weighted_ce":
        if class_counts is None:
            raise ValueError("weighted_ce loss needs the training class counts")
        return WeightedCrossEntropyLoss(class_counts, label_smoothing)
    if name == "logit_adjusted":
        if class_counts is None:
            raise ValueError("logit_adjusted loss needs the training class counts")
        return LogitAdjustedLoss(class_counts, label_smoothing)
    if name == "cb_focal":
        if class_counts is None:
            raise ValueError("cb_focal loss needs the training class counts")
        if label_smoothing > 0:
            raise ValueError("cb_focal loss does not support label_smoothing")
        return ClassBalancedFocalLoss(class_counts)
    raise ValueError(f"unknown loss '{name}', choose from: cross_entropy, weighted_ce, logit_adjusted, cb_focal")
