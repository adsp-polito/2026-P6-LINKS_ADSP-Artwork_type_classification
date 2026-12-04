from typing import Optional
import torch
import torch.nn.functional as F
from torch import nn


class LogitAdjustedLoss(nn.Module):
    """Logit-adjusted cross-entropy (Menon et al., 2021, "Long-tail learning via logit adjustment").

    Training minimises CROSS_ENTROPY(logits + tau * log(prior), y): rare classes get a larger margin.
    Predictions use the raw logits, so nothing changes at inference.
    """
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
    """Class-balanced focal loss, Eq. (13) of Cui et al. (CVPR 2019), "Class-Balanced Loss Based on
    Effective Number of Samples".

    Sigmoid focal loss on one-hot labels (sum over all classes), every example weighted by
    (1 - beta) / (1 - beta^n_y) = 1 / effective number of samples of its class (Eq. 6),
    with the weights normalised to sum to the number of classes. Predictions use the raw logits.
    """
    BETA = 0.999
    GAMMA = 0.5

    def __init__(self, class_counts: list[int]) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float)
        weights = (1.0 - self.BETA) / (1.0 - self.BETA ** counts)
        weights = weights / weights.sum() * len(class_counts)
        self.class_weights = weights

    def forward(self, logits, target):
        # fp32 since under 16-mixed the logits may be fp16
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
    raise ValueError(f"unknown loss '{name}', choose from: cross_entropy, logit_adjusted, cb_focal")
