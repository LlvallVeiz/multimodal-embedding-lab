"""Multimodal embedding lab: CLIP-style dual-encoder contrastive learning
implemented from first principles with NumPy (manual gradients, no autograd).
"""

from .data import DataConfig, PairedDataGenerator
from .metrics import alignment, evaluate, retrieval_metrics, uniformity
from .model import DualEncoder, loss_and_grads
from .train import TrainConfig, finite_difference_gradcheck, run_experiments

__all__ = [
    "DataConfig",
    "DualEncoder",
    "PairedDataGenerator",
    "TrainConfig",
    "alignment",
    "evaluate",
    "finite_difference_gradcheck",
    "loss_and_grads",
    "retrieval_metrics",
    "run_experiments",
    "uniformity",
]
