"""Synthetic paired two-modality data.

Each pair shares one latent "concept" vector. The two modalities are
different noisy linear views of that concept, plus modality-specific
distractor components that carry no cross-modal signal:

    concept c            (latent_dim,)
    image-like x_img  =  c @ A_img + d_img @ B_img + noise
    text-like  x_txt  =  c @ A_txt + d_txt @ B_txt + noise

A_img / A_txt (and the distractor maps B_*) are fixed for a given
generator seed, so train and test splits come from the same "world"
while containing different pairs. The concept itself is a mixture of a
shared prototype (so some pairs are genuinely similar to each other,
which makes retrieval non-trivial) and an individual component (so the
exact paired item is in principle identifiable).

This is synthetic, model-defined data for a first-principles lab. It is
not images, not text, and says nothing about real-world CLIP quality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DataConfig:
    latent_dim: int = 12
    image_dim: int = 40
    text_dim: int = 32
    distractor_dim: int = 8
    n_prototypes: int = 24
    prototype_weight: float = 0.8
    individual_weight: float = 0.8
    distractor_weight: float = 0.8
    noise_std: float = 0.15  # per-coordinate Gaussian noise std


class PairedDataGenerator:
    """Fixed random 'world': true maps + prototypes, sample pairs from it."""

    def __init__(self, seed: int = 7, config: DataConfig | None = None):
        self.config = config or DataConfig()
        cfg = self.config
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(cfg.latent_dim)
        self.A_img = rng.normal(0.0, scale, (cfg.latent_dim, cfg.image_dim))
        self.A_txt = rng.normal(0.0, scale, (cfg.latent_dim, cfg.text_dim))
        dscale = 1.0 / np.sqrt(cfg.distractor_dim)
        self.B_img = rng.normal(0.0, dscale, (cfg.distractor_dim, cfg.image_dim))
        self.B_txt = rng.normal(0.0, dscale, (cfg.distractor_dim, cfg.text_dim))
        prototypes = rng.normal(0.0, 1.0, (cfg.n_prototypes, cfg.latent_dim))
        self.prototypes = prototypes / np.linalg.norm(prototypes, axis=1, keepdims=True)

    def sample(self, n: int, seed: int) -> dict[str, np.ndarray]:
        """Draw ``n`` paired items. Same (n, seed) -> identical arrays."""
        cfg = self.config
        rng = np.random.default_rng(seed)
        proto_idx = rng.integers(0, cfg.n_prototypes, size=n)
        individual = rng.normal(0.0, 1.0, (n, cfg.latent_dim))
        individual /= np.linalg.norm(individual, axis=1, keepdims=True)
        concept = (
            cfg.prototype_weight * self.prototypes[proto_idx]
            + cfg.individual_weight * individual
        )
        d_img = rng.normal(0.0, 1.0, (n, cfg.distractor_dim))
        d_txt = rng.normal(0.0, 1.0, (n, cfg.distractor_dim))
        x_img = (
            concept @ self.A_img
            + cfg.distractor_weight * (d_img @ self.B_img)
            + rng.normal(0.0, cfg.noise_std, (n, cfg.image_dim))
        )
        x_txt = (
            concept @ self.A_txt
            + cfg.distractor_weight * (d_txt @ self.B_txt)
            + rng.normal(0.0, cfg.noise_std, (n, cfg.text_dim))
        )
        return {
            "x_img": x_img.astype(np.float64),
            "x_txt": x_txt.astype(np.float64),
            "concept": concept,
            "prototype_idx": proto_idx,
        }
