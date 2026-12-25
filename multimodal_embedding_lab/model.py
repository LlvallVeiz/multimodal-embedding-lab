"""Dual-encoder contrastive model (CLIP-style) with hand-derived gradients.

Two linear encoders project each modality into a shared embedding space:

    U = row_normalize(X_img @ W_img)      (N, embed_dim)
    V = row_normalize(X_txt @ W_txt)      (N, embed_dim)
    S = exp(log_inv_tau) * U @ V.T        (N, N)   scaled cosine logits

Loss is symmetric InfoNCE: cross-entropy over rows (image -> text)
averaged with cross-entropy over columns (text -> image), targets on
the diagonal (the true pair).

Hard-negative mining (optional): within each row/column, the ``top_k``
highest-scoring *negative* entries get their denominator weight raised
from 1 to ``1 + alpha``:

    L_row_i = -log  exp(S_ii) / ( exp(S_ii) + sum_{j != i} w_ij exp(S_ij) )

The mining mask ``w`` is selected from the current logits and treated
as a constant when differentiating (selection itself is not
differentiable -- the same convention as top-k mining in practice).
With ``alpha = 0`` this reduces exactly to plain symmetric InfoNCE.

Temperature: ``log_inv_tau`` is either fixed or a learnable scalar
(CLIP parameterises it the same way, as a log logit-scale, and clamps
it; we clamp ``exp(log_inv_tau) <= 100`` after each update).

All gradients below are derived by hand -- no autograd anywhere -- and
are verified against central finite differences in
``tests/test_gradients.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_LOG_INV_TAU = float(np.log(100.0))


def row_normalize(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (unit rows, row norms). Zero rows stay zero (norm clipped)."""
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    safe = np.maximum(norms, 1e-12)
    return z / safe, norms[:, 0]


@dataclass
class DualEncoder:
    W_img: np.ndarray  # (image_dim, embed_dim)
    W_txt: np.ndarray  # (text_dim, embed_dim)
    log_inv_tau: float  # log(1 / temperature)

    @classmethod
    def init(
        cls,
        image_dim: int,
        text_dim: int,
        embed_dim: int = 16,
        temperature: float = 0.10,
        seed: int = 0,
    ) -> "DualEncoder":
        rng = np.random.default_rng(seed)
        return cls(
            W_img=rng.normal(0.0, 1.0 / np.sqrt(image_dim), (image_dim, embed_dim)),
            W_txt=rng.normal(0.0, 1.0 / np.sqrt(text_dim), (text_dim, embed_dim)),
            log_inv_tau=float(np.log(1.0 / temperature)),
        )

    @property
    def temperature(self) -> float:
        return float(np.exp(-self.log_inv_tau))

    def encode(self, x_img: np.ndarray, x_txt: np.ndarray):
        """Return (U, V): L2-normalised embeddings for both modalities."""
        u, _ = row_normalize(x_img @ self.W_img)
        v, _ = row_normalize(x_txt @ self.W_txt)
        return u, v

    def similarity(self, x_img: np.ndarray, x_txt: np.ndarray) -> np.ndarray:
        """Cosine similarity matrix (N, N); entry (i, j) = cos(u_i, v_j)."""
        u, v = self.encode(x_img, x_txt)
        return u @ v.T


def _hard_negative_weights(s: np.ndarray, alpha: float, top_k: int):
    """Denominator weights for row- and column-wise InfoNCE.

    w_row[i, j] = 1 + alpha if j is among the top_k hardest negatives
    in row i (j != i), else 1. w_col is the same per column.
    """
    n = s.shape[0]
    w_row = np.ones_like(s)
    w_col = np.ones_like(s)
    if alpha == 0.0 or top_k <= 0 or n <= 2:
        return w_row, w_col
    k = min(top_k, n - 1)
    masked = s.copy()
    np.fill_diagonal(masked, -np.inf)  # the positive is never a "negative"
    # Row-wise hardest negatives.
    row_top = np.argpartition(-masked, kth=k - 1, axis=1)[:, :k]
    np.put_along_axis(w_row, row_top, 1.0 + alpha, axis=1)
    # Column-wise hardest negatives.
    col_top = np.argpartition(-masked, kth=k - 1, axis=0)[:k, :]
    np.put_along_axis(w_col, col_top, 1.0 + alpha, axis=0)
    np.fill_diagonal(w_row, 1.0)
    np.fill_diagonal(w_col, 1.0)
    return w_row, w_col


def loss_and_grads(
    model: DualEncoder,
    x_img: np.ndarray,
    x_txt: np.ndarray,
    hard_alpha: float = 0.0,
    hard_top_k: int = 5,
) -> tuple[float, dict[str, np.ndarray | float]]:
    """Symmetric InfoNCE loss and exact gradients wrt all parameters.

    Returns (loss, {"W_img": ..., "W_txt": ..., "log_inv_tau": float}).
    """
    n = x_img.shape[0]
    z_img = x_img @ model.W_img
    z_txt = x_txt @ model.W_txt
    u, u_norms = row_normalize(z_img)
    v, v_norms = row_normalize(z_txt)
    scale = float(np.exp(model.log_inv_tau))
    s = scale * (u @ v.T)  # logits

    w_row, w_col = _hard_negative_weights(s, hard_alpha, hard_top_k)

    # --- Row-wise (image -> text) weighted cross-entropy -------------
    # Subtract row max for numerical stability; weights fold in as
    # log-weights added to the logits inside the denominator only.
    log_w_row = np.log(w_row)
    shifted_row = s + log_w_row
    m_row = shifted_row.max(axis=1, keepdims=True)
    exp_row = np.exp(shifted_row - m_row)
    denom_row = exp_row.sum(axis=1)
    # Numerator is exp(S_ii) with weight 1 on the diagonal.
    loss_row = float(
        np.mean(m_row[:, 0] + np.log(denom_row) - np.diag(s))
    )
    p_row = exp_row / denom_row[:, None]  # weighted softmax, rows

    # --- Column-wise (text -> image) weighted cross-entropy ----------
    log_w_col = np.log(w_col)
    shifted_col = s + log_w_col
    m_col = shifted_col.max(axis=0, keepdims=True)
    exp_col = np.exp(shifted_col - m_col)
    denom_col = exp_col.sum(axis=0)
    loss_col = float(np.mean(m_col[0, :] + np.log(denom_col) - np.diag(s)))
    p_col = exp_col / denom_col[None, :]  # weighted softmax, columns

    loss = 0.5 * (loss_row + loss_col)

    # --- dL/dS ---------------------------------------------------------
    # d/dS of mean row CE is (P_row - I)/N; likewise columns; then the
    # outer 0.5 from averaging the two directions.
    eye = np.eye(n)
    ds = 0.5 * ((p_row - eye) + (p_col - eye)) / n

    # --- Backprop through S = scale * U V^T, scale = exp(log_inv_tau) -
    d_log_inv_tau = float(np.sum(ds * s))  # dS/d(log_inv_tau) = S
    du = scale * (ds @ v)
    dv = scale * (ds.T @ u)

    # --- Backprop through row normalisation U = Z / ||Z|| --------------
    # dZ_i = (dU_i - U_i * (dU_i . U_i)) / ||Z_i||
    dz_img = (du - u * np.sum(du * u, axis=1, keepdims=True)) / np.maximum(
        u_norms, 1e-12
    )[:, None]
    dz_txt = (dv - v * np.sum(dv * v, axis=1, keepdims=True)) / np.maximum(
        v_norms, 1e-12
    )[:, None]

    grads: dict[str, np.ndarray | float] = {
        "W_img": x_img.T @ dz_img,
        "W_txt": x_txt.T @ dz_txt,
        "log_inv_tau": d_log_inv_tau,
    }
    return loss, grads
