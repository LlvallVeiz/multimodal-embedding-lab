"""Training loop (manual Adam), ablations, and a finite-difference gradcheck.

Four configurations are trained from the *same* initialisation on the
*same* data with the *same* batch order, so differences are attributable
to the factor being ablated:

    main                  learnable temperature + hard-negative mining
    fixed_temperature     temperature frozen at its initial value
    no_hard_negatives     plain symmetric InfoNCE (alpha = 0)
    plain_baseline        fixed temperature and no hard negatives
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .data import PairedDataGenerator
from .metrics import evaluate
from .model import MAX_LOG_INV_TAU, DualEncoder, loss_and_grads


@dataclass(frozen=True)
class TrainConfig:
    n_train: int = 1024
    n_test: int = 256
    embed_dim: int = 16
    batch_size: int = 128
    epochs: int = 60
    lr: float = 0.01
    init_temperature: float = 0.10
    hard_alpha: float = 4.0
    hard_top_k: int = 5
    data_seed: int = 7
    train_seed: int = 101
    test_seed: int = 202
    init_seed: int = 0
    shuffle_seed: int = 42


class _Adam:
    """Minimal Adam over a flat dict of arrays/scalars (implemented by hand)."""

    def __init__(self, params: dict, lr: float, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(np.asarray(v, dtype=np.float64)) for k, v in params.items()}
        self.v = {k: np.zeros_like(np.asarray(v, dtype=np.float64)) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict) -> dict:
        self.t += 1
        out = {}
        for k, p in params.items():
            g = np.asarray(grads[k], dtype=np.float64)
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g**2
            m_hat = self.m[k] / (1 - self.beta1**self.t)
            v_hat = self.v[k] / (1 - self.beta2**self.t)
            out[k] = np.asarray(p, dtype=np.float64) - self.lr * m_hat / (
                np.sqrt(v_hat) + self.eps
            )
        return out


def train_one(
    init_model: DualEncoder,
    train: dict,
    config: TrainConfig,
    learnable_temperature: bool,
    hard_alpha: float,
) -> tuple[DualEncoder, list[float]]:
    """Train a copy of ``init_model``; return (model, per-epoch mean loss)."""
    model = copy.deepcopy(init_model)
    x_img, x_txt = train["x_img"], train["x_txt"]
    n = x_img.shape[0]
    rng = np.random.default_rng(config.shuffle_seed)  # same order every run
    params = {
        "W_img": model.W_img.copy(),
        "W_txt": model.W_txt.copy(),
        "log_inv_tau": np.float64(model.log_inv_tau),
    }
    opt = _Adam(params, lr=config.lr)
    history: list[float] = []
    for _ in range(config.epochs):
        order = rng.permutation(n)
        epoch_losses = []
        for start in range(0, n, config.batch_size):
            idx = order[start : start + config.batch_size]
            model.W_img, model.W_txt = params["W_img"], params["W_txt"]
            model.log_inv_tau = float(params["log_inv_tau"])
            loss, grads = loss_and_grads(
                model,
                x_img[idx],
                x_txt[idx],
                hard_alpha=hard_alpha,
                hard_top_k=config.hard_top_k,
            )
            if not learnable_temperature:
                grads["log_inv_tau"] = 0.0
            params = opt.step(params, grads)
            # CLIP-style clamp on the logit scale.
            params["log_inv_tau"] = np.float64(
                min(float(params["log_inv_tau"]), MAX_LOG_INV_TAU)
            )
            epoch_losses.append(loss)
        history.append(float(np.mean(epoch_losses)))
    model.W_img, model.W_txt = params["W_img"], params["W_txt"]
    model.log_inv_tau = float(params["log_inv_tau"])
    return model, history


def run_experiments(config: TrainConfig | None = None) -> dict:
    """Run the 2x2 ablation and return a JSON-serialisable results dict."""
    cfg = config or TrainConfig()
    gen = PairedDataGenerator(seed=cfg.data_seed)
    train = gen.sample(cfg.n_train, seed=cfg.train_seed)
    test = gen.sample(cfg.n_test, seed=cfg.test_seed)
    init_model = DualEncoder.init(
        image_dim=train["x_img"].shape[1],
        text_dim=train["x_txt"].shape[1],
        embed_dim=cfg.embed_dim,
        temperature=cfg.init_temperature,
        seed=cfg.init_seed,
    )
    before = evaluate(init_model, test["x_img"], test["x_txt"])
    initial_loss, _ = loss_and_grads(
        init_model, train["x_img"], train["x_txt"], hard_alpha=cfg.hard_alpha,
        hard_top_k=cfg.hard_top_k,
    )

    variants = {
        "main": dict(learnable_temperature=True, hard_alpha=cfg.hard_alpha),
        "fixed_temperature": dict(learnable_temperature=False, hard_alpha=cfg.hard_alpha),
        "no_hard_negatives": dict(learnable_temperature=True, hard_alpha=0.0),
        "plain_baseline": dict(learnable_temperature=False, hard_alpha=0.0),
    }
    runs: dict[str, dict] = {}
    models: dict[str, DualEncoder] = {}
    for name, kwargs in variants.items():
        model, history = train_one(init_model, train, cfg, **kwargs)
        models[name] = model
        final_loss, _ = loss_and_grads(
            model, train["x_img"], train["x_txt"],
            hard_alpha=kwargs["hard_alpha"], hard_top_k=cfg.hard_top_k,
        )
        runs[name] = {
            "learnable_temperature": kwargs["learnable_temperature"],
            "hard_alpha": kwargs["hard_alpha"],
            "temperature_final": model.temperature,
            "train_loss_first_epoch": history[0],
            "train_loss_last_epoch": history[-1],
            "train_loss_full_batch_final": final_loss,
            "loss_history": history,
            "test_after": evaluate(model, test["x_img"], test["x_txt"]),
        }

    return {
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "initial_train_loss_full_batch_main_objective": initial_loss,
        "test_before": before,
        "runs": runs,
        "_models": models,
        "_data": {"train": train, "test": test},
        "_init_model": init_model,
    }


def finite_difference_gradcheck(
    model: DualEncoder,
    x_img: np.ndarray,
    x_txt: np.ndarray,
    hard_alpha: float = 0.0,
    hard_top_k: int = 5,
    eps: float = 1e-6,
) -> dict:
    """Compare analytic gradients with central finite differences.

    Checks every entry of both encoder matrices and the temperature
    parameter. Note: with hard-negative mining on, the mining mask is
    re-selected at each perturbed point; for a generic point and small
    eps the selected set does not change, so the check is still valid.
    """
    _, grads = loss_and_grads(
        model, x_img, x_txt, hard_alpha=hard_alpha, hard_top_k=hard_top_k
    )
    report: dict[str, dict] = {}
    for name in ("W_img", "W_txt"):
        analytic = np.asarray(grads[name], dtype=np.float64)
        numeric = np.zeros_like(analytic)
        work = copy.deepcopy(model)
        target = getattr(work, name)
        it = np.nditer(target, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = target[idx]
            target[idx] = original + eps
            loss_plus, _ = loss_and_grads(
                work, x_img, x_txt, hard_alpha=hard_alpha, hard_top_k=hard_top_k
            )
            target[idx] = original - eps
            loss_minus, _ = loss_and_grads(
                work, x_img, x_txt, hard_alpha=hard_alpha, hard_top_k=hard_top_k
            )
            target[idx] = original
            numeric[idx] = (loss_plus - loss_minus) / (2 * eps)
            it.iternext()
        abs_err = np.abs(analytic - numeric)
        rel_err = abs_err / np.maximum(np.abs(analytic) + np.abs(numeric), 1e-12)
        report[name] = {
            "max_abs_error": float(abs_err.max()),
            "max_rel_error": float(rel_err.max()),
        }
    # Temperature parameter.
    work = copy.deepcopy(model)
    original = work.log_inv_tau
    work.log_inv_tau = original + eps
    loss_plus, _ = loss_and_grads(
        work, x_img, x_txt, hard_alpha=hard_alpha, hard_top_k=hard_top_k
    )
    work.log_inv_tau = original - eps
    loss_minus, _ = loss_and_grads(
        work, x_img, x_txt, hard_alpha=hard_alpha, hard_top_k=hard_top_k
    )
    numeric_tau = (loss_plus - loss_minus) / (2 * eps)
    analytic_tau = float(grads["log_inv_tau"])
    report["log_inv_tau"] = {
        "max_abs_error": float(abs(analytic_tau - numeric_tau)),
        "max_rel_error": float(
            abs(analytic_tau - numeric_tau)
            / max(abs(analytic_tau) + abs(numeric_tau), 1e-12)
        ),
    }
    report["overall_max_rel_error"] = max(
        v["max_rel_error"] for v in report.values() if isinstance(v, dict)
    )
    report["overall_max_abs_error"] = max(
        v["max_abs_error"] for v in report.values() if isinstance(v, dict)
    )
    return report
