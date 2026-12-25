"""Generate assets/preview.png from a real training run.

Usage (from the project root):

    python tools/make_preview.py

Runs the exact same seeded experiments as the CLI demo, then plots:
  A) per-epoch training loss for the four ablation variants,
  B) Recall@1/5/10 before vs after training (main variant, both
     retrieval directions),
  C) cosine-similarity heatmap for the first 40 held-out test pairs
     after training (the bright diagonal is the true pairs).
Every number drawn comes from that run; nothing is hard-coded.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from multimodal_embedding_lab.train import run_experiments

OUT = Path(__file__).resolve().parent.parent / "assets" / "preview.png"


def main() -> int:
    results = run_experiments()
    before = results["test_before"]
    main_run = results["runs"]["main"]
    after = main_run["test_after"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.suptitle(
        "Dual-encoder InfoNCE from scratch -- synthetic paired modalities "
        f"(test n={results['config']['n_test']})",
        fontsize=11,
        fontweight="bold",
    )

    # A) Loss curves ---------------------------------------------------
    ax = axes[0]
    for name, run in results["runs"].items():
        ax.plot(run["loss_history"], label=name, linewidth=1.6)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean batch loss")
    ax.set_title("A. Training loss by variant")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, framealpha=0.9)

    # B) Recall@K before / after --------------------------------------
    ax = axes[1]
    ks = [1, 5, 10]
    series = [
        ("before i2t", [before["image_to_text"][f"recall@{k}"] for k in ks], "#b0b0b0"),
        ("before t2i", [before["text_to_image"][f"recall@{k}"] for k in ks], "#d0d0d0"),
        ("after i2t", [after["image_to_text"][f"recall@{k}"] for k in ks], "#1f77b4"),
        ("after t2i", [after["text_to_image"][f"recall@{k}"] for k in ks], "#ff7f0e"),
    ]
    width = 0.19
    x = np.arange(len(ks))
    for i, (label, values, color) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * width, values, width, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )
    ax.set_xticks(x, [f"R@{k}" for k in ks])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("recall")
    ax.set_title("B. Retrieval recall, main variant")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, framealpha=0.9, loc="center", bbox_to_anchor=(0.5, 0.52))

    # C) Similarity heatmap --------------------------------------------
    ax = axes[2]
    test = results["_data"]["test"]
    model = results["_models"]["main"]
    sim = model.similarity(test["x_img"][:40], test["x_txt"][:40])
    image = ax.imshow(sim, vmin=-0.4, vmax=1.0, cmap="viridis")
    ax.set_xlabel("text index")
    ax.set_ylabel("image index")
    ax.set_title(
        "C. Cosine similarity, 40 test pairs\n"
        f"(mean true-pair cos {after['mean_positive_cosine']:.3f}, "
        f"mean negative {after['mean_negative_cosine']:.3f})"
    )
    fig.colorbar(image, ax=ax, shrink=0.85)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")
    print(
        "plotted main after: "
        f"i2t R@1 {after['image_to_text']['recall@1']:.3f} "
        f"t2i R@1 {after['text_to_image']['recall@1']:.3f} | "
        f"before i2t R@1 {before['image_to_text']['recall@1']:.3f} "
        f"t2i R@1 {before['text_to_image']['recall@1']:.3f} | "
        f"loss main {main_run['train_loss_first_epoch']:.3f} -> "
        f"{main_run['train_loss_last_epoch']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
