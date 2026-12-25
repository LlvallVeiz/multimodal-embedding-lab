"""Command-line demo.

Usage (from the project root):

    python -m multimodal_embedding_lab.cli
    python -m multimodal_embedding_lab.cli \
        --output-json examples/results.json \
        --output-csv examples/results.csv

Trains the four ablation variants from one shared initialisation,
prints retrieval metrics before/after on a held-out synthetic test
split, verifies the hand-derived gradients against finite differences,
and optionally exports the full results as JSON and a flat CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .train import TrainConfig, finite_difference_gradcheck, run_experiments


def _fmt_eval(label: str, ev: dict) -> str:
    i2t, t2i = ev["image_to_text"], ev["text_to_image"]
    return (
        f"{label:<28} "
        f"i2t R@1 {i2t['recall@1']:.3f} R@5 {i2t['recall@5']:.3f} "
        f"R@10 {i2t['recall@10']:.3f} med {i2t['median_rank']:g} | "
        f"t2i R@1 {t2i['recall@1']:.3f} R@5 {t2i['recall@5']:.3f} "
        f"R@10 {t2i['recall@10']:.3f} med {t2i['median_rank']:g} | "
        f"align {ev['alignment']:.3f} unif {ev['uniformity']:.3f}"
    )


def _csv_rows(results: dict) -> list[dict]:
    rows = []

    def add(variant: str, stage: str, ev: dict, temperature: float):
        for direction in ("image_to_text", "text_to_image"):
            m = ev[direction]
            rows.append(
                {
                    "variant": variant,
                    "stage": stage,
                    "direction": direction,
                    "recall@1": m["recall@1"],
                    "recall@5": m["recall@5"],
                    "recall@10": m["recall@10"],
                    "median_rank": m["median_rank"],
                    "mean_rank": m["mean_rank"],
                    "alignment": ev["alignment"],
                    "uniformity": ev["uniformity"],
                    "temperature": temperature,
                }
            )

    cfg = results["config"]
    add("shared_init", "before", results["test_before"], cfg["init_temperature"])
    for name, run in results["runs"].items():
        add(name, "after", run["test_after"], run["temperature_final"])
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    config = TrainConfig(epochs=args.epochs)
    results = run_experiments(config)

    print("Multimodal embedding lab -- dual-encoder InfoNCE from scratch")
    print(
        f"synthetic pairs: train {config.n_train}, test {config.n_test} | "
        f"embed_dim {config.embed_dim}, batch {config.batch_size}, "
        f"epochs {config.epochs}, init temperature {config.init_temperature}"
    )
    print(
        "initial train loss (full batch, main objective): "
        f"{results['initial_train_loss_full_batch_main_objective']:.4f}"
    )
    print(_fmt_eval("before training (test)", results["test_before"]))
    for name, run in results["runs"].items():
        print(
            _fmt_eval(f"after: {name}", run["test_after"])
            + f" | tau {run['temperature_final']:.4f} "
            f"| loss {run['train_loss_first_epoch']:.4f} -> "
            f"{run['train_loss_last_epoch']:.4f}"
        )

    train = results["_data"]["train"]
    gradcheck = finite_difference_gradcheck(
        results["_init_model"],
        train["x_img"][:32],
        train["x_txt"][:32],
        hard_alpha=config.hard_alpha,
        hard_top_k=config.hard_top_k,
    )
    results["gradcheck"] = gradcheck
    print(
        "gradcheck (finite differences, hard negatives on): "
        f"max abs error {gradcheck['overall_max_abs_error']:.3e}, "
        f"max rel error {gradcheck['overall_max_rel_error']:.3e}"
    )

    public = {k: v for k, v in results.items() if not k.startswith("_")}
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(public, indent=2) + "\n")
        print(f"wrote {args.output_json}")
    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = _csv_rows(public)
        with args.output_csv.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
