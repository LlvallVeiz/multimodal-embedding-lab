# Multimodal Embedding Lab — Dual-Encoder Contrastive Learning from Scratch

Cross-modal retrieval (search images with text, or text with images)
works when both modalities are embedded into one shared space where
matching pairs sit close together. Models like CLIP learn that space
with a dual encoder trained by a contrastive loss. This project
rebuilds that machinery from first principles in pure NumPy — manual
gradients, no autograd, no PyTorch — on synthetic paired data, and
measures exactly what each ingredient does.

**Verified result** (held-out test split, 256 synthetic pairs, seeded
run reproduced by the commands below): image→text Recall@1 improves
from **0.004** (chance is 1/256 ≈ 0.004) to **0.797**, and text→image
Recall@1 from **0.008** to **0.793**, with median rank dropping from
~150 to 1 in both directions. The hand-derived gradients are verified
against central finite differences (max relative error 2.07e-06), and
22 unit tests pass. A 2×2 ablation (learnable vs fixed temperature ×
hard-negative mining on/off) gives an honest, slightly counterintuitive
finding: in this small-data regime the learnable temperature
*over-sharpens* (τ: 0.100 → 0.021), lowering training loss but
reducing test Recall@1 versus keeping τ fixed — see the ablation
table below.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

![Preview: training loss by variant, Recall@K before/after, and cosine-similarity heatmap from the seeded run](assets/preview.png)

## Skills demonstrated

- **Contrastive learning from scratch**: symmetric InfoNCE (CLIP-style)
  dual encoder with hand-derived gradients through cosine similarity,
  L2 normalisation, and a learnable log-temperature — verified by
  finite-difference gradcheck, not autograd.
- **Hard-negative mining**: top-k in-batch negatives reweighted in the
  InfoNCE denominator, with the gradient derived for the weighted
  objective.
- **Retrieval evaluation**: Recall@1/5/10 and median/mean rank in both
  directions (image→text and text→image), before vs after training.
- **Embedding geometry metrics**: alignment and uniformity
  (Wang & Isola, 2020) to check pairs align without the space
  collapsing.
- **Controlled ablation design**: four variants trained from the same
  initialisation, same data, same batch order, so differences are
  attributable to the factor being ablated.
- **Synthetic data modelling**: paired modalities generated as noisy
  linear views of a shared latent concept, with modality-specific
  distractor components and confusable prototypes.
- **NumPy implementation + manual Adam**, deterministic seeding,
  `unittest` test suite (including hand-computed metric cases), CLI
  with JSON/CSV export, and matplotlib reporting from real runs.

## How it works

### Synthetic paired data (`multimodal_embedding_lab/data.py`)

Each pair shares a latent concept vector `c` (12-dim: a shared
prototype component, so some pairs are genuinely similar, plus an
individual component, so the exact pair is identifiable). The two
modalities are different noisy linear views of it, each with its own
distractor subspace that carries no cross-modal signal:

```
x_img (40-dim) = c @ A_img + 0.8 * (d_img @ B_img) + noise
x_txt (32-dim) = c @ A_txt + 0.8 * (d_txt @ B_txt) + noise
```

`A_*`/`B_*` are fixed per generator seed, so train (1,024 pairs) and
test (256 pairs) come from the same "world" but contain different
pairs. These are feature vectors, not real images or text.

### Model and loss (`multimodal_embedding_lab/model.py`)

Two linear encoders project into a shared 16-dim space; embeddings are
L2-normalised and compared by cosine similarity:

```
U = row_normalize(X_img @ W_img),  V = row_normalize(X_txt @ W_txt)
S = exp(log_inv_tau) * U @ V.T                      # scaled logits
loss = 0.5 * (CE over rows of S + CE over columns of S)   # symmetric InfoNCE
```

Targets are the diagonal (the true pair); every other in-batch item is
a negative. `log_inv_tau` is either fixed (τ = 0.10) or learnable,
parameterised and clamped the way CLIP does it
(`exp(log_inv_tau) <= 100`).

**Hard-negative mining** (optional): in each row/column, the top-5
highest-scoring negatives get denominator weight `1 + alpha`
(alpha = 4) instead of 1:

```
L_row_i = -log  exp(S_ii) / ( exp(S_ii) + sum_{j != i} w_ij exp(S_ij) )
```

The mining mask is selected from the current logits and treated as a
constant when differentiating. With `alpha = 0` this is exactly plain
symmetric InfoNCE. All gradients (both encoders + temperature) are
derived by hand in `loss_and_grads`; training uses a hand-written
Adam (`multimodal_embedding_lab/train.py`), batch size 128, 60 epochs,
lr 0.01.

## Results (seeded run; reproduce with the commands below)

### Before vs after training — main variant (learnable τ + hard negatives)

Held-out test split, 256 pairs. Chance Recall@1 = 0.004, Recall@10 = 0.039.

| Direction | Stage | Recall@1 | Recall@5 | Recall@10 | Median rank | Mean rank |
|---|---|---:|---:|---:|---:|---:|
| image→text | before | 0.004 | 0.016 | 0.031 | 150.5 | 139.53 |
| image→text | after | **0.797** | **0.973** | **0.988** | **1** | 1.69 |
| text→image | before | 0.008 | 0.027 | 0.027 | 150 | 139.03 |
| text→image | after | **0.793** | **0.977** | **0.984** | **1** | 1.70 |

Embedding geometry on the test split: alignment 2.077 → **0.361**
(pairs much closer; 0 is perfect), uniformity −2.891 → **−3.223**
(more spread out, no collapse), mean true-pair cosine −0.038 →
**0.819**, mean negative-pair cosine 0.001 → 0.009.

Training loss (main variant): mean batch loss 6.978 (epoch 1) →
0.447 (epoch 60); full-training-set loss (1,024-way softmax, so not
comparable to the batch-128 numbers) 10.198 at initialisation →
1.572 after training. Temperature learned from τ = 0.100 to
τ = 0.021.

Gradient check (finite differences, batch of 32, hard negatives on,
every parameter): max absolute error 1.16e-09, max relative error
2.07e-06.

### Ablation: temperature × hard-negative mining

All four variants share initialisation, data, and batch order.
"Epoch loss" is the final-epoch mean batch loss; note losses with
mining on are a different (harder) objective and are not directly
comparable to mining-off losses.

| Variant | Learnable τ | Hard negatives | Final τ | Final epoch loss | i2t R@1 / R@10 | t2i R@1 / R@10 | Alignment | Uniformity |
|---|---|---|---:|---:|---:|---:|---:|---:|
| main | yes | yes | 0.021 | 0.447 | 0.797 / 0.988 | 0.793 / 0.984 | 0.361 | −3.223 |
| fixed_temperature | no | yes | 0.100 | 1.470 | **0.852** / 0.992 | 0.793 / 0.996 | 0.332 | −3.289 |
| no_hard_negatives | yes | no | 0.029 | 0.217 | 0.781 / 0.984 | 0.789 / 0.984 | 0.361 | −3.221 |
| plain_baseline | no | no | 0.100 | 0.694 | 0.828 / 0.992 | **0.809** / 0.996 | 0.325 | −3.283 |

What this actually shows, stated plainly:

- **Learnable temperature hurt generalisation here.** In both mining
  conditions it reached much lower training loss (0.447 vs 1.470 with
  mining; 0.217 vs 0.694 without) but lower test Recall@1 (0.797 vs
  0.852 image→text with mining; 0.781 vs 0.828 without). With only
  1,024 training pairs, optimising τ sharpens the softmax past the
  point that generalises — the opposite regime from CLIP-scale
  training, where a learnable temperature is standard. This is a
  small-data effect, not a general argument against learnable τ.
- **Hard-negative mining had a small, mixed effect**: +0.016/+0.004
  Recall@1 (i2t/t2i) with learnable τ, +0.024/−0.016 with fixed τ.
  With 256 test queries, one query is 0.4 points and the standard
  error is roughly 2.5 points, so these differences are within noise.
  No claim is made that mining helps at this scale; it is implemented
  and measured, and the measurement is inconclusive.
- The best test Recall@1 in this run came from `fixed_temperature`
  (image→text) and `plain_baseline` (text→image) — i.e. the simplest
  configuration was competitive or better, which is exactly why the
  ablation is reported instead of only the headline variant.

Full machine-readable results of this run are in
[`examples/results.json`](examples/results.json) and
[`examples/results.csv`](examples/results.csv).

## Quickstart

Requires Python 3.10+ and NumPy; matplotlib only for the preview.

```bash
pip install -r requirements.txt

# Train all four variants, print metrics + gradcheck, export results
python -m multimodal_embedding_lab.cli \
    --output-json examples/results.json \
    --output-csv examples/results.csv

# Regenerate assets/preview.png from a fresh seeded run
python tools/make_preview.py

# Run the test suite (22 tests, stdlib unittest)
python -m unittest discover -s tests -v
```

The demo and the preview each take roughly 8 seconds; the tests about
2 seconds. Everything is seeded, so the numbers above reproduce
exactly on the same NumPy version.

## Project structure

```
multimodal_embedding_lab/
    data.py       synthetic paired-modality generator
    model.py      dual encoder, symmetric InfoNCE, hand-derived gradients
    metrics.py    Recall@K / ranks, alignment, uniformity
    train.py      manual Adam, 2x2 ablation runner, finite-difference gradcheck
    cli.py        command-line demo with JSON/CSV export
    __main__.py   python -m multimodal_embedding_lab
    __init__.py   public API
tests/
    test_gradients.py       gradcheck (plain + hard-negative), loss sanity
    test_metrics.py         hand-computed retrieval/geometry cases
    test_data_and_model.py  generator, normalisation, determinism, training
tools/
    make_preview.py         assets/preview.png from a real run
docs/
    RESEARCH.md             references and what is/isn't borrowed
examples/
    results.json, results.csv   output of the seeded run above
assets/
    preview.png
```

## Limitations — read before citing any number

- **Synthetic, linear, tiny.** Modalities are noisy linear views of a
  shared latent vector and the encoders are linear maps. This teaches
  and verifies the *mechanics* of dual-encoder contrastive learning;
  it says nothing about real images, real text, zero-shot transfer, or
  CLIP-scale behaviour.
- **Single seed, small test set.** All numbers are one seeded run with
  256 test queries. Differences of a few Recall@1 points between
  variants are within noise (see ablation notes).
- **In-batch negatives only.** No memory queue, no cross-batch
  negatives, no false-negative handling — pairs sharing a prototype
  are treated as negatives even though they are genuinely similar,
  which is one reason Recall@1 saturates below 1.0 here.
- **Hard-negative mask is treated as constant** for the gradient
  (standard for top-k mining, since selection is not differentiable).
- Temperature conclusions are specific to this small-data regime.

## References

See [`docs/RESEARCH.md`](docs/RESEARCH.md) for annotated references:
CLIP (Radford et al., 2021, arXiv:2103.00020), InfoNCE/CPC (van den
Oord et al., 2018, arXiv:1807.03748), SimCLR (Chen et al., 2020,
arXiv:2002.05709), alignment & uniformity (Wang & Isola, 2020,
arXiv:2005.10242), and SigLIP (Zhai et al., 2023, arXiv:2303.15343).

## License

MIT — see [LICENSE](LICENSE).
