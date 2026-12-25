# Research notes

What this lab borrows from the literature, and what it does not claim.
All references below are real papers; links are to their arXiv pages.

## Dual-encoder contrastive learning (the overall design)

**Radford et al., "Learning Transferable Visual Models From Natural
Language Supervision" (2021).** https://arxiv.org/abs/2103.00020

CLIP trains an image encoder and a text encoder jointly so that paired
image/text embeddings have high cosine similarity and unpaired ones do
not, using a symmetric cross-entropy over the in-batch similarity
matrix, with a learnable temperature (parameterised as a log
logit-scale and clamped). This lab reproduces exactly that training
objective and parameterisation — including the clamp
(`exp(log_inv_tau) <= 100`) — but with *linear* encoders on synthetic
feature vectors instead of a vision transformer / text transformer on
400M real pairs. Nothing here measures transfer, zero-shot behaviour,
or real image/text understanding.

## InfoNCE (the loss)

**van den Oord, Li & Vinyals, "Representation Learning with
Contrastive Predictive Coding" (2018).**
https://arxiv.org/abs/1807.03748

CPC introduced the InfoNCE objective: classify the true positive
against a set of negatives with a softmax, which lower-bounds mutual
information between the paired views. The per-direction loss here is
InfoNCE with in-batch negatives; the symmetric average of both
directions follows CLIP. The mutual-information bound is background
motivation only — this lab does not estimate mutual information.

**Chen et al., "A Simple Framework for Contrastive Learning of Visual
Representations" (2020).** https://arxiv.org/abs/2002.05709

SimCLR's NT-Xent loss is the single-modality cousin of the objective
used here and is a standard reference for why the temperature matters:
it controls how sharply the softmax concentrates on the hardest
negatives. That is the mechanism behind this lab's temperature
ablation — when the temperature is learned on a small training set it
drops (0.100 → 0.021 in the main run), the training loss falls further,
but held-out Recall@1 gets *worse* than with the temperature fixed,
consistent with over-sharpening / overfitting to the training pairs in
this small-data regime. CLIP-scale training (huge batches, huge data)
is a different regime; this result should not be read as "learnable
temperature is bad" in general.

## Alignment and uniformity (the geometry metrics)

**Wang & Isola, "Understanding Contrastive Representation Learning
through Alignment and Uniformity on the Hypersphere" (2020).**
https://arxiv.org/abs/2005.10242

They decompose contrastive learning into *alignment* (paired points
close together) and *uniformity* (embeddings spread over the
hypersphere rather than collapsing). Both metrics are implemented in
`multimodal_embedding_lab/metrics.py` following their definitions
(alignment as mean squared distance between paired unit embeddings;
uniformity as the log of the mean Gaussian potential
`exp(-2||a_i - a_j||^2)` over distinct pairs, averaged over the two
modalities here). In the main run alignment improves from 2.077 to
0.361 while uniformity moves from -2.891 to -3.223: most of the change
is pairs coming together, since random initial embeddings are already
fairly uniform.

## Hard negatives and alternatives to softmax InfoNCE

**Zhai et al., "Sigmoid Loss for Language Image Pre-Training" (2023).**
https://arxiv.org/abs/2303.15343

SigLIP replaces the softmax cross-entropy with a pairwise sigmoid
loss, which changes how negatives are weighted and removes the need
for a global softmax normaliser (and for very large batches). It is
cited here as the main modern alternative to the objective implemented
in this lab; SigLIP itself is *not* implemented here.

The hard-negative mining in this lab is a simpler, older idea in the
same spirit as hard-negative emphasis in metric/contrastive learning:
within each row/column of the similarity matrix, the top-k
highest-scoring negatives get their denominator weight multiplied by
`1 + alpha` (here alpha = 4, k = 5), so the loss pushes hardest on
the negatives the model currently confuses with the positive. The
mining mask is selected from current logits and treated as constant
for the gradient. Measured effect in this lab is small and mixed
(see the ablation table in the README) — with 256 test queries, a
1-2 point Recall@1 difference is within noise, so no claim is made
that mining helps here.

## Scope reminder

Synthetic linear views of a shared latent concept, linear encoders,
1,024 training pairs, one seed. This is a first-principles teaching
lab for the mechanics of dual-encoder contrastive learning —
gradients, temperature, negative mining, retrieval evaluation — not a
reproduction of CLIP's results or capabilities.
