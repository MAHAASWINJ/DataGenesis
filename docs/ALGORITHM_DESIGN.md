# ADEA: algorithm design

**Setting.** A labelled training pool *P* may contain wrong labels, repeated images and rare classes. ADEA grows a training set *S* ⊂ *P* over several rounds under a size budget. All labels in *P* are visible, so this is data curation rather than classical active learning, where labels must be bought.

## Signals

For sample *x* with label *y*, class probabilities *p* from the current model, L2-normalised embedding *h*, and *C* classes. Every signal lies in [0, 1].

| Signal | Definition |
|---|---|
| Uncertainty *u* | ½ · H(p) / log C + ½ · (1 − max p) · C / (C − 1) |
| Difficulty *d* | (1 − m) / 2, where m = p_y − max_{j≠y} p_j. Averaged over rounds: d_t ← β d + (1 − β) d_{t−1} |
| Rarity *c* | 1 − n_y / max_j n_j, with n_j the size of class j in *S* |
| Diversity *v* | ½ · coverage deficit of the sample's cluster + ½ · scaled distance to the nearest member of *S* |
| Redundancy *ρ* | max(0, (s − τ) / (1 − τ)), with s the cosine similarity to the nearest member of *S* and τ the 0.9 quantile of nearest-neighbour similarity in *P* |
| Noise risk *r* | mean of a model term and a neighbour term, below |

**Coverage deficit** of cluster *g*: max(0, 1 − (|S∩g| / |S|) / (|P∩g| / |P|)). Clusters come from spherical k-means on embeddings.

**Diversity and redundancy are related but not the same.** Diversity rewards poorly covered regions over the whole range. Redundancy is zero for most samples and penalises only near-copies. The threshold τ comes from the pool because the typical similarity between embeddings differs from model to model.

**Noise risk.** The model term follows the idea of confident learning: probabilities are divided by the average self-confidence t_j of each class, q_j = p_j / t_j, and the term is max_{j≠y} q_j / (max_{j≠y} q_j + q_y). The neighbour term is the share of the k nearest neighbours that disagree with the label; votes are weighted by similarity and divided by √(class size), so that a clean rare class is not outvoted. For samples already in *S* only the neighbour term is used, because the model has been fitted to their labels.

## Utility

U(x) = w_u·u + w_v·v + w_c·c + w_d·d − w_ρ·ρ − w_r·r − cooldown(x)

Weights are non-negative and sum to 1. The default prior is **equal weights**: without evidence, no signal is preferred. They can be set in the configuration, tuned with Optuna (`dg tune`), and are adapted between rounds.

## Selection

```
input: pool P, current set S, budget k, weights w
prune: drop members of S whose neighbours AND model both reject the label (at most 5% of S)
exclude candidates with r ≥ 0.7
repeat k + (number pruned) times:
    update rarity, diversity and redundancy against S
    x ← argmax U
    S ← S ∪ {x}
```

Three signals depend on *S*, so they are refreshed after every pick. Scoring once and taking the top *k* would fill a batch with copies of one useful image. A pick costs O(|P|·dim).

## Weight adaptation

After retraining, ADEA asks which signals had pointed at useful samples. Usefulness is the first-order effect of one gradient step on a **probe** loss, using the last layer only:

g(x) = ⟨(p − e_y) hᵀ, G⟩, where G is the class-balanced last-layer gradient on the probe split.

A test checks this against automatic differentiation. For the candidates that were *not* selected in round t−1, ADEA correlates (Spearman) each earlier signal with g under the new model, and updates

w_i ← w_i · exp(η · σ_i · corr_i), with σ = −1 for the two penalties,

then clips to between ¼ and 4 times the prior and rescales the sum to 1.

The probe is cut from training data, is never trained on, and carries the same label noise as the pool. Validation and test data are not used here.

## Synthetic samples (optional)

Only classes below the average size receive them. Parents must have low noise risk. A sample is made by a mild Albumentations transform or by interpolating two images of the same class. It is kept only if the current model still gives the label enough probability. Synthetic samples are never parents, and their share of a version is capped.

## Acceptance and rollback

A new version becomes the head only if validation macro-F1 does not drop by more than the tolerance. Otherwise the head stays, the rejected samples get a cooldown penalty, and the step size halves. Rejected versions are kept for inspection.

## What is new, and what is not

Uncertainty sampling, core-set selection, confident learning, kNN noise detection, class-balanced sampling, gradient-matching selection and multiplicative-weights updates are all published ideas. What this project contributes is their combination: greedy selection that refreshes set-dependent terms, and adaptation of the signal weights from lagged gradient alignment on a held-out part of the training data. No systematic literature review has been done, so novelty is not claimed.
