# Research methodology

**Question.** With the same model, number of gradient steps and dataset size, does ADEA choose better training data than standard strategies when the pool is imbalanced, noisy and repetitive?

## Data

Images are real. The training pool is damaged on purpose, so that the wrong labels and copies are known and detection can be scored:

| Damage | Main benchmark |
|---|---|
| Pool size | 6,000 |
| Largest / smallest class | 10, exponential profile, random class order per seed |
| Wrong labels | 15%, uniformly to another class |
| Repeated images | 15% |

Validation and test data are subsampled but never altered. The ground truth is stored apart and read only when results are scored.

## Splits

| Split | Used for |
|---|---|
| Train | Training and selection |
| Probe | Adapting ADEA's weights. Cut from training data |
| Validation | Best checkpoint; acceptance or rollback |
| Test | Scored once per run, for the final version |

A version is refused if it contains a held-out sample, an exact copy of one, or a synthetic sample derived from one. Near-copies are not detected across splits.

## Fairness

Within a seed, all variants share the pool, starting set, evaluation data, model initialisation, batch size and number of gradient steps. All selection strategies end with the same number of samples. Rollback is off for all of them, because it changes dataset size; it is tested separately. The `full` baseline trains on the whole damaged pool with the same number of steps.

One difference remains: ADEA and the uncertainty and diversity strategies use an extra scoring pass. Its cost is reported as selection CPU time. ADEA also uses the probe split's labels, which the others do not.

**Why `clean_balanced` is included.** Standard strategies ignore label errors, so on a noisy pool any method with a noise filter has an advantage. `clean_balanced` applies ADEA's noise filter and then samples class-balanced at random. The gap between it and ADEA is what the rest of ADEA adds.
It was added after the pilot, while the first seed of the main benchmark was still running, and it did not change any other variant.

## Statistics

Results are the mean and sample standard deviation over seeds. Differences are paired by seed, with a 95% Student-t confidence interval. With 3 to 5 seeds these intervals are wide and assume roughly normal differences. They are not corrected for multiple comparisons, so single ablation results are indications, not proof.

## Protocol

Settings were fixed before the reported seeds were run. A pilot on seed 100, which no benchmark uses, checked that the pipeline worked. No setting was changed in response to benchmark results.

## Cost

CPU time is the cost measure. Wall time is recorded too, but on a shared laptop it includes sleep, paging and other programs. Peak memory covers the whole process.

## Prior-art checklist

To be done before any claim of novelty. Nothing here has been assessed for patentability.

- [ ] Data-centric AI and dataset distillation surveys
- [ ] Core-set selection: Sener & Savarese 2018; CRAIG; GLISTER; GRAD-MATCH
- [ ] Sample scoring: EL2N/GraNd, forgetting events, dataset cartography, data Shapley, TracIn
- [ ] Label noise: confident learning (Northcutt et al.), co-teaching, DivideMix
- [ ] Batch active learning: BADGE, BatchBALD, Cluster-Margin
- [ ] Combining criteria adaptively: active learning by learning, bandit-based mixtures
- [ ] Patent databases: Google Patents, Espacenet, InPASS, USPTO
- [ ] Review by a qualified patent professional, if a filing is considered
