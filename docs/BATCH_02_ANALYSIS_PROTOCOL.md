# Lucuna Batch 02 Analysis Protocol

**Version:** 0.2.0 | **Status:** Implemented analysis pipeline; exploratory pilot outputs

## Objective

Test whether simulated observations can recover the model that generated them, and whether selected parameter values can be recovered within a model. This is a practical identifiability analysis. It is not evidence for a psychological mechanism in humans.

## Research question

Under what conditions can peer copying, shared retrieval cues, and selective forgetting produce indistinguishable patterns of group recall, and what observations or interventions can distinguish among these mechanisms?

## Study design

The default recovery configuration uses:

- 20 agents, 24 facts, 4 categories, top-5 recall, and 100 rounds.
- Training seeds 1 to 12 and held-out test seeds 13 to 20.
- Seven models: baseline, random forgetting, selective decay, peer copying, shared cue, private RIF, and social RIF.
- Observation noise levels 0.00 and 0.15.
- Interventions: none, mute communication, remove cue, swap cue, and force private recall.

The preview configuration uses 4 training seeds, 2 test seeds, and 20 rounds. Preview outputs are illustrative and are not research findings.

## Observation sets

| Observation set | Information used |
| --- | --- |
| `agreement_endpoint` | Final group Jaccard agreement. |
| `agreement_trajectory` | Agreement at every round, plus mean, standard deviation, and slope. |
| `agreement_diversity` | Agreement trajectory plus unique-fact diversity and top-item share at every round. |
| `recall_order` | Agreement and diversity plus rank agreement, rank entropy, rank concentration, within-agent stability, and speaker rank overlap. |
| `full_recall_sequence` | Every observed item ID in round, agent, and rank order. |
| `interventions` | Baseline recall-order features plus post-intervention differences from the no-intervention run for the same seed and noise level. |

The observation sets are nested where possible. The `full_recall_sequence` set is separate because it uses categorical Hamming distance rather than numeric feature standardization. Intervention features include baseline recall-order features, deltas for the global and post-intervention summary metrics, and post-intervention per-round agreement and diversity deltas. The same intervention features are available for parameter recovery.

## Classifiers

### Numeric observation sets

A nearest-centroid classifier is used. Feature scales are global standard deviations from training samples only; a constant feature receives scale 1. Centering is omitted because subtracting a common mean does not change distances. Each model centroid is the mean feature vector for that model. Test samples are assigned to the nearest centroid using root-mean-square Euclidean distance after scaling.

If two or more class distances are equal within `tie_tolerance`, the prediction is recorded as `ambiguous`. Ambiguous predictions are counted as incorrect in accuracy.

### Full recall sequences

For each class, the classifier computes Hamming distance from the test sequence to the nearest `sequence_k` training sequences in that class and averages those distances. The class with the smallest distance is selected. Ties are recorded as ambiguous.

Raw sequence distance is sensitive to item and agent labels. Seed-specific tie order can therefore increase confusion. A low score is not proof of structural non-identifiability. The matched-seed pairwise distance output is provided as a separate diagnostic.

## Model recovery outputs

- `model_recovery_summary.csv`: accuracy, balanced accuracy, 95% Wilson interval, chance accuracy, ambiguous count, and mean margin.
- `model_predictions.csv`: true label, predicted label, ambiguity, distances, and tied labels for each held-out seed.
- `confusion_matrices.csv`: true versus predicted model counts and row-normalized rates, including an ambiguous column.
- `model_pair_distances.csv`: centroid distances and matched-seed distances between model pairs.
- `intervention_effects.csv`: matched intervention-minus-none deltas for each held-out model seed and noise level.
- `intervention_effect_summary.csv`: mean and sample standard deviation of those deltas across held-out seeds; these are descriptive summaries, not inferential tests.
- `model_recovery_report.html`: summary tables, confusion matrices, and largest confusions or ambiguities.

## Parameter recovery

Parameter recovery is a grid-identification pilot. The default grid includes:

| Model | Parameter | Values |
| --- | --- | --- |
| `peer_copying` | `copy_strength` | 0.05, 0.15, 0.30 |
| `shared_cue` | `cue_strength` | 0.05, 0.15, 0.30 |
| `private_rif` | `rif_strength` | 0.05, 0.15, 0.30 |
| `social_rif` | `co_retrieval_probability` | 0.25, 0.50, 0.75 |

Each value is treated as a class. The same held-out seeds, all six observation sets, and observation noise levels are used. Raw sequence recovery is label-sensitive; its parameter results should be interpreted with that caveat. The output includes exact grid recovery, ambiguity, and mean absolute error for nonambiguous predictions. If all predictions are ambiguous, error fields are blank rather than imputed.

Positive strengths can produce identical recall when accessibility ties are resolved deterministically. This is an identifiability edge case, not a failed simulation.

## Noise

Observation noise is separate from retrieval noise. At noise level 0.15, each observed recall item has a 15% probability of being replaced by a fact outside the true recall set, while preserving set size and uniqueness. Internal updates use true recall, not noisy observations.

## Reproducibility

```bash
python -m lucuna validate-recovery --config configs/recovery.json
python -m lucuna recover --config configs/recovery.json --output results/recovery
```

For a smaller preview:

```bash
python -m lucuna recover --config configs/recovery_preview.json --output results/recovery_preview
```

The manifest records training and test seeds, configuration and source hashes, observation sets, noise levels, parameter grids, classifier settings, Python version, and row counts. Intervention-effect outputs use held-out seeds only and are generated when `interventions` is in the model observation sets.

## Interpretation limits

- Accuracy is conditional on the selected classifier, features, parameter ranges, and seeds. Wilson intervals are descriptive; the same seeds are reused across models, so predictions are not fully independent.
- Ambiguity in this pipeline is practical ambiguity under tested conditions, not proof of universal non-identifiability.
- A richer likelihood model or a different feature representation could improve recovery.
- The raw sequence classifier is deliberately simple and label-sensitive.
- No human data are analyzed in Batch 02.
- Published-data validation and alternative rule-form sensitivity remain separate follow-up work.
