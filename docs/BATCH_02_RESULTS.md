# Lucuna Batch 02 Results

**Version:** 0.2.0 | **Scope:** Exploratory simulation-based recovery

## Design

The full run used 20 agents, 24 facts, top-5 recall, 100 rounds, seven models, and 20 seeds. Seeds 1 to 12 were used for training; seeds 13 to 20 were held out for testing. The same seeds were reused across models. Observation noise levels were 0.00 and 0.15. Interventions began at round 51. The configured classifier was nearest-centroid for numeric features and class-conditional nearest-neighbor for raw recall sequences.

These are conditional simulation results, not human-data findings. Ambiguous predictions are counted as incorrect. The Wilson intervals in the CSV are descriptive; paired seeds mean predictions are not fully independent.

## Model recovery

Chance accuracy was 1/7 (14.3%). Each row below has 56 held-out predictions: seven models times eight seeds.

| Observation set | Accuracy, noise 0.00 | Accuracy, noise 0.15 | Ambiguous, noise 0.00 | Ambiguous, noise 0.15 |
| --- | ---: | ---: | ---: | ---: |
| Endpoint agreement | 35.7% | 48.2% | 26 | 14 |
| Agreement trajectory | 71.4% | 62.5% | 16 | 15 |
| Agreement and diversity | 60.7% | 60.7% | 20 | 14 |
| Recall order | 64.3% | 64.3% | 16 | 16 |
| Full recall sequence | 39.3% | 39.3% | 8 | 7 |
| Interventions plus recall order | 64.3% | 64.3% | 16 | 16 |

### Interpretation

- Agreement trajectory had the highest accuracy at noise 0.00 in this run. It was not uniformly better than every other set at noise 0.15.
- Endpoint agreement did not distinguish peer copying from social RIF at noise 0.00: their matched-seed endpoint distance was zero and all eight held-out predictions for each model were ambiguous. In this configuration both models reach a final agreement of 1.000 by round 100, so the single endpoint value saturates; the trajectories still differ and separate the two models.
- At noise 0.00, the training-set matched-seed distance between baseline and private RIF was zero for every observation set. The held-out trajectory, recall-order, and intervention classifiers tied those models for all eight seeds. The equivalence is exact in this configuration: with zero retrieval noise and uniform initial strengths the baseline accessibility profile is stationary, so private-RIF suppression only affects items below the fixed recall cutoff and never changes which items are recalled. Retrieval noise or item-strength variation would break the equivalence; for other model pairs, ambiguity remains practical rather than proven structural.
- In recall-order and intervention sets, four of eight social RIF held-out samples were predicted as peer copying at both noise levels. The intervention set did not improve aggregate accuracy over recall order in this run.
- Raw recall sequences were label-sensitive and performed worse than the trajectory classifier here. This does not show that raw recall is inherently uninformative.

## Parameter recovery

Each parameter and observation/noise condition had 24 held-out predictions: three grid values times eight seeds. Chance accuracy was 1/3 (33.3%).

| Parameter | Observation set | Exact accuracy, noise 0.00 | Exact accuracy, noise 0.15 | Ambiguous, noise 0.00 | Ambiguous, noise 0.15 |
| --- | --- | ---: | ---: | ---: | ---: |
| `copy_strength` | All six sets | 0.0% | 0.0% | 24 | 24 |
| `cue_strength` | Endpoint, trajectory, diversity, recall order, raw sequence | 0.0% | 0.0% | 24 | 24 |
| `cue_strength` | Interventions | 41.7% | 33.3% | 0 | 0 |
| `rif_strength` | All six sets | 0.0% | 0.0% | 24 | 24 |
| `co_retrieval_probability` | Endpoint | 0.0% | 29.2% | 24 | 0 |
| `co_retrieval_probability` | Trajectory | 95.8% | 95.8% | 0 | 0 |
| `co_retrieval_probability` | Diversity | 95.8% | 95.8% | 0 | 0 |
| `co_retrieval_probability` | Recall order | 79.2% | 79.2% | 0 | 0 |
| `co_retrieval_probability` | Raw sequence | 50.0% | 41.7% | 0 | 0 |
| `co_retrieval_probability` | Interventions | 79.2% | 79.2% | 0 | 0 |

The grid values for copying, cue, and private RIF strengths were 0.05, 0.15, and 0.30. The co-retrieval probability values were 0.25, 0.50, and 0.75. Fully ambiguous conditions have blank nonambiguous error fields, not imputed zeros.

## Intervention diagnostics

At noise 0.00, the held-out mean post-intervention agreement change for `shared_cue` under `swap_cue` was +0.2987; normalized unique-fact diversity changed by -0.6094. The other tested intervention/model combinations showed zero mean post-agreement change in this run, including muting for peer copying and social RIF and forced private recall for private RIF.

These are descriptive matched-run differences, not causal claims about humans. The intervention start was round 51; earlier intervention timing and alternative rule forms were not tested here.

## Limits and next steps

- The results are conditional on the selected classifier, feature definitions, parameter grid, seeds, and intervention timing.
- Ambiguity does not establish universal non-identifiability across configurations. The one exact equivalence found here, baseline versus private RIF, depends on zero retrieval noise and uniform initialization as described above.
- The raw sequence classifier is deliberately simple and sensitive to item and agent labels.
- Published-data validation and alternative rule-form sensitivity remain separate follow-up work.
