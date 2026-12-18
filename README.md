# Lucuna

**Version:** 0.2.0 | **Current batch:** 02

## Research question

Under what conditions can peer copying, shared retrieval cues, and selective forgetting produce indistinguishable patterns of group recall, and what observations or interventions can distinguish among these mechanisms?

## Overview

Lucuna is a reproducible Python simulation of group recall agreement. Each virtual agent starts with the same fact set and recalls a fixed number of items each round. Conditions vary peer copying, shared retrieval cues, and selective forgetting. The project compares observable agreement patterns and tests whether observations or interventions can distinguish the mechanisms.

Batch 01 provides the simulation foundation. Batch 02 adds held-out model and parameter recovery, confusion matrices, and intervention-based comparisons. The project does not claim a new psychological effect or infer a mechanism from human data.

## Beginner guide

For a plain-language introduction to the research question, simulation, and outputs, see [Lucuna Beginner Research Guide](docs/Lucuna_Beginner_Research_Guide.pdf).

## Requirements and validation

Python 3.10 or later is required. The simulation and recovery pipeline use only the Python standard library. No runtime dependencies are required to run them from this directory.

```bash
python -m lucuna --help
python -m lucuna validate --config configs/pilot.json
python -m lucuna validate-recovery --config configs/recovery.json
python -m unittest discover -s tests -v
```

## Batch 01: simulation pilot

```bash
python -m lucuna run --config configs/pilot_preview.json --output results/pilot_preview
python -m lucuna run --config configs/pilot.json --output results/pilot
```

The default pilot uses **20 agents, 24 facts, top-5 recall, 100 rounds, and 20 seeds** across seven conditions. `recalls.csv` records full recall order and can be large (approximately 1.4 million rows at the default scale). To run without that file:

```bash
python -m lucuna run --config configs/pilot.json --output results/pilot_summary --no-recalls
```

## Batch 02: model and parameter recovery

```bash
python -m lucuna recover --config configs/recovery_preview.json --output results/recovery_preview
python -m lucuna recover --config configs/recovery.json --output results/recovery
```

The recovery configuration uses disjoint training and test seeds, two observation-noise levels, six observation sets, and a parameter grid. It produces accuracy summaries, confusion matrices, matched-seed model distances, parameter recovery summaries, and an HTML report.

To run only one part:

```bash
python -m lucuna recover --config configs/recovery.json --output results/model_recovery --mode models
python -m lucuna recover --config configs/recovery.json --output results/parameter_recovery --mode parameters
```

See `docs/BATCH_02_ANALYSIS_PROTOCOL.md` for the classifier, feature definitions, held-out split, and interpretation limits. The completed 100-round exploratory run is summarized in `docs/BATCH_02_RESULTS.md`; full outputs are in `examples/recovery_full/`.

## Model conditions

| Condition | Rule |
| --- | --- |
| `baseline` | Accessibility returns toward a fixed starting value; no model-specific effect is applied. |
| `random_forgetting` | Random facts lose accessibility independently of category or recall. |
| `selective_decay` | A fixed category loses accessibility for all agents, without a recall trigger. |
| `peer_copying` | Listeners directly boost facts recalled by the current speaker. |
| `shared_cue` | All agents receive the same cue, boosting a shared subset of facts. |
| `private_rif` | An agent's own recall suppresses related facts that it did not recall. |
| `social_rif` | A speaker's recall triggers covert retrieval in listeners; related, unmentioned facts can be suppressed. The model does not directly boost or copy the speaker's facts. |

`private_rif` and `social_rif` are distinct computational implementations. `social_rif` is not defined as copying plus suppression. The simulation does not adjudicate among inhibition, blocking, or other explanations for retrieval-induced forgetting.

## Interventions

```bash
python -m lucuna run --config configs/interventions.json --output results/interventions
```

- `mute_communication`: stops peer copying and social co-retrieval updates from the intervention round onward.
- `remove_cue`: stops further shared-cue boosts; existing boosts decay toward baseline.
- `swap_cue`: switches the shared cue to another category.
- `force_private_recall`: adds a fixed private practice set; only `private_rif` uses it. It does not replace public recall output.

All interventions are explicit configuration switches. `none` is the comparison condition.

## Simulation outputs

| File | Contents |
| --- | --- |
| `facts.csv` | Fact IDs, categories, starting strengths, and cue/probe membership. |
| `rounds.csv` | Per-round agreement, chance baselines, diversity, speaker overlap, and intervention flags. |
| `recalls.csv` | Observed recall order plus latent `true_fact`; omitted with `--no-recalls`. |
| `summary.csv` | One row per model, intervention, and seed, including pre/post and final metrics. |
| `aggregate.csv` | Means and sample standard deviations across seeds. |
| `config.json` | Effective simulation configuration, including command-line overrides. |
| `manifest.json` | Exact seeds, configuration/source hashes, Python version, timestamps, and row counts. |

## Recovery outputs

| File | Contents |
| --- | --- |
| `model_recovery_summary.csv` | Accuracy, balanced accuracy, Wilson interval, ambiguity, and chance accuracy. |
| `model_predictions.csv` | Held-out predictions, distances, margins, and tied labels. |
| `confusion_matrices.csv` | True versus predicted model counts and rates. |
| `model_pair_distances.csv` | Centroid and matched-seed distances between model pairs. |
| `intervention_effects.csv` | Matched intervention-minus-none deltas for held-out model seeds. |
| `intervention_effect_summary.csv` | Descriptive means and standard deviations of intervention deltas. |
| `parameter_recovery_summary.csv` | Exact grid recovery, ambiguity, and nonambiguous error summaries. |
| `parameter_predictions.csv` | True versus predicted parameter values for each held-out seed. |
| `parameter_confusion_matrices.csv` | Parameter-grid confusion counts and rates. |
| `model_recovery_report.html` | Summary tables and confusion matrices. |
| `manifest.json` | Recovery configuration, seeds, hashes, classifier settings, and row counts. |

## Repository structure

```text
lucuna/
  __init__.py
  __main__.py
  config.py
  simulation.py
  metrics.py
  analysis.py
  recovery_config.py
  recovery.py
  recovery_output.py
  cli.py
configs/
  pilot.json
  pilot_preview.json
  interventions.json
  recovery.json
  recovery_preview.json
tests/
docs/
  RESEARCH_DESIGN.md
  BATCH_02_ANALYSIS_PROTOCOL.md
  BATCH_02_RESULTS.md
  Lucuna_Beginner_Research_Guide.html
  Lucuna_Beginner_Research_Guide.pdf
examples/
  pilot_preview_aggregate.csv
  recovery_preview/
  recovery_full/
scripts/
  package_release.py
```

## Scope and next steps

Batch 01 is complete. Batch 02 implements model and parameter recovery, confusion matrices, held-out seeds, observation noise, and intervention comparisons. The current classifier is deliberately simple and transparent.

Remaining work includes sensitivity to alternative rule forms, stronger likelihood-based or simulation-based classifiers, and possible published-data validation. These are separate follow-up steps, not claims made by the current pipeline.

## Repository setup

The archive contains repository files at its top level and does not include Git metadata. Extract it into the cloned `Lucuna` repository and review the diff before committing.

```bash
unzip /path/to/Lucuna_Batch_02.zip -d .
git status
git add .
git commit -m "Add Lucuna Batch 02 model recovery"
git push origin main
```

To recreate the archive:

```bash
python scripts/package_release.py --output Lucuna_Batch_02.zip
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).

## Reproducibility and limitations

- No external services or runtime dependencies are required.
- Seeds, effective configuration, and source/configuration hashes are recorded locally in manifests.
- The same seed is reused across conditions. Separate random streams isolate initialization, retrieval noise, observation noise, mechanism draws, and nulls.
- The rules are deliberately simplified. They are not fitted to human data and should not be interpreted as evidence for a psychological mechanism.
- Recovery accuracy is conditional on the selected classifier, feature sets, parameter ranges, and seeds.
- Related work exists. This repository does not claim that the broad topic is unstudied. See `docs/RESEARCH_DESIGN.md` for references and limitations.
