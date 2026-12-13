# Lucuna

**Version:** 0.1.0 | **Batch:** 01

## Research question

Under what conditions can peer copying, shared retrieval cues, and selective forgetting produce indistinguishable patterns of group recall, and what observations or interventions can distinguish among these mechanisms?

## Overview

Lucuna is a reproducible Python simulation of group recall agreement. Each virtual agent starts with the same fact set and recalls a fixed number of items each round. Conditions vary peer copying, shared retrieval cues, and selective forgetting. The project compares observable agreement patterns and identifies observations or interventions that may distinguish the mechanisms.

This is **Batch 01: the simulation foundation**. It does not claim a new psychological effect, identify a model from human data, or establish that the mechanisms are indistinguishable.

## Requirements and validation

Python 3.10 or later is required. The simulation uses only the Python standard library. No runtime dependencies are required to run it from this directory.

```bash
python -m lucuna --help
python -m lucuna validate --config configs/pilot.json
python -m lucuna run --config configs/pilot_preview.json --output results/pilot_preview
python -m unittest discover -s tests -v
```

The preview configuration uses 20 agents, 24 facts, top-5 recall, 12 rounds, and seeds `1, 2, 3`. It writes CSV files and a JSON manifest to `results/pilot_preview/`.

## Pilot configuration

```bash
python -m lucuna run --config configs/pilot.json --output results/pilot
```

The default pilot uses **20 agents, 24 facts, top-5 recall, 100 rounds, and 20 seeds** across seven conditions. `recalls.csv` records full recall order and can be large (approximately 1.4 million rows at the default scale). To run the same pilot without that file:

```bash
python -m lucuna run --config configs/pilot.json --output results/pilot_summary --no-recalls
```

To run a smaller seed set:

```bash
python -m lucuna run --config configs/pilot.json --output results/three_seeds --seeds 1,2,3
```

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

With fixed tie order and zero retrieval noise, private RIF can be unobservable because it suppresses competitors that the agent was already not recalling. This is an identifiability edge case under the default settings.

## Interventions

```bash
python -m lucuna run --config configs/interventions.json --output results/interventions
```

- `mute_communication`: stops peer copying and social co-retrieval updates from the intervention round onward.
- `remove_cue`: stops further shared-cue boosts; existing boosts decay toward baseline.
- `swap_cue`: switches the shared cue to another category.
- `force_private_recall`: adds a fixed private practice set; only `private_rif` uses it. It does not replace public recall output.

All interventions are explicit configuration switches. `none` is the comparison condition.

## Outputs

| File | Contents |
| --- | --- |
| `facts.csv` | Fact IDs, categories, starting strengths, and cue/probe membership. |
| `rounds.csv` | Per-round agreement, chance baselines, diversity, speaker overlap, and intervention flags. |
| `recalls.csv` | Observed recall order plus latent `true_fact`; omitted with `--no-recalls`. |
| `summary.csv` | One row per model, intervention, and seed, including pre/post and final metrics. |
| `aggregate.csv` | Means and sample standard deviations across seeds. |
| `config.json` | Effective configuration, including command-line overrides. |
| `manifest.json` | Exact seeds, configuration/source hashes, Python version, timestamps, and row counts. |

`agreement_jaccard` is the mean pairwise Jaccard overlap. `chance_jaccard` is a seeded permutation null that preserves each agent's recall-set size and each item's observed popularity. `agreement_above_chance` is observed agreement minus that conditional null. Complete consensus can make the conditional null equal the observed value because it conditions on observed item popularity.

`uniform_chance_jaccard` is an exact baseline for independent uniform recall sets. `agreement_above_uniform_chance` is observed agreement minus that baseline. The permutation null is Monte Carlo; increase `null_permutations` and `null_swaps` for final analyses. `unique_facts` is the union of facts recalled by the group.

`retrieval_noise` changes latent ranking. `observation_noise` replaces some logged items with un-recalled items while preserving set size; it does not change internal updates. With observation noise enabled, `fact` is observed and `true_fact` is latent.

## Repository structure

```text
lucuna/
  __init__.py
  __main__.py
  config.py
  simulation.py
  metrics.py
  analysis.py
  cli.py
configs/
  pilot.json
  pilot_preview.json
  interventions.json
tests/
docs/
  RESEARCH_DESIGN.md
examples/
  pilot_preview_aggregate.csv
scripts/
  package_release.py
```

## Batch 01 scope and planned extensions

Included: seven conditions, seeded runs, configuration validation, agreement metrics, fixed-margin and uniform chance baselines, full recall order, intervention switches, summaries, manifests, tests, and continuous integration.

Deferred to Batch 02: model and parameter recovery, confusion matrices, held-out-seed classification, sensitivity analyses across alternative rule forms, and published-data validation.

## Repository setup

The archive contains repository files at its top level and does not include Git metadata. Extract it into the cloned `Lucuna` repository and review the diff before committing.

```bash
unzip /path/to/Lucuna_Batch_01.zip -d .
git status
git add .
git commit -m "Add Lucuna Batch 01 simulation foundation"
git push origin main
```

To recreate the archive:

```bash
python scripts/package_release.py --output Lucuna_Batch_01.zip
```

## Reproducibility and limitations

- No external services or runtime dependencies are required.
- Seeds, effective configuration, and source/configuration hashes are recorded locally in `manifest.json`.
- The same seed is reused across conditions. Separate random streams isolate initialization, retrieval noise, observation noise, mechanism draws, and nulls.
- The rules are deliberately simplified. They are not fitted to human data and should not be interpreted as evidence for a psychological mechanism.
- Related work exists. This repository does not claim that the broad topic is unstudied. See `docs/RESEARCH_DESIGN.md` for references and limitations.
