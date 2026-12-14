# Lucuna Research Design

**Version:** 0.2.0 | **Batches:** 01 and 02

## Research question

Under what conditions can peer copying, shared retrieval cues, and selective forgetting produce indistinguishable patterns of group recall, and what observations or interventions can distinguish among these mechanisms?

## Scope

Batch 01 implements a transparent computational simulation. Batch 02 adds held-out model and parameter recovery across observation sets. This work does not fit human data or establish novelty. The recovery result is conditional on the selected classifier, feature sets, parameter ranges, and seeds; it is not a claim that one mechanism is universally true.

## State and recall

- There are `agents` virtual agents and `facts` facts.
- Facts are assigned round-robin to `categories`: fact `i` belongs to `i % categories`.
- Each agent has accessibility `a[i,f]` for every fact, bounded to `[0, 1]`.
- Initial accessibility is `initial_strength` plus an optional deterministic item spread. The default spread is zero, so all facts start equally accessible.
- Each agent has a seeded, fixed tie order. With no retrieval noise, ties do not change across rounds.
- Each round, agents recall the top `top_k` facts by accessibility. Optional retrieval noise is added only for ranking.
- A seeded speaker order rotates through all agents. The speaker recalls first; listeners may receive its current true recall before producing their own recall.

## Common update

Before round `t > 1`, accessibility recovers toward its fixed starting value:

```text
a[i,f] <- a[i,f] + recovery_rate * (initial_strength[f] - a[i,f])
```

Model-specific changes are then applied. All changes are clipped to `[0, 1]`. Recovery is a modeling assumption, not an empirical estimate of human memory decay.

## Model conditions

| Condition | Change |
| --- | --- |
| `baseline` | No model-specific change. |
| `random_forgetting` | Each agent loses `forgetting_rate` on a random subset of facts; targets are independent of recall and category. |
| `selective_decay` | Every agent loses `forgetting_rate` on facts in one fixed category, independent of recall. |
| `peer_copying` | Each listener gains `copy_strength` on the current speaker's recalled facts. |
| `shared_cue` | Every agent gains `cue_strength` on the same cue facts each round. |
| `private_rif` | Each agent's previous recall is practice; related facts not in that practice set lose `rif_strength`. |
| `social_rif` | Each listener covertly retrieves each speaker fact with `co_retrieval_probability`. Related facts not mentioned by the speaker lose `rif_strength`. No direct boost is applied to speaker facts. |

For retrieval-induced forgetting, a competitor is suppressed once per round even if several practiced facts share its category. `social_rif` protects all speaker-mentioned facts from suppression, but only covertly retrieved facts trigger suppression. The speaker's own recall does not automatically activate private RIF in `social_rif`; the conditions are isolated for comparison.

## Interventions

- `mute_communication`: from `intervention_start`, peer copying and social co-retrieval updates stop. The speaker is still logged, but `communication_active=0`.
- `remove_cue`: from `intervention_start`, shared-cue boosts stop. Existing boosts recover gradually toward baseline.
- `swap_cue`: from `intervention_start`, shared-cue boosts move to `alternate_cue_category`.
- `force_private_recall`: from `intervention_start`, a fixed private probe set is added to the practice set in `private_rif`. It does not replace public recall and does not trigger social RIF.

Intervention flags are logged every round. A non-target model can serve as a negative control. For example, muting communication should not directly change `shared_cue` or `private_rif`.

## Metrics

For recall sets `A` and `B`:

```text
Jaccard(A,B) = |A ∩ B| / |A ∪ B|
```

- `agreement_jaccard`: mean Jaccard across all unordered agent pairs.
- `chance_jaccard`: mean Jaccard under a seeded permutation null. The null uses degree-preserving switches so each agent keeps its recall-set size and each item keeps its observed popularity.
- `chance_jaccard_sd`: sample standard deviation across null permutations. This measures Monte Carlo variation, not inferential uncertainty.
- `agreement_above_chance`: observed Jaccard minus the conditional null mean. This is a difference, not a normalized index. If all agents recall identical sets, the fixed-margin null can equal the observed value because it conditions on observed item popularity.
- `uniform_chance_jaccard`: exact expected Jaccard for two independent uniform fixed-size recall sets. This baseline does not condition on observed popularity.
- `agreement_above_uniform_chance`: observed Jaccard minus the uniform baseline.
- `unique_facts`: size of the union of recalled facts across agents.
- `top_item_share`: highest item frequency divided by the number of agents.
- `speaker_overlap`: mean Jaccard between the current speaker and all listeners.
- `true_agreement_jaccard`: agreement on latent recall before observation noise.

`null_permutations=0` disables the conditional null and leaves its fields empty; the exact uniform baseline remains available. `null_pairs=0` evaluates all agent pairs; a positive value samples that many pairs per permutation. `null_swaps=0` uses `max(20, agents * top_k)` switch attempts. The default conditional null is Monte Carlo; increase both permutations and swaps for final analyses.

## Noise and identifiability

- `retrieval_noise` perturbs latent ranking and can affect state and future recall.
- `observation_noise` replaces some logged items with facts outside the true recalled set, preserving set size and uniqueness. It does not affect internal updates or peer messages.
- `recalls.csv` stores `fact` (observed) and `true_fact` (latent). Metrics use observed recall; `true_agreement_jaccard` is provided for diagnostics.
- Batch 02 classifies models and selected parameter-grid values using held-out seeds, confusion matrices, and sensitivity to observation noise. See `BATCH_02_ANALYSIS_PROTOCOL.md` for feature definitions and interpretation limits.
- Alternative rule-form sensitivity and published-data validation remain separate follow-up work.

## Reproducibility

- The same seed is reused across conditions for common random numbers.
- Separate deterministic streams are used for tie order, speaker order, retrieval noise, observation noise, mechanism draws, and nulls.
- `config.json` stores the effective configuration after command-line overrides.
- `manifest.json` stores exact seeds, configuration hash, source hash, Python version, timestamps, and row counts.
- The simulation is deterministic for a given code version, configuration, and seed. Python version is logged because numerical and random-number behavior can differ across versions.

## Related work and limitations

These references are conceptual anchors, not a systematic novelty review:

- Anderson, Bjork & Bjork (1994), retrieval-induced forgetting: https://bjorklab.psych.ucla.edu/wp-content/uploads/sites/13/2016/07/Anderson_RBjork_EBjork_1994.pdf
- Coman & Hirst (2015), socially shared retrieval-induced forgetting and concurrent retrieval: https://pubmed.ncbi.nlm.nih.gov/25938179/
- Abel & Bäuml (2020), within-individual and socially shared RIF: https://pubmed.ncbi.nlm.nih.gov/31286453/
- Mannering et al. (2024), collaborative-memory models using others' recall as cues: https://rajarammemorylab.com/wp-content/uploads/2024/11/Mannering-Rajaram-Shiffrin-Jones-MC-2024.pdf
- Singer et al. (2021), agent simulations of forgetting and group epistemic outcomes: https://doi.org/10.1007/s11229-019-02409-0

The model is not evidence that real socially shared retrieval-induced forgetting is caused by suppression, that copying and suppression are interchangeable, or that group agreement implies influence. Published-data validation is deferred to a later batch.
