import unittest
from dataclasses import asdict, replace

from lucuna.config import Config, MODELS
from lucuna.simulation import Simulator, intervention_flags, make_facts, simulate, suppression_targets


def small(**overrides):
    values = dict(
        agents=4, facts=8, categories=2, top_k=2, rounds=3, seeds=(1,),
        intervention_start=2, null_permutations=0, record_recalls=True,
    )
    values.update(overrides)
    return Config(**values).validated()


def event_fact_index(event):
    return int(event.fact[1:])


class SimulationTests(unittest.TestCase):
    def test_seed_reproducibility_and_different_tie_orders(self):
        config = small(rounds=4)
        first = simulate(config, "baseline", "none", 7)
        second = simulate(config, "baseline", "none", 7)
        self.assertEqual([asdict(row) for row in first.rounds], [asdict(row) for row in second.rounds])
        self.assertEqual([asdict(row) for row in first.recalls], [asdict(row) for row in second.recalls])
        self.assertNotEqual(Simulator(config, "baseline", "none", 7).tie_rank, Simulator(config, "baseline", "none", 8).tie_rank)

    def test_all_models_have_valid_recall_shapes(self):
        config = small()
        for model in MODELS:
            with self.subTest(model=model):
                result = simulate(config, model, "none", 3)
                self.assertEqual(len(result.rounds), 3)
                self.assertEqual(len(result.recalls), 3 * 4 * 2)
                for round_index in range(1, 4):
                    events = [event for event in result.recalls if event.round == round_index]
                    self.assertEqual(sum(event.is_speaker for event in events), config.top_k)
                    for agent in range(config.agents):
                        agent_events = [event for event in events if event.agent == agent]
                        self.assertEqual([event.rank for event in agent_events], [1, 2])
                        self.assertEqual(len({event.fact for event in agent_events}), 2)

    def test_baseline_stays_at_initial_strength(self):
        config = small(rounds=3)
        simulator = Simulator(config, "baseline", "none", 5)
        for round_index in range(1, 4):
            simulator.step(round_index)
            self.assertTrue(all(value == 0.6 for row in simulator.accessibility for value in row))
        self.assertEqual(len({tuple(row) for row in simulator.tie_rank}), config.agents)

    def test_peer_copying_boosts_speaker_items_only(self):
        config = small(copy_strength=0.2)
        simulator = Simulator(config, "peer_copying", "none", 7)
        metrics, events = simulator.step(1)
        speaker_items = {event_fact_index(event) for event in events if event.is_speaker}
        listener = next(agent for agent in range(config.agents) if agent != metrics.speaker_agent)
        for item in range(config.facts):
            expected = 0.8 if item in speaker_items else 0.6
            self.assertAlmostEqual(simulator.accessibility[listener][item], expected)
            self.assertAlmostEqual(simulator.accessibility[metrics.speaker_agent][item], 0.6)

    def test_social_rif_suppresses_without_direct_boost(self):
        config = small(rif_strength=0.2, co_retrieval_probability=1.0)
        simulator = Simulator(config, "social_rif", "none", 7)
        metrics, events = simulator.step(1)
        speaker_items = {event_fact_index(event) for event in events if event.is_speaker}
        listener = next(agent for agent in range(config.agents) if agent != metrics.speaker_agent)
        self.assertTrue(all(value <= 0.6 for value in simulator.accessibility[listener]))
        self.assertTrue(all(simulator.accessibility[listener][item] == 0.6 for item in speaker_items))
        self.assertTrue(any(value < 0.6 for value in simulator.accessibility[listener]))

    def test_private_rif_targets_related_unrecalled_only(self):
        config = small(rif_strength=0.12)
        facts = make_facts(config)
        self.assertEqual(suppression_targets({0}, facts), [2, 4, 6])
        simulator = Simulator(config, "private_rif", "none", 7)
        _, first_events = simulator.step(1)
        practiced = {event_fact_index(event) for event in first_events if event.agent == 0}
        simulator.step(2)
        targets = set(suppression_targets(practiced, facts))
        for item in range(config.facts):
            expected = 0.48 if item in targets else 0.6
            self.assertAlmostEqual(simulator.accessibility[0][item], expected)

    def test_selective_decay_is_not_recall_triggered(self):
        config = small(forgetting_rate=0.2, selective_decay_category=0)
        simulator = Simulator(config, "selective_decay", "none", 7)
        simulator.step(1)
        simulator.step(2)
        for agent in range(config.agents):
            for item in range(config.facts):
                expected = 0.4 if item % 2 == 0 else 0.6
                self.assertAlmostEqual(simulator.accessibility[agent][item], expected)

    def test_intervention_flags_and_mute(self):
        config = small(rounds=4, intervention_start=2, copy_strength=0.2, recovery_rate=0.0)
        self.assertEqual(intervention_flags(config, "mute_communication", 1), (True, True, 0, False))
        self.assertEqual(intervention_flags(config, "mute_communication", 2), (False, True, 0, False))
        self.assertEqual(intervention_flags(config, "remove_cue", 2), (True, False, None, False))
        self.assertEqual(intervention_flags(config, "swap_cue", 2), (True, True, 1, False))
        self.assertEqual(intervention_flags(config, "force_private_recall", 2), (True, True, 0, True))
        simulator = Simulator(config, "peer_copying", "mute_communication", 7)
        first, _ = simulator.step(1)
        state = [row[:] for row in simulator.accessibility]
        second, _ = simulator.step(2)
        listener = next(agent for agent in range(config.agents) if agent not in (first.speaker_agent, second.speaker_agent))
        self.assertEqual(simulator.accessibility[listener], state[listener])

    def test_forced_private_probe_is_private_and_immediate(self):
        config = small(intervention_start=1, private_probe_category=0, private_probe_size=2, rif_strength=0.2)
        simulator = Simulator(config, "private_rif", "force_private_recall", 7)
        metrics, _ = simulator.step(1)
        self.assertTrue(metrics.private_probe_active)
        for agent in range(config.agents):
            self.assertAlmostEqual(simulator.accessibility[agent][0], 0.6)
            self.assertAlmostEqual(simulator.accessibility[agent][2], 0.6)
            self.assertAlmostEqual(simulator.accessibility[agent][4], 0.4)
            self.assertAlmostEqual(simulator.accessibility[agent][6], 0.4)

    def test_observation_noise_does_not_change_true_recall(self):
        config = small(rounds=3)
        clean = simulate(config, "baseline", "none", 7)
        noisy = simulate(replace(config, observation_noise=1.0), "baseline", "none", 7)
        self.assertEqual([event.true_fact for event in clean.recalls], [event.true_fact for event in noisy.recalls])
        self.assertTrue(all(event.is_noisy for event in noisy.recalls))
        self.assertEqual([row.true_agreement_jaccard for row in clean.rounds], [row.true_agreement_jaccard for row in noisy.rounds])
        self.assertNotEqual([event.fact for event in clean.recalls], [event.fact for event in noisy.recalls])

    def test_record_recalls_can_be_disabled(self):
        result = simulate(small(record_recalls=False), "baseline", "none", 1)
        self.assertEqual(result.recalls, [])
        self.assertEqual(len(result.rounds), 3)

    def test_speaker_rotates(self):
        result = simulate(small(rounds=8), "baseline", "none", 1)
        order = [row.speaker_agent for row in result.rounds]
        self.assertEqual(len(set(order[:4])), 4)
        self.assertEqual(order[:4], order[4:])


if __name__ == "__main__":
    unittest.main()
