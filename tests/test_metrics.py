import random
import unittest
from collections import Counter

from lucuna.metrics import (
    degree_preserving_shuffle,
    jaccard_masks,
    mask_from_items,
    mean_jaccard,
    permutation_chance,
    speaker_overlap,
    top_item_share,
    uniform_chance_jaccard,
    unique_facts,
)


class MetricTests(unittest.TestCase):
    def test_jaccard_and_mean(self):
        self.assertEqual(jaccard_masks(mask_from_items({0, 1}), mask_from_items({1, 2})), 1 / 3)
        self.assertEqual(jaccard_masks(0, 0), 1.0)
        self.assertAlmostEqual(mean_jaccard([{0, 1}, {1, 2}, {0, 1}]), 5 / 9)

    def test_uniform_chance_is_exact(self):
        self.assertAlmostEqual(uniform_chance_jaccard(4, 2), 7 / 18)
        self.assertEqual(uniform_chance_jaccard(4, 4), 1.0)
        self.assertEqual(uniform_chance_jaccard(4, 0), 1.0)

    def test_diversity_and_speaker_overlap(self):
        sets = [{0, 1}, {0, 2}, {0, 3}]
        self.assertEqual(unique_facts(sets), 4)
        self.assertEqual(top_item_share(sets), 1.0)
        self.assertAlmostEqual(speaker_overlap([{0, 1}, {0, 2}, {0, 1}], 0), 2 / 3)

    def test_switches_preserve_row_and_item_margins(self):
        sets = [{0, 1}, {1, 2}, {0, 2}, {0, 3}]
        original_counts = Counter(item for items in sets for item in items)
        shuffled = degree_preserving_shuffle(sets, random.Random(7), 100)
        self.assertEqual([len(items) for items in shuffled], [2, 2, 2, 2])
        self.assertEqual(Counter(item for items in shuffled for item in items), original_counts)
        self.assertEqual(sets, [{0, 1}, {1, 2}, {0, 2}, {0, 3}])

    def test_null_is_seeded_and_bounded(self):
        sets = [{0, 1}, {1, 2}, {0, 2}, {0, 3}]
        first = permutation_chance(sets, permutations=10, pairs=0, swaps=100, rng=random.Random(9))
        second = permutation_chance(sets, permutations=10, pairs=0, swaps=100, rng=random.Random(9))
        self.assertEqual(first, second)
        self.assertGreaterEqual(first[0], 0)
        self.assertLessEqual(first[0], 1)
        self.assertGreaterEqual(first[1], 0)

    def test_identical_sets_and_disabled_null(self):
        self.assertEqual(permutation_chance([{0, 1}, {0, 1}], permutations=5, pairs=0, swaps=10, rng=random.Random(1)), (1.0, 0.0))
        self.assertEqual(permutation_chance([{0}, {1}], permutations=0, pairs=0, swaps=10, rng=random.Random(1)), (None, None))


if __name__ == "__main__":
    unittest.main()
