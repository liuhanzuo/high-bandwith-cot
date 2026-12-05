import unittest
from fractions import Fraction

from scr_math import (
    crossover_stats,
    expectation,
    nontrivial_masks,
    product_distribution,
    success_conditioned_distribution,
    unconditioned_crossover_distribution,
)


class SuccessConditionedRecombinationTest(unittest.TestCase):
    def test_unconditioned_crossover_preserves_every_fixed_mask_distribution(self):
        distribution = product_distribution(
            [
                [Fraction(2, 3), Fraction(1, 3)],
                [Fraction(1, 4), Fraction(3, 4)],
                [Fraction(2, 5), Fraction(3, 5)],
            ]
        )
        for mask in nontrivial_masks(3):
            with self.subTest(mask=mask):
                self.assertEqual(
                    unconditioned_crossover_distribution(distribution, mask),
                    distribution,
                )

    def test_two_mode_example_has_exact_conditioned_moments(self):
        distribution = product_distribution(
            [
                [Fraction(1, 2), Fraction(1, 2)],
                [Fraction(1, 3), Fraction(2, 3)],
            ]
        )

        def success(block):
            return Fraction(int(block in {(0, 0), (1, 1)}))

        conditioned = success_conditioned_distribution(distribution, success)
        self.assertEqual(
            conditioned,
            {(0, 0): Fraction(1, 3), (1, 1): Fraction(2, 3)},
        )

        stats = crossover_stats(distribution, success)
        self.assertEqual(stats.z, Fraction(1, 2))
        self.assertEqual(stats.kappa, Fraction(4, 9))
        self.assertEqual(stats.j_cross, Fraction(5, 36))
        self.assertEqual(stats.j_cross, stats.z**2 * (1 - stats.kappa))
        self.assertEqual(stats.independent_triple, Fraction(1, 8))
        self.assertEqual(stats.crossover_minus_independent, Fraction(1, 72))

    def test_eight_bit_even_parity_is_pairwise_independent_but_not_recombinable(self):
        distribution = product_distribution([[Fraction(1, 2), Fraction(1, 2)]] * 8)

        def success(block):
            return Fraction(int(sum(block) % 2 == 0))

        conditioned = success_conditioned_distribution(distribution, success)
        self.assertEqual(len(conditioned), 128)
        for i in range(8):
            for j in range(i + 1, 8):
                for pair in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    probability = expectation(
                        conditioned,
                        lambda block, i=i, j=j, pair=pair: int((block[i], block[j]) == pair),
                    )
                    self.assertEqual(probability, Fraction(1, 4))

        stats = crossover_stats(distribution, success)
        self.assertEqual(stats.z, Fraction(1, 2))
        self.assertEqual(stats.kappa, Fraction(1, 2))
        self.assertEqual(stats.j_cross, Fraction(1, 8))
        self.assertEqual(stats.j_cross, stats.z**2 * (1 - stats.kappa))

    def test_all_success_has_zero_kappa(self):
        distribution = product_distribution(
            [[Fraction(1, 3), Fraction(2, 3)], [Fraction(3, 5), Fraction(2, 5)]]
        )
        stats = crossover_stats(distribution, lambda block: Fraction(1))
        self.assertEqual(stats.kappa, 0)
        self.assertEqual(stats.j_cross, 1)

    def test_deterministic_success_has_zero_kappa(self):
        distribution = product_distribution([[1, 0], [0, 1]])
        stats = crossover_stats(distribution, lambda block: Fraction(1))
        self.assertEqual(stats.z, 1)
        self.assertEqual(stats.kappa, 0)

    def test_zero_success_is_undefined(self):
        distribution = product_distribution([[Fraction(1, 2), Fraction(1, 2)]] * 2)
        with self.assertRaisesRegex(ValueError, "Z = 0"):
            crossover_stats(distribution, lambda block: Fraction(0))


if __name__ == "__main__":
    unittest.main()
