import unittest
from fractions import Fraction

from scr_math import crossover_stats, product_distribution
from scr_sampling import estimate_crossover, wilson_interval


class CrossoverSamplingTest(unittest.TestCase):
    def assertClose(self, actual, expected, tolerance):
        self.assertLessEqual(abs(actual - expected), tolerance, (actual, expected, tolerance))

    def test_two_mode_estimates_match_exact_values(self):
        distribution = product_distribution(
            [
                [Fraction(1, 2), Fraction(1, 2)],
                [Fraction(1, 3), Fraction(2, 3)],
            ]
        )

        def success(block):
            return Fraction(int(block in {(0, 0), (1, 1)}))

        exact = crossover_stats(distribution, success)
        estimate = estimate_crossover(distribution, success, trials=30000, seed=20261128)
        self.assertClose(estimate.z_hat, float(exact.z), 0.02)
        self.assertClose(estimate.kappa_hat, float(exact.kappa), 0.03)
        self.assertClose(estimate.j_cross_hat, float(exact.j_cross), 0.02)
        self.assertClose(estimate.independent_triple_hat, float(exact.independent_triple), 0.02)
        self.assertClose(
            estimate.crossover_minus_independent_hat,
            float(exact.crossover_minus_independent),
            0.02,
        )
        self.assertTrue(estimate.z_interval[0] <= float(exact.z) <= estimate.z_interval[1])
        self.assertTrue(
            estimate.kappa_interval[0] <= float(exact.kappa) <= estimate.kappa_interval[1]
        )
        self.assertGreater(estimate.successful_parent_pairs, 0)
        self.assertGreater(estimate.unique_crossed_blocks, 0)

    def test_even_parity_estimates_match_exact_values(self):
        distribution = product_distribution([[Fraction(1, 2), Fraction(1, 2)]] * 8)

        def success(block):
            return Fraction(int(sum(block) % 2 == 0))

        exact = crossover_stats(distribution, success)
        estimate = estimate_crossover(distribution, success, trials=12000, seed=83)
        self.assertClose(estimate.z_hat, 0.5, 0.03)
        self.assertClose(estimate.kappa_hat, 0.5, 0.04)
        self.assertClose(estimate.j_cross_hat, 0.125, 0.025)
        self.assertClose(estimate.independent_triple_hat, 0.125, 0.025)
        self.assertClose(estimate.crossover_minus_independent_hat, 0.0, 0.025)

    def test_deterministic_distribution_has_exact_extreme_estimates(self):
        distribution = product_distribution([[1, 0], [0, 1]])
        estimate = estimate_crossover(
            distribution,
            lambda block: Fraction(1),
            trials=128,
            seed=5,
        )
        self.assertEqual(estimate.z_hat, 1)
        self.assertEqual(estimate.kappa_hat, 0)
        self.assertEqual(estimate.j_cross_hat, 1)
        self.assertEqual(estimate.independent_triple_hat, 1)
        self.assertEqual(estimate.crossover_minus_independent_hat, 0)
        self.assertEqual(estimate.successful_parent_pairs, 128)
        self.assertEqual(estimate.unique_crossed_blocks, 1)

    def test_zero_success_reports_undefined_kappa(self):
        distribution = product_distribution([[Fraction(1, 2), Fraction(1, 2)]] * 2)
        estimate = estimate_crossover(
            distribution,
            lambda block: Fraction(0),
            trials=100,
            seed=7,
        )
        self.assertEqual(estimate.z_hat, 0)
        self.assertIsNone(estimate.kappa_hat)
        self.assertIsNone(estimate.kappa_interval)
        self.assertEqual(estimate.successful_parent_pairs, 0)
        self.assertEqual(estimate.j_cross_hat, 0)

    def test_sampling_is_reproducible(self):
        distribution = product_distribution([[Fraction(1, 2), Fraction(1, 2)]] * 3)
        arguments = (distribution, lambda block: Fraction(int(sum(block) == 2)))
        first = estimate_crossover(*arguments, trials=200, seed=19)
        second = estimate_crossover(*arguments, trials=200, seed=19)
        self.assertEqual(first, second)

    def test_wilson_interval_has_no_empty_sample_estimate(self):
        self.assertIsNone(wilson_interval(0, 0))
        low, high = wilson_interval(5, 10)
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 0.5)


if __name__ == "__main__":
    unittest.main()
