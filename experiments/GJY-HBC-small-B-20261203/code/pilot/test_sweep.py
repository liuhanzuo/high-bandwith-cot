import unittest

from optimization import entropy_value_gradient, optimize
from sweep_objectives import random_logits, run_seed_sweep


class SeedSweepTest(unittest.TestCase):
    def test_entropy_gradient_matches_finite_difference(self):
        logits = [[0.1, -0.2, 0.3], [0.4, 0.2, -0.1]]
        epsilon = 1e-6
        for slot in range(2):
            for token in range(3):
                plus = [list(row) for row in logits]
                minus = [list(row) for row in logits]
                plus[slot][token] += epsilon
                minus[slot][token] -= epsilon
                numerical = (
                    entropy_value_gradient(plus).value - entropy_value_gradient(minus).value
                ) / (2 * epsilon)
                analytical = entropy_value_gradient(logits).gradient[slot][token]
                self.assertLessEqual(abs(numerical - analytical), 1e-7)

    def test_sweep_is_reproducible_and_summarized(self):
        first = run_seed_sweep([100, 101], steps=5)
        second = run_seed_sweep([100, 101], steps=5)
        self.assertEqual(first, second)
        for objective, metrics in first["summary"].items():
            self.assertEqual(len(first["runs"][objective]), 2)
            self.assertLessEqual(metrics["final_survival_min"], metrics["final_survival_mean"])
            self.assertGreaterEqual(metrics["final_survival_max"], metrics["final_survival_mean"])

    def test_zero_entropy_weight_is_identical_to_default(self):
        logits = random_logits(7, slots=2, vocabulary=2)
        success = lambda block: int(block in {(0, 0), (1, 1)})
        default = optimize(logits, success, "survival", 3, 0.2)
        explicit = optimize(logits, success, "survival", 3, 0.2, entropy_weight=0.0)
        self.assertEqual(default, explicit)


if __name__ == "__main__":
    unittest.main()
