import math
import unittest

from neural.permutation_sensitivity import run_permutation_sensitivity


class PermutationSensitivityTest(unittest.TestCase):
    def test_metrics_are_finite_and_loss_decreases(self):
        result = run_permutation_sensitivity(
            slots=4,
            hidden_size=32,
            vocab_size=64,
            steps=5,
            batch_size=4,
            permutations=3,
        )
        for value in result.values():
            self.assertTrue(math.isfinite(value))
        self.assertGreaterEqual(result["final_gap_mean"], 0)
        self.assertLess(result["final_loss"], result["initial_loss"])


if __name__ == "__main__":
    unittest.main()
