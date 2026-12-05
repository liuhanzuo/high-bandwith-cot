import unittest

from dag_tasks import block_verifier, generate_dag_task
from entropy_matching import calibrate_entropy, run_matched_sweep
from optimization import optimize
from sweep_objectives import random_logits


class EntropyMatchingTest(unittest.TestCase):
    def setUp(self):
        self.task = generate_dag_task(width=2, depth=1, modulus=5, seed=100)
        self.success = block_verifier(self.task, 0)
        self.logits = random_logits(100100)

    def test_calibration_recovers_a_known_entropy_target(self):
        reference = optimize(
            self.logits,
            self.success,
            "survival",
            20,
            0.2,
            entropy_weight=0.1,
        )[-1]
        matched = calibrate_entropy(
            self.logits,
            self.success,
            "survival",
            reference["mean_slot_entropy"],
            steps=20,
            learning_rate=0.2,
            tolerance=0.002,
        )
        self.assertLessEqual(abs(matched["entropy_error"]), 0.01)
        self.assertAlmostEqual(matched["final"]["survival"], reference["survival"], delta=0.03)

    def test_matched_sweep_includes_slot_diagnostics(self):
        items = run_matched_sweep([100], steps=5)
        self.assertEqual(len(items), 1)
        self.assertEqual(len(items[0]["required_slot_sensitivities"]), 3)
        self.assertEqual(len(items[0]["success_information_by_slot"]), 3)
        self.assertLessEqual(abs(items[0]["entropy_error"]), 0.02)


if __name__ == "__main__":
    unittest.main()
