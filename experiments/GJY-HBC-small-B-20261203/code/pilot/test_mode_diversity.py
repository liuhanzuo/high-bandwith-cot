import unittest

from dag_tasks import generate_dag_task
from mode_diversity import (
    diversity_metrics,
    encoded_integer_block,
    offset_mode_masses,
    run_mode_report,
)


class ModeDiversityTest(unittest.TestCase):
    def setUp(self):
        self.task = generate_dag_task(width=2, depth=1, modulus=5, seed=100)

    def test_uniform_policy_covers_all_five_modes(self):
        metrics = diversity_metrics(offset_mode_masses([[0.0] * 5] * 3, self.task))
        self.assertAlmostEqual(metrics["z"], 1 / 25, places=12)
        self.assertAlmostEqual(metrics["effective_mode_count"], 5.0, places=12)
        self.assertAlmostEqual(metrics["dominant_mode_share"], 0.2, places=12)

    def test_deterministic_policy_has_one_effective_mode(self):
        block = encoded_integer_block(self.task, 0, 2)
        logits = [[-20.0] * 5 for _ in range(3)]
        for slot, token in enumerate(block):
            logits[slot][token] = 20.0
        metrics = diversity_metrics(offset_mode_masses(logits, self.task))
        self.assertAlmostEqual(metrics["z"], 1.0, places=12)
        self.assertAlmostEqual(metrics["effective_mode_count"], 1.0, places=12)
        self.assertAlmostEqual(metrics["dominant_mode_share"], 1.0, places=12)

    def test_zero_success_mass_has_undefined_dominant_share(self):
        metrics = diversity_metrics([0.0] * 5)
        self.assertEqual(metrics["effective_mode_count"], 0.0)
        self.assertIsNone(metrics["dominant_mode_share"])

    def test_mode_report_uses_final_policies(self):
        report = run_mode_report([100], steps=2)
        for items in report.values():
            self.assertEqual(len(items), 1)
            self.assertIn("effective_mode_count", items[0])


if __name__ == "__main__":
    unittest.main()
