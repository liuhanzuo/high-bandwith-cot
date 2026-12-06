import unittest

from dag_tasks import block_verifier, generate_dag_task
from diagnostics import required_slot_sensitivities, success_information_by_slot


class DiagnosticsTest(unittest.TestCase):
    def test_independent_slot_has_no_ablation_effect_or_success_information(self):
        logits = [[0.1, -0.1], [0.2, -0.3]]
        success = lambda block: int(block[0] == 0)
        self.assertEqual(required_slot_sensitivities(logits, success), [1.0, 0.0])
        information = success_information_by_slot(logits, success)
        self.assertGreater(information[0], 0)
        self.assertAlmostEqual(information[1], 0.0, places=12)

    def test_dag_verifier_requires_every_slot(self):
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=100)
        success = block_verifier(task, 0)
        logits = [[0.0, 0.1, -0.1, 0.2, -0.2]] * 3
        sensitivities = required_slot_sensitivities(logits, success)
        for sensitivity in sensitivities:
            self.assertAlmostEqual(sensitivity, 1.0, places=12)
        information = success_information_by_slot(logits, success)
        self.assertTrue(all(value > 0 for value in information))

    def test_certain_success_carries_no_outcome_information(self):
        logits = [[0.0, 0.1], [0.2, -0.3]]
        self.assertEqual(
            success_information_by_slot(logits, lambda block: 1),
            [0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
