import math
import unittest

from compare_objectives import run_comparison, two_mode_success
from optimization import OBJECTIVES, compare_objectives, optimize, policy_metrics


class OptimizationTest(unittest.TestCase):
    def test_entropy_metrics_cover_uniform_and_deterministic_policies(self):
        uniform = policy_metrics([[0.0, 0.0], [0.0, 0.0]], two_mode_success)
        self.assertAlmostEqual(uniform["mean_slot_entropy"], math.log(2), places=12)
        self.assertAlmostEqual(uniform["max_slot_probability"], 0.5, places=12)

        deterministic = policy_metrics([[20.0, -20.0], [20.0, -20.0]], two_mode_success)
        self.assertAlmostEqual(deterministic["mean_slot_entropy"], 0.0, places=12)
        self.assertAlmostEqual(deterministic["max_slot_probability"], 1.0, places=12)

    def test_history_records_initial_and_every_step(self):
        history = optimize([[0.1, -0.2], [0.3, 0.7]], two_mode_success, "survival", 5, 0.2, history=True)
        self.assertEqual(len(history), 6)
        self.assertEqual([record["step"] for record in history], list(range(6)))
        self.assertGreater(history[-1]["survival"], history[0]["survival"])

    def test_comparison_runs_every_control(self):
        runs = compare_objectives([[0.1, -0.2], [0.3, 0.7]], two_mode_success, 2, 0.2)
        self.assertEqual(set(runs), set(OBJECTIVES))
        for run in runs.values():
            self.assertIsNone(run["history"])
            self.assertEqual(run["final"]["step"], 2)

    def test_normalized_survival_outperforms_result_rl_on_dag_example(self):
        runs = run_comparison(steps=100, learning_rate=0.2)["dag_shared_offset"]
        survival = runs["survival"]["final"]["survival"]
        result_rl = runs["z"]["final"]["survival"]
        self.assertGreater(survival, result_rl + 0.5)
        self.assertLess(runs["survival"]["final"]["mean_slot_entropy"], runs["survival"]["initial"]["mean_slot_entropy"])


if __name__ == "__main__":
    unittest.main()
