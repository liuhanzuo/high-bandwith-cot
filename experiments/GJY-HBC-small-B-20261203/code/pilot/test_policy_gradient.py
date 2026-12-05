import unittest

from dag_tasks import block_verifier, generate_dag_task
from policy_gradient import FiniteProductPolicy, evaluate_policy
from scr_math import crossover_stats


def two_mode_success(block):
    return int(block in {(0, 0), (1, 1)})


def finite_difference(logits, success, key, slot, token, epsilon=1e-5):
    plus = [list(row) for row in logits]
    minus = [list(row) for row in logits]
    plus[slot][token] += epsilon
    minus[slot][token] -= epsilon
    return (
        evaluate_policy(plus, success)[key].value
        - evaluate_policy(minus, success)[key].value
    ) / (2 * epsilon)


class PolicyGradientTest(unittest.TestCase):
    def test_values_match_exact_rational_computation(self):
        logits = [[0.1, -0.2], [0.3, 0.7]]
        evaluated = evaluate_policy(logits, two_mode_success)
        exact = crossover_stats(
            FiniteProductPolicy(logits).distribution,
            two_mode_success,
        )
        self.assertAlmostEqual(evaluated["z"].value, float(exact.z), places=12)
        self.assertAlmostEqual(evaluated["cross"].value, float(exact.j_cross), places=12)
        self.assertAlmostEqual(evaluated["independent"].value, float(exact.independent_triple), places=12)
        self.assertAlmostEqual(evaluated["contrast"].value, float(exact.crossover_minus_independent), places=12)
        self.assertAlmostEqual(evaluated["survival"].value, 1 - float(exact.kappa), places=12)

    def test_all_gradients_match_finite_differences(self):
        logits = [[0.1, -0.2], [0.3, 0.7]]
        evaluated = evaluate_policy(logits, two_mode_success)
        for key in ("z", "cross", "independent", "contrast", "survival"):
            for slot in range(2):
                for token in range(2):
                    with self.subTest(key=key, slot=slot, token=token):
                        numerical = finite_difference(logits, two_mode_success, key, slot, token)
                        analytical = evaluated[key].gradient[slot][token]
                        self.assertLessEqual(abs(numerical - analytical), 2e-6)

    def test_symmetric_two_mode_initialization_is_stationary(self):
        evaluated = evaluate_policy([[0.0, 0.0], [0.0, 0.0]], two_mode_success)
        self.assertEqual(evaluated["survival"].value, 0.5)
        self.assertEqual(evaluated["survival"].gradient, [[0.0, 0.0], [0.0, 0.0]])

    def test_survival_gradient_ascent_reduces_kappa(self):
        logits = [[0.1, -0.2], [0.3, 0.7]]
        before = evaluate_policy(logits, two_mode_success)["survival"].value
        for _ in range(100):
            objective = evaluate_policy(logits, two_mode_success)["survival"]
            for slot in range(2):
                for token in range(2):
                    logits[slot][token] += 0.2 * objective.gradient[slot][token]
        after = evaluate_policy(logits, two_mode_success)["survival"].value
        self.assertGreater(after, before + 0.1)
        self.assertLess(1 - after, 1 - before)

    def test_dag_shared_offset_policy_has_analytical_metrics(self):
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=41)
        success = block_verifier(task, 0)
        evaluated = evaluate_policy([[0.0] * 5] * 3, success)
        self.assertAlmostEqual(evaluated["z"].value, 1 / 25, places=12)
        self.assertAlmostEqual(evaluated["survival"].value, 1 / 5, places=12)
        self.assertAlmostEqual(evaluated["cross"].value, 1 / 3125, places=12)
        self.assertAlmostEqual(evaluated["independent"].value, 1 / 15625, places=12)

    def test_dag_survival_gradient_matches_finite_difference(self):
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=42)
        success = block_verifier(task, 0)
        logits = [[0.0, 0.1, -0.1, 0.2, -0.2]] * 3
        evaluated = evaluate_policy(logits, success)
        numerical = finite_difference(logits, success, "survival", 0, 0)
        self.assertLessEqual(abs(numerical - evaluated["survival"].gradient[0][0]), 2e-6)


if __name__ == "__main__":
    unittest.main()
