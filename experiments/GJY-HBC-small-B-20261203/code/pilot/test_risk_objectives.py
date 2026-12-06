import unittest

from query_tasks import generate_query_tasks
from risk_objectives import (
    cvar_objective,
    optimize_risk,
    per_query_objectives,
    run_risk_comparison,
)
from sweep_objectives import random_logits


class RiskObjectiveTest(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_query_tasks(seed=100)
        self.logits = random_logits(100100)

    def test_cvar_gradient_matches_finite_difference(self):
        alpha = 0.5
        epsilon = 1e-6
        for slot in range(2):
            plus = [list(row) for row in self.logits]
            minus = [list(row) for row in self.logits]
            plus[slot][0] += epsilon
            minus[slot][0] -= epsilon
            numerical = (
                cvar_objective(per_query_objectives(plus, self.tasks), alpha).value
                - cvar_objective(per_query_objectives(minus, self.tasks), alpha).value
            ) / (2 * epsilon)
            analytical = cvar_objective(
                per_query_objectives(self.logits, self.tasks), alpha
            ).gradient[slot][0]
            self.assertLessEqual(abs(numerical - analytical), 2e-6)

    def test_full_cvar_equals_query_mean(self):
        queries = per_query_objectives(self.logits, self.tasks)
        cvar = cvar_objective(queries, 1.0)
        expected = sum(query.value for query in queries) / len(queries)
        self.assertAlmostEqual(cvar.value, expected, places=12)

    def test_cvar_optimization_improves_worst_query(self):
        records = optimize_risk(self.logits, self.tasks, "cvar", steps=20)
        self.assertGreater(
            records[-1]["coverage"]["min_query_success"],
            records[0]["coverage"]["min_query_success"],
        )

    def test_risk_comparison_supports_selected_modes(self):
        results = run_risk_comparison([100], steps=2, modes=("mean", "cvar"))
        self.assertEqual(set(results), {"mean", "cvar"})
        for items in results.values():
            self.assertEqual(len(items), 1)


if __name__ == "__main__":
    unittest.main()
