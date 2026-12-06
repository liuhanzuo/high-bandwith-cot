import random
import unittest

from dag_tasks import generate_dag_task
from group_offset import evaluate, grouped_layout, metrics, respects_groups, shared_layout
from policy_gradient import FiniteProductPolicy, evaluate_policy
from scr_math import mix, nontrivial_masks


def random_logits(seed, slots):
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(5)] for _ in range(slots)]


class GroupOffsetTest(unittest.TestCase):
    def test_fast_evaluator_matches_reference(self):
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=3)
        success, _ = shared_layout(task)
        logits = random_logits(1, 3)
        reference = evaluate_policy(logits, success)
        z, cross = evaluate(logits, success, nontrivial_masks(3))
        self.assertAlmostEqual(z.value, reference["z"].value, places=12)
        self.assertAlmostEqual(cross.value, reference["cross"].value, places=12)
        for row, ref_row in zip(cross.gradient, reference["cross"].gradient):
            for value, ref in zip(row, ref_row):
                self.assertAlmostEqual(value, ref, places=12)

    def test_grouped_verifier_accepts_independent_offsets(self):
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=5)
        success, groups = grouped_layout(task)
        legal = [block for block in FiniteProductPolicy(random_logits(0, 4)).blocks if success(block)]
        self.assertEqual(len(legal), 25)
        self.assertEqual(len({(block[0], block[2]) for block in legal}), 25)
        self.assertEqual(groups, [(0, 1), (2, 3)])

    def test_group_respecting_crossover_of_legal_parents_is_legal(self):
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=9)
        success, groups = grouped_layout(task)
        legal = [block for block in FiniteProductPolicy(random_logits(0, 4)).blocks if success(block)]
        respecting = [m for m in nontrivial_masks(4) if respects_groups(m, groups)]
        self.assertEqual(sorted(respecting), [3, 12])
        for a in legal:
            for b in legal:
                for mask in respecting:
                    self.assertEqual(success(mix(a, b, mask)), 1)

    def test_group_respecting_kappa_is_zero_for_any_product_policy(self):
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=11)
        success, groups = grouped_layout(task)
        for seed in range(5):
            result = metrics(random_logits(seed, 4), success, groups)
            self.assertAlmostEqual(result["kappa_respecting"], 0.0, places=12)

    def test_shared_kappa_has_no_mask_dependence_on_groups(self):
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=2)
        success, groups = shared_layout(task)
        result = metrics(random_logits(4, 3), success, groups)
        self.assertEqual(result["mask_counts"]["respecting"], 0)
        self.assertAlmostEqual(result["kappa_all"], result["kappa_splitting"], places=12)


if __name__ == "__main__":
    unittest.main()
