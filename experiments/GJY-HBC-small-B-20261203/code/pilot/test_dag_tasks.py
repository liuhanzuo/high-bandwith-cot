import unittest
from dataclasses import replace

from dag_tasks import (
    OFFSET_TARGET,
    Assignment,
    encode_layer,
    evaluate,
    expected_answer,
    generate_dag_task,
    reference_layers,
    rename_task,
    render_prompt,
    verify_layer,
)
from scr_math import mix


class DagTaskTest(unittest.TestCase):
    def setUp(self):
        self.task = generate_dag_task(width=3, depth=4, modulus=17, seed=20261128)

    def test_reference_trace_and_answer_are_exact(self):
        values = evaluate(self.task)
        self.assertEqual(len(values), self.task.width * (self.task.depth + 1))
        for index, block in enumerate(reference_layers(self.task)):
            self.assertTrue(verify_layer(self.task, index, block))
        self.assertTrue(0 <= expected_answer(self.task) < self.task.modulus)

    def test_corrupting_one_intermediate_assignment_fails(self):
        block = reference_layers(self.task)[1]
        corrupted = (replace(block[0], value=(block[0].value + 1) % self.task.modulus),) + block[1:]
        self.assertFalse(verify_layer(self.task, 1, corrupted))

    def test_duplicate_and_missing_assignments_fail(self):
        block = reference_layers(self.task)[0]
        self.assertFalse(verify_layer(self.task, 0, block[:-1]))
        self.assertFalse(verify_layer(self.task, 0, block[:-1] + (block[0],)))

    def test_every_previous_layer_slot_feeds_the_next_layer(self):
        previous = [name for name, _ in self.task.inputs]
        for layer in self.task.layers:
            self.assertEqual([operation.left for operation in layer], previous)
            previous = [operation.target for operation in layer]
        self.assertTrue(all(coefficient != 0 for coefficient in self.task.coefficients))

    def test_variable_renaming_preserves_semantics(self):
        original = [name for name, _ in self.task.inputs]
        original.extend(
            operation.target for layer in self.task.layers for operation in layer
        )
        names = {name: f"renamed_{index}" for index, name in enumerate(original)}
        renamed = rename_task(self.task, names)
        self.assertEqual(expected_answer(renamed), expected_answer(self.task))
        for index, block in enumerate(reference_layers(renamed)):
            self.assertTrue(verify_layer(renamed, index, block))
        self.assertIn("renamed_0", render_prompt(renamed))

    def test_shared_offset_parents_succeed_but_mixed_conventions_fail(self):
        a = encode_layer(self.task, 0, offset=2)
        b = encode_layer(self.task, 0, offset=9)
        self.assertTrue(verify_layer(self.task, 0, a))
        self.assertTrue(verify_layer(self.task, 0, b))
        self.assertEqual(a[0], Assignment(OFFSET_TARGET, 2))
        self.assertEqual(b[0], Assignment(OFFSET_TARGET, 9))

        offset_from_a_values_from_b = mix(a, b, 1)
        offset_from_b_values_from_a = mix(a, b, (1 << len(a)) - 2)
        self.assertFalse(verify_layer(self.task, 0, offset_from_a_values_from_b))
        self.assertFalse(verify_layer(self.task, 0, offset_from_b_values_from_a))

    def test_serial_chain_is_the_width_one_case(self):
        task = generate_dag_task(width=1, depth=8, modulus=11, seed=9)
        self.assertEqual(task.width, 1)
        self.assertEqual(task.depth, 8)
        for index, block in enumerate(reference_layers(task)):
            self.assertTrue(verify_layer(task, index, block))

    def test_generation_is_reproducible(self):
        same = generate_dag_task(width=3, depth=4, modulus=17, seed=20261128)
        different = generate_dag_task(width=3, depth=4, modulus=17, seed=20261129)
        self.assertEqual(self.task, same)
        self.assertNotEqual(self.task, different)


if __name__ == "__main__":
    unittest.main()
