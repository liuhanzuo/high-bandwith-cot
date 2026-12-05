import unittest

import torch

from neural import DagTokenCodec
from pilot.dag_tasks import expected_layer, generate_dag_task


class DagTokenCodecTest(unittest.TestCase):
    def setUp(self):
        self.task = generate_dag_task(width=2, depth=2, modulus=5, seed=51)
        self.codec = DagTokenCodec.from_task(self.task, vocab_size=128)

    def test_prompt_encoding_is_deterministic_and_value_sensitive(self):
        first = self.codec.encode_prompt(self.task)
        second = self.codec.encode_prompt(self.task)
        torch.testing.assert_close(first, second)
        other = generate_dag_task(width=2, depth=2, modulus=5, seed=52)
        self.assertFalse(torch.equal(first, self.codec.encode_prompt(other)))

    def test_value_blocks_match_the_exact_reference_blocks(self):
        for layer_index in range(self.task.depth):
            for offset in range(self.task.modulus):
                encoded = self.codec.encode_value_block(self.task, layer_index, offset)
                decoded = self.codec.decode_value_block(encoded, self.task.width)
                expected = expected_layer(self.task, layer_index)
                reference = (offset,) + tuple(
                    (expected[operation.target] + offset) % self.task.modulus
                    for operation in self.task.layers[layer_index]
                )
                self.assertEqual(decoded, reference)

    def test_prompt_uses_no_padding_or_out_of_range_tokens(self):
        prompt = self.codec.encode_prompt(self.task)
        self.assertTrue((prompt > 0).all())
        self.assertTrue((prompt < self.codec.vocab_size).all())

    def test_small_vocabulary_is_rejected(self):
        with self.assertRaises(ValueError):
            DagTokenCodec.from_task(self.task, vocab_size=8)

    def test_delayed_queries_are_not_revealed_in_the_prompt(self):
        prompt = self.codec.encode_prompt(self.task, include_answers=False)
        self.assertNotIn(self.codec.special_token(self.codec.ANSWER), prompt.tolist())
        expected = expected_layer(self.task, 0)
        operations = self.task.layers[0]
        answers = [self.codec.delayed_query_answer(self.task, 0, query) for query in range(3)]
        self.assertEqual(answers, [
            expected[operations[0].target],
            expected[operations[1].target],
            (expected[operations[0].target] + expected[operations[1].target]) % 5,
        ])
        for query in range(3):
            encoded = self.codec.encode_delayed_query(self.task, 0, query)
            self.assertEqual(int(encoded[0]), self.codec.special_token(self.codec.ANSWER))

    def test_invalid_value_token_is_rejected(self):
        with self.assertRaises(ValueError):
            self.codec.decode_value(0)


if __name__ == "__main__":
    unittest.main()
