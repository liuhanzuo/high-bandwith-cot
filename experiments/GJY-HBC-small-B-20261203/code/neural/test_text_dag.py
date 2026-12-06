import unittest

import torch
from torch import nn

from neural.block_interface import CalibratedSlotWriter
from neural.text_dag import SPLIT_BUCKETS, config_split, layer0_config, make_split_tasks
from pilot.dag_tasks import expected_layer, generate_dag_task


class ConfigSplitTest(unittest.TestCase):
    def test_splits_are_disjoint_by_layer0_configuration(self):
        seen = {}
        for seed in range(20000):
            task = generate_dag_task(2, 2, 5, seed)
            key = layer0_config(task)
            split = config_split(task)
            self.assertEqual(seen.setdefault(key, split), split)
        self.assertEqual(len(seen), 900)
        self.assertEqual(set(seen.values()), set(SPLIT_BUCKETS))

    def test_make_split_tasks_filters(self):
        tasks = make_split_tasks("sealed", 9000, 50)
        self.assertEqual(len(tasks), 50)
        self.assertTrue(all(config_split(task) == "sealed" for task in tasks))


class FakeTokenizer:
    """Character-level stand-in with contiguous digit ids, enough to test the codec offline."""

    pad_token_id = 0
    eos_token_id = 0

    def convert_tokens_to_ids(self, token):
        return self._id(token)

    def _id(self, ch):
        return 1 + ord(ch)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self._id(ch) for ch in text]}


class TextCodecTest(unittest.TestCase):
    def setUp(self):
        from neural.text_dag import TextDagCodec
        self.codec = TextDagCodec(FakeTokenizer())

    def test_value_block_is_consistent_offset_block(self):
        task = generate_dag_task(2, 2, 5, 123)
        expected = expected_layer(task, 0)
        for offset in range(5):
            block = [self.codec.decode_value(t) for t in self.codec.encode_value_block(task, 0, offset)]
            self.assertEqual(block[0], offset)
            for value, operation in zip(block[1:], task.layers[0]):
                self.assertEqual(value, (expected[operation.target] + offset) % 5)

    def test_prompt_has_no_answers_and_query_answers_match(self):
        task = generate_dag_task(2, 2, 5, 7)
        with self.assertRaises(ValueError):
            self.codec.encode_prompt(task, include_answers=True)
        expected = expected_layer(task, 0)
        targets = [operation.target for operation in task.layers[0]]
        self.assertEqual(self.codec.delayed_query_answer(task, 0, 0), expected[targets[0]])
        self.assertEqual(self.codec.delayed_query_answer(task, 0, 2), (expected[targets[0]] + expected[targets[1]]) % 5)


class CalibratedWriterTest(unittest.TestCase):
    def test_initial_slots_reproduce_lm_head(self):
        torch.manual_seed(0)
        head = nn.Linear(16, 11, bias=False)
        writer = CalibratedSlotWriter(head, slots=3, hidden_size=16, rank=4)
        hidden = torch.randn(5, 16) + 10.0
        writer.calibrate(hidden)
        logits = writer(hidden)
        self.assertEqual(logits.shape, (5, 3, 11))
        for slot in range(3):
            torch.testing.assert_close(logits[:, slot], head(hidden))

    def test_value_slice_masks_other_tokens_and_slots_differ_after_update(self):
        torch.manual_seed(0)
        head = nn.Linear(16, 11, bias=False)
        writer = CalibratedSlotWriter(head, slots=2, hidden_size=16, rank=4, value_slice=(3, 8))
        hidden = torch.randn(6, 16)
        writer.calibrate(hidden)
        with torch.no_grad():
            writer.up[1].normal_()
        logits = writer(hidden)
        self.assertTrue(torch.isinf(logits[..., :3]).all() and torch.isinf(logits[..., 8:]).all())
        self.assertFalse(torch.allclose(logits[:, 0, 3:8], logits[:, 1, 3:8]))

    def test_gradient_reaches_low_rank_path(self):
        torch.manual_seed(0)
        head = nn.Linear(16, 11, bias=False)
        writer = CalibratedSlotWriter(head, slots=2, hidden_size=16, rank=4)
        hidden = torch.randn(6, 16)
        writer.calibrate(hidden)
        writer(hidden)[..., 0].sum().backward()
        self.assertGreater(writer.up.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
