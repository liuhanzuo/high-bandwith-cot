import unittest

import torch
from torch import nn

from neural.block_interface import CalibratedSlotWriter
from neural.text_blocks import IGNORE, SerialSlotWriter, greedy_block, make_blocks, writer_logits


def modules(hidden=16, vocab=23, slots=4):
    torch.manual_seed(0)
    head = nn.Linear(hidden, vocab, bias=False)
    embedding = nn.Embedding(vocab, hidden)
    return head, embedding


class SerialWriterTest(unittest.TestCase):
    def test_initially_identical_to_independent_writer(self):
        head, embedding = modules()
        serial = SerialSlotWriter(head, embedding, 4, 16, rank=4, serial_rank=8)
        independent = CalibratedSlotWriter(head, 4, 16, rank=4)
        independent.load_state_dict({k: v for k, v in serial.state_dict().items() if k in independent.state_dict()})
        hidden = torch.randn(5, 16)
        serial.calibrate(hidden)
        independent.calibrate(hidden)
        tokens = torch.randint(0, 23, (5, 4))
        torch.testing.assert_close(serial(hidden, tokens), independent(hidden))
        torch.testing.assert_close(serial.greedy_block(hidden), independent(hidden).argmax(-1))

    def test_slot_only_sees_earlier_tokens(self):
        head, embedding = modules()
        writer = SerialSlotWriter(head, embedding, 4, 16, rank=4, serial_rank=8)
        with torch.no_grad():
            writer.target.normal_()
        hidden = torch.randn(3, 16)
        writer.calibrate(hidden)
        tokens = torch.randint(0, 23, (3, 4))
        base = writer(hidden, tokens)
        for changed in range(4):
            other = tokens.clone()
            other[:, changed] = (other[:, changed] + 1) % 23
            logits = writer(hidden, other)
            torch.testing.assert_close(logits[:, :changed + 1], base[:, :changed + 1])
            if changed < 3:
                self.assertFalse(torch.allclose(logits[:, changed + 1:], base[:, changed + 1:]))

    def test_greedy_decode_matches_teacher_forced_argmax(self):
        head, embedding = modules()
        writer = SerialSlotWriter(head, embedding, 4, 16, rank=4, serial_rank=8)
        with torch.no_grad():
            writer.target.normal_()
        hidden = torch.randn(6, 2, 16)
        writer.calibrate(hidden)
        decoded = writer.greedy_block(hidden)
        teacher_forced = writer(hidden, decoded).argmax(-1)
        torch.testing.assert_close(decoded, teacher_forced)
        torch.testing.assert_close(greedy_block(writer, hidden), decoded)
        self.assertEqual(writer_logits(writer, hidden, decoded).shape, (6, 2, 4, 23))


class MakeBlocksTest(unittest.TestCase):
    def test_eos_and_padding(self):
        blocks, targets = make_blocks([5, 6, 7, 8, 9], eos_id=1, pad_id=0, k=4)
        self.assertEqual(blocks, [[5, 6, 7, 8], [9, 1, 0, 0]])
        self.assertEqual(targets, [[5, 6, 7, 8], [9, 1, IGNORE, IGNORE]])


if __name__ == "__main__":
    unittest.main()


class SamplingTest(unittest.TestCase):
    def test_low_temperature_sampling_equals_greedy(self):
        from neural.text_blocks import decode_block
        head, embedding = modules()
        writer = SerialSlotWriter(head, embedding, 3, 16, rank=4, serial_rank=8)
        with torch.no_grad():
            writer.target.normal_()
        hidden = torch.randn(7, 16)
        writer.calibrate(hidden)
        generator = torch.Generator().manual_seed(0)
        torch.testing.assert_close(decode_block(writer, hidden, 1e-6, generator), writer.greedy_block(hidden))

    def test_serial_sampling_matches_teacher_forced_distribution(self):
        from neural.text_blocks import decode_block
        head, embedding = modules(vocab=5)
        torch.manual_seed(1)
        writer = SerialSlotWriter(head, embedding, 2, 16, rank=4, serial_rank=8)
        with torch.no_grad():
            writer.target.normal_(std=2.0)
        hidden = torch.randn(1, 16).expand(40000, -1)
        writer.calibrate(torch.randn(10, 16))
        generator = torch.Generator().manual_seed(0)
        samples = decode_block(writer, hidden, 1.0, generator)
        logp = writer(hidden[:1].expand(25, -1), torch.cartesian_prod(torch.arange(5), torch.arange(5))).log_softmax(-1)
        pairs = torch.cartesian_prod(torch.arange(5), torch.arange(5))
        exact = (logp[torch.arange(25), 0, pairs[:, 0]] + logp[torch.arange(25), 1, pairs[:, 1]]).exp()
        empirical = torch.zeros(25)
        for a, b in samples.tolist():
            empirical[a * 5 + b] += 1
        empirical /= len(samples)
        self.assertLess((empirical - exact).abs().max().item(), 0.01)

    def test_rollout_batch_masks_after_eos(self):
        from neural.text_blocks import rollout_batch
        batch = rollout_batch([[3, 4], [5]], [[[7, 8], [9, 1]], [[1, 6]]], k=2, eos_id=1, pad_id=0,
                              device=torch.device("cpu"))
        self.assertEqual(batch.targets.tolist(), [[[7, 8], [9, 1]], [[1, IGNORE], [IGNORE, IGNORE]]])
        self.assertEqual(batch.blocks.tolist(), [[[7, 8], [9, 1]], [[1, 6], [0, 0]]])
        self.assertEqual(batch.block_counts.tolist(), [2, 1])


class MixingReaderTest(unittest.TestCase):
    def test_initially_equals_last_token_embedding_and_mixes_after_update(self):
        from neural.text_blocks import MixingBlockReader
        torch.manual_seed(0)
        embedding = nn.Embedding(11, 8)
        reader = MixingBlockReader(embedding, 2, 8)
        tokens = torch.randint(0, 11, (5, 2))
        torch.testing.assert_close(reader(tokens), embedding(tokens[:, -1]).float())
        with torch.no_grad():
            reader.mix.weight.normal_()
        changed = tokens.clone(); changed[:, 0] = (changed[:, 0] + 1) % 11
        self.assertFalse(torch.allclose(reader(tokens), reader(changed)))


class TopKTopPTest(unittest.TestCase):
    def test_filters(self):
        from neural.text_blocks import _choose
        logits = torch.tensor([[5.0, 4.0, 1.0, 0.0, -1.0]]).expand(4000, -1)
        g = torch.Generator().manual_seed(0)
        top1 = _choose(logits, 1.0, g, top_k=1)
        self.assertTrue((top1 == 0).all())
        top2 = _choose(logits, 1.0, g, top_k=2)
        self.assertEqual(set(top2.tolist()), {0, 1})
        nucleus = _choose(logits, 1.0, g, top_p=0.5)        # p(token0) ~0.70 already exceeds 0.5
        self.assertTrue((nucleus == 0).all())
        full = _choose(logits, 1.0, g)
        self.assertGreater(len(set(full.tolist())), 2)
        torch.testing.assert_close(_choose(logits, 0.0, g, top_k=3), logits.argmax(-1))
