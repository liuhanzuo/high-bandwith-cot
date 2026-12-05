import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from neural import (
    BlockWriter,
    DiscretePacketReader,
    resize_qwen_for_dag,
    slot_cross_entropy,
)
from pilot.dag_tasks import generate_dag_task


class QwenDagResizeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.config = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=64,
            tie_word_embeddings=True,
        )
        self.task = generate_dag_task(width=2, depth=2, modulus=5, seed=71)

    def test_resize_preserves_old_weights_and_tied_embeddings(self):
        model = Qwen3ForCausalLM(self.config)
        original = model.get_input_embeddings().weight.detach().clone()
        resized = resize_qwen_for_dag(model, self.task)
        self.assertGreater(resized.new_vocab_size, resized.original_vocab_size)
        self.assertEqual(model.get_input_embeddings().num_embeddings, resized.new_vocab_size)
        self.assertEqual(model.get_output_embeddings().weight.shape[0], resized.new_vocab_size)
        torch.testing.assert_close(
            model.get_input_embeddings().weight[:resized.original_vocab_size],
            original,
        )
        self.assertEqual(
            model.get_input_embeddings().weight.data_ptr(),
            model.get_output_embeddings().weight.data_ptr(),
        )
        prompt = resized.codec.encode_prompt(self.task)
        self.assertTrue((prompt >= resized.original_vocab_size).all())
        self.assertEqual(resized.codec.pad_id, resized.original_vocab_size)

    def test_new_tokens_receive_writer_and_reader_gradients(self):
        model = Qwen3ForCausalLM(self.config)
        resized = resize_qwen_for_dag(model, self.task)
        codec = resized.codec
        reader = DiscretePacketReader(model.get_input_embeddings(), 3, self.config.hidden_size)
        writer = BlockWriter(model.get_output_embeddings(), 3, self.config.hidden_size)
        prompt = codec.encode_prompt(self.task).unsqueeze(0)
        hidden = model.model(prompt).last_hidden_state
        logits = writer(hidden[:, -1])
        target = codec.encode_value_block(self.task, 0, offset=2).unsqueeze(0)
        packet_state = reader(target, pad_id=codec.pad_id)
        loss = slot_cross_entropy(logits, target, pad_id=codec.pad_id) + packet_state.square().mean()
        loss.backward()
        self.assertGreater(
            model.get_input_embeddings().weight.grad[resized.original_vocab_size:].abs().sum().item(),
            0,
        )
        self.assertGreater(
            model.get_output_embeddings().weight.grad[resized.original_vocab_size:].abs().sum().item(),
            0,
        )


if __name__ == "__main__":
    unittest.main()
