import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from neural import (
    BlockWriter,
    DagTokenCodec,
    DiscretePacketReader,
    QwenPacketRuntime,
    build_coldstart_batch,
    functional_response_distillation_loss,
)
from pilot.dag_tasks import generate_dag_task
from scripts.qwen8b_full_sft import packet_forward


class FunctionalColdstartTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        config = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=256,
        )
        self.model = Qwen3ForCausalLM(config)
        self.tasks = [generate_dag_task(2, 2, 5, seed) for seed in (300, 301)]
        self.codec = DagTokenCodec.from_task(self.tasks[0], config.vocab_size)
        self.reader = DiscretePacketReader(self.model.get_input_embeddings(), 3, config.hidden_size)
        self.writer = BlockWriter(self.model.get_output_embeddings(), 3, config.hidden_size)
        self.batch = build_coldstart_batch(self.codec, self.tasks, torch.device("cpu"))

    def test_joint_query_forward_matches_cached_macro_deployment(self):
        prompts = self.batch.repeat_for_queries(self.batch.prompts)
        packets = self.batch.repeat_for_queries(self.batch.first_packets)
        with torch.no_grad():
            joint = packet_forward(
                self.model,
                self.reader,
                prompts,
                packets,
                macro=True,
                queries=self.batch.queries,
                query_padding_id=self.codec.pad_id,
            )
            expanded = packet_forward(
                self.model,
                self.reader,
                prompts,
                packets,
                macro=False,
                queries=self.batch.queries,
                query_padding_id=self.codec.pad_id,
            )
            runtime = QwenPacketRuntime(self.model, self.reader)
            prefix = runtime.encode_prefix(prompts)
            student = runtime.extend_macro(prefix, packets, pad_id=-1)
            teacher = runtime.expand(prefix, packets)
            student_continuation = runtime.continue_tokens(
                student,
                self.batch.queries,
                pad_id=self.codec.pad_id,
            )
            teacher_continuation = runtime.continue_tokens(
                teacher,
                self.batch.queries,
                pad_id=self.codec.pad_id,
            )
        torch.testing.assert_close(student_continuation.hidden_states, joint[:, -self.batch.queries.shape[1]:])
        torch.testing.assert_close(teacher_continuation.hidden_states, expanded[:, -self.batch.queries.shape[1]:])
        self.assertEqual(student_continuation.sequence_length, joint.shape[1])
        self.assertEqual(teacher_continuation.sequence_length, expanded.shape[1])
        self.assertEqual(student.sequence_length, self.batch.prompts.shape[1] + 1)
        self.assertEqual(teacher.sequence_length, self.batch.prompts.shape[1] + 3)

    def test_functional_answer_loss_reaches_reader_through_next_backbone(self):
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        prompts = self.batch.repeat_for_queries(self.batch.prompts)
        packets = self.batch.repeat_for_queries(self.batch.first_packets)
        student = packet_forward(
            self.model,
            self.reader,
            prompts,
            packets,
            macro=True,
            queries=self.batch.queries,
            query_padding_id=self.codec.pad_id,
        )
        with torch.no_grad():
            teacher = packet_forward(
                self.model,
                self.reader,
                prompts,
                packets,
                macro=False,
                queries=self.batch.queries,
                query_padding_id=self.codec.pad_id,
            )
        result = functional_response_distillation_loss(
            self.model.get_output_embeddings()(student[:, -1]),
            self.model.get_output_embeddings()(teacher[:, -1]),
            self.batch.answers,
            self.codec.value_base,
            self.codec.modulus,
        )
        result.loss.backward()
        self.assertGreater(self.reader.output_projection.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.reader.slot_projection.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
