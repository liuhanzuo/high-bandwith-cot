from dataclasses import dataclass

import torch

from .dag_codec import DagTokenCodec
from .dag_objectives import encode_reference_packets, expected_state_tensor, reference_offset_pair


@dataclass(frozen=True)
class ColdstartBatch:
    tasks: tuple
    prompts: torch.Tensor
    first_packets: torch.Tensor
    second_packets: torch.Tensor
    expected_states: torch.Tensor
    queries: torch.Tensor
    answers: torch.Tensor
    query_count: int

    def repeat_for_queries(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.repeat_interleave(self.query_count, dim=0)


def build_coldstart_batch(
    codec: DagTokenCodec,
    tasks,
    device: torch.device,
    layer_index: int = 0,
) -> ColdstartBatch:
    tasks = tuple(tasks)
    query_count = len(tasks[0].layers[layer_index]) + 1
    first_offsets, second_offsets = reference_offset_pair(tasks)
    queries = []
    answers = []
    for task in tasks:
        for query_index in range(query_count):
            queries.append(codec.encode_delayed_query(task, layer_index, query_index))
            answers.append(codec.value_token(codec.delayed_query_answer(task, layer_index, query_index)))
    query_width = max(len(query) for query in queries)
    padded_queries = torch.stack([
        torch.cat([
            torch.full((query_width - len(query),), codec.pad_id, dtype=torch.long),
            query,
        ])
        for query in queries
    ])
    return ColdstartBatch(
        tasks=tasks,
        prompts=torch.stack([codec.encode_prompt(task, include_answers=False) for task in tasks]).to(device),
        first_packets=encode_reference_packets(codec, tasks, first_offsets).to(device),
        second_packets=encode_reference_packets(codec, tasks, second_offsets).to(device),
        expected_states=expected_state_tensor(tasks, layer_index).to(device),
        queries=padded_queries.to(device),
        answers=torch.tensor(answers, dtype=torch.long, device=device),
        query_count=query_count,
    )
