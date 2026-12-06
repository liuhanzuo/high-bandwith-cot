from dataclasses import dataclass

import torch
import torch.nn.functional as F

from pilot.dag_tasks import expected_layer

from .dag_codec import DagTokenCodec


def expected_state_tensor(tasks, layer_index: int = 0) -> torch.Tensor:
    return torch.tensor([
        [expected[operation.target] for operation in task.layers[layer_index]]
        for task in tasks
        for expected in [expected_layer(task, layer_index)]
    ], dtype=torch.long)


def reference_offset_pair(tasks) -> tuple[torch.Tensor, torch.Tensor]:
    anchors = torch.tensor([task.inputs[0][1] for task in tasks], dtype=torch.long)
    return anchors, (anchors + 1) % tasks[0].modulus


def encode_reference_packets(codec: DagTokenCodec, tasks, offsets, layer_index: int = 0) -> torch.Tensor:
    return torch.stack([
        codec.encode_value_block(task, layer_index, int(offset))
        for task, offset in zip(tasks, offsets)
    ])


def value_logits(logits: torch.Tensor, value_base: int, modulus: int) -> torch.Tensor:
    return logits[..., value_base:value_base + modulus]


def two_mode_slot_cross_entropy(
    logits: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    value_base: int,
    modulus: int,
    first_weight: float = 0.6,
) -> torch.Tensor:
    if first.shape != second.shape or logits.shape[:-1] != first.shape:
        raise ValueError("reference packet shapes do not match the logits")
    if not 0.0 < first_weight < 1.0:
        raise ValueError("the first mode weight must be between zero and one")
    selected = value_logits(logits.float(), value_base, modulus)
    first_targets = F.one_hot(first - value_base, num_classes=modulus).float()
    second_targets = F.one_hot(second - value_base, num_classes=modulus).float()
    targets = first_weight * first_targets + (1.0 - first_weight) * second_targets
    return -(targets * F.log_softmax(selected, dim=-1)).sum(dim=-1).mean()


def consistent_legal_block_log_probs(
    logits: torch.Tensor,
    expected_states: torch.Tensor,
    value_base: int,
    modulus: int,
) -> torch.Tensor:
    if logits.shape[:-2] != expected_states.shape[:-1]:
        raise ValueError("expected states do not match the logits batch")
    if logits.shape[-2] != expected_states.shape[-1] + 1:
        raise ValueError("expected states must exclude the offset slot")
    selected = value_logits(logits.float(), value_base, modulus)
    log_probabilities = F.log_softmax(selected, dim=-1)
    offsets = torch.arange(modulus, device=expected_states.device)
    targets = (expected_states.unsqueeze(1) + offsets.view(1, -1, 1)) % modulus
    offset_targets = offsets.view(1, modulus, 1).expand(expected_states.shape[0], -1, -1)
    targets = torch.cat([offset_targets, targets], dim=-1)
    gathered = torch.gather(
        log_probabilities.unsqueeze(1).expand(-1, modulus, -1, -1),
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)
    return gathered.sum(dim=-1)


def legal_block_statistics(log_probabilities: torch.Tensor) -> dict[str, torch.Tensor]:
    log_success = torch.logsumexp(log_probabilities, dim=-1)
    conditional = torch.softmax(log_probabilities, dim=-1)
    entropy = -(conditional * F.log_softmax(log_probabilities, dim=-1)).sum(dim=-1)
    return {
        "log_success": log_success,
        "success_probability": log_success.exp(),
        "conditional_mode_probabilities": conditional,
        "effective_mode_count": entropy.exp(),
    }


@dataclass(frozen=True)
class SuccessCoverageLoss:
    loss: torch.Tensor
    success_floor: torch.Tensor
    mode_floor: torch.Tensor


def success_coverage_loss(
    logits: torch.Tensor,
    expected_states: torch.Tensor,
    reference_offsets: torch.Tensor,
    value_base: int,
    modulus: int,
    minimum_success: float = 0.20,
    minimum_conditional_mode: float = 0.15,
) -> SuccessCoverageLoss:
    log_probabilities = consistent_legal_block_log_probs(
        logits,
        expected_states,
        value_base,
        modulus,
    )
    log_success = torch.logsumexp(log_probabilities, dim=-1)
    reference_log_probabilities = torch.gather(
        log_probabilities,
        dim=1,
        index=reference_offsets,
    )
    conditional_references = reference_log_probabilities - log_success.unsqueeze(1)
    success_floor = F.relu(
        torch.log(torch.tensor(minimum_success, device=logits.device)) - log_success
    ).mean()
    mode_floor = F.relu(
        torch.log(torch.tensor(minimum_conditional_mode, device=logits.device)) - conditional_references
    ).mean()
    return SuccessCoverageLoss(success_floor + mode_floor, success_floor, mode_floor)


def sample_consistent_blocks(
    logits: torch.Tensor,
    expected_states: torch.Tensor,
    value_base: int,
    modulus: int,
    draws: int,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    if draws < 1:
        raise ValueError("draws must be positive")
    selected = value_logits(logits.float(), value_base, modulus)
    flat = selected.unsqueeze(0).expand(draws, -1, -1, -1)
    probabilities = torch.softmax(flat, dim=-1)
    samples = torch.multinomial(
        probabilities.reshape(-1, modulus),
        1,
        generator=generator,
    ).reshape(draws, *selected.shape[:-1])
    offsets = torch.arange(modulus, device=expected_states.device)
    targets = (expected_states.unsqueeze(1) + offsets.view(1, -1, 1)) % modulus
    offset_targets = offsets.view(1, modulus, 1).expand(expected_states.shape[0], -1, -1)
    targets = torch.cat([offset_targets, targets], dim=-1)
    matches = samples.unsqueeze(2) == targets.unsqueeze(0)
    mode_success = matches.all(dim=-1)
    success = mode_success.any(dim=-1)
    return {
        "tokens": samples + value_base,
        "success": success,
        "mode_success": mode_success,
        "success_probability": success.float().mean(dim=0),
        "successful_draws": success.sum(dim=0),
    }
