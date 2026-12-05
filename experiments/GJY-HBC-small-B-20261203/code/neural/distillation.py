from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .block_interface import reader_distillation_loss
from .packetizer import PacketBatch
from .qwen_runtime import PacketBranch, PrefixState, QwenPacketRuntime, VariableExpandedTeacher


@dataclass(frozen=True)
class FunctionalResponseLoss:
    loss: torch.Tensor
    answer_cross_entropy: torch.Tensor
    teacher_kl: torch.Tensor


def functional_response_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    answers: torch.Tensor,
    value_base: int,
    modulus: int,
    teacher_weight: float = 0.1,
) -> FunctionalResponseLoss:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher response logits must have the same shape")
    if student_logits.shape[:-1] != answers.shape:
        raise ValueError("answer targets do not match the response logits")
    student_values = student_logits[..., value_base:value_base + modulus].float()
    teacher_values = teacher_logits[..., value_base:value_base + modulus].float()
    answer_loss = F.cross_entropy(
        student_values.reshape(-1, modulus),
        (answers - value_base).reshape(-1),
    )
    kl = F.kl_div(
        F.log_softmax(student_values, dim=-1),
        F.softmax(teacher_values, dim=-1),
        reduction="batchmean",
    )
    return FunctionalResponseLoss(answer_loss + teacher_weight * kl, answer_loss, kl)


@dataclass(frozen=True)
class StructuredDistillationOutput:
    loss: torch.Tensor
    student: PacketBranch
    teacher: VariableExpandedTeacher


def structured_state_distillation(
    runtime: QwenPacketRuntime,
    prefix: PrefixState,
    packets: PacketBatch,
) -> StructuredDistillationOutput:
    with torch.no_grad():
        teacher = runtime.expand_variable(
            prefix,
            packets.tokens,
            packets.lengths,
            pad_id=packets.pad_id,
        )
    student = runtime.extend_macro(prefix, packets.tokens, pad_id=packets.pad_id)
    loss = reader_distillation_loss(student.hidden_states[:, -1], teacher.last_hidden_state)
    return StructuredDistillationOutput(loss, student, teacher)
