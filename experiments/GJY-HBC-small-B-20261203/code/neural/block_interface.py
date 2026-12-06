from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class IndependentSample:
    tokens: torch.Tensor
    slot_log_probs: torch.Tensor
    entropy: torch.Tensor

    @property
    def log_prob(self) -> torch.Tensor:
        return self.slot_log_probs.sum(dim=-1)


class BlockWriter(nn.Module):
    def __init__(self, lm_head: nn.Linear, slots: int, hidden_size: int, extra_tokens: int = 0):
        super().__init__()
        if slots < 1 or extra_tokens < 0 or extra_tokens > lm_head.out_features:
            raise ValueError("invalid slot or extra token count")
        self.lm_head = lm_head
        self.slots = slots
        self.hidden_size = hidden_size
        self.extra_tokens = extra_tokens
        self.extra_lm_head = nn.Linear(hidden_size, extra_tokens, bias=False) if extra_tokens else None
        self.slot_embeddings = nn.Parameter(torch.empty(slots, hidden_size))
        self.slot_projections = nn.Parameter(
            torch.eye(hidden_size).unsqueeze(0).repeat(slots, 1, 1)
        )
        nn.init.normal_(self.slot_embeddings, std=0.02)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError("hidden size does not match the writer")
        projected = torch.einsum("...h,sho->...so", hidden_states, self.slot_projections)
        role_conditioned = projected + self.slot_embeddings
        logits = F.linear(role_conditioned, self.lm_head.weight, self.lm_head.bias)
        if self.extra_lm_head is not None:
            extra = F.linear(role_conditioned, self.extra_lm_head.weight, self.extra_lm_head.bias)
            logits = torch.cat([logits[..., :-self.extra_tokens], extra], dim=-1)
        return logits


class CalibratedSlotWriter(nn.Module):
    """Independent-slot writer with standardised inputs and low-rank residual slot paths.

    ``role_s = h + U_s V_s^T z(h) + e_s`` and ``logits_s = lm_head(role_s)``, where
    ``z(h) = (h - mu) / sd`` uses calibration statistics over prompts (buffers, not per-batch),
    ``U_s`` starts at zero (so every slot initially reproduces the backbone's next-token
    distribution) and ``V_s`` is random. Slots never read each other's samples, so sampling
    stays conditionally independent.

    Motivation (cold-start v2 diagnosis): Qwen's final hidden state is dominated by a
    prompt-independent component (norm ~142 of ~144; 2.6% between-prompt variance), so a
    full-rank identity-initialised projection trained on raw ``h`` mostly learns a bias.
    """

    def __init__(self, lm_head: nn.Linear, slots: int, hidden_size: int, rank: int = 64, value_slice: tuple[int, int] | None = None):
        super().__init__()
        if slots < 1 or rank < 1:
            raise ValueError("invalid slot count or rank")
        self.lm_head = lm_head
        self.slots = slots
        self.hidden_size = hidden_size
        self.rank = rank
        self.value_slice = value_slice
        self.register_buffer("feature_mean", torch.zeros(hidden_size))
        self.register_buffer("feature_scale", torch.ones(hidden_size))
        self.register_buffer("calibrated", torch.tensor(False))
        self.down = nn.Parameter(torch.randn(slots, hidden_size, rank) / hidden_size ** 0.5)
        self.up = nn.Parameter(torch.zeros(slots, rank, hidden_size))
        self.slot_embeddings = nn.Parameter(torch.zeros(slots, hidden_size))

    @torch.no_grad()
    def calibrate(self, hidden_states: torch.Tensor, momentum: float | None = None) -> None:
        flat = hidden_states.reshape(-1, self.hidden_size).float()
        mean = flat.mean(0)
        scale = flat.std(0).clamp_min(1e-4)
        if momentum is None or not bool(self.calibrated):
            self.feature_mean.copy_(mean)
            self.feature_scale.copy_(scale)
        else:
            self.feature_mean.lerp_(mean, momentum)
            self.feature_scale.lerp_(scale, momentum)
        self.calibrated.fill_(True)

    def roles(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError("hidden size does not match the writer")
        standardized = (hidden_states.float() - self.feature_mean) / self.feature_scale
        low = torch.einsum("...h,shr->...sr", standardized, self.down)
        residual = torch.einsum("...sr,srh->...sh", low, self.up)
        return hidden_states.float().unsqueeze(-2) + residual + self.slot_embeddings

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        roles = self.roles(hidden_states)
        weight = self.lm_head.weight
        bias = self.lm_head.bias
        if self.value_slice is not None:
            start, stop = self.value_slice
            weight = weight[start:stop]
            bias = None if bias is None else bias[start:stop]
            logits = F.linear(roles.to(weight.dtype), weight, bias).float()
            full = logits.new_full((*logits.shape[:-1], self.lm_head.out_features), float("-inf"))
            full[..., start:stop] = logits
            return full
        return F.linear(roles.to(weight.dtype), weight, bias).float()


class DiscretePacketReader(nn.Module):
    def __init__(self, token_embedding: nn.Embedding, slots: int, hidden_size: int):
        super().__init__()
        if slots < 1:
            raise ValueError("slots must be positive")
        self.token_embedding = token_embedding
        self.slots = slots
        self.hidden_size = hidden_size
        self.slot_embeddings = nn.Parameter(torch.empty(slots, hidden_size))
        nn.init.normal_(self.slot_embeddings, std=1.0)
        self.slot_projection = nn.Linear(2 * hidden_size, hidden_size)
        self.input_projection = nn.Linear(hidden_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, tokens: torch.Tensor, pad_id: int | None = None) -> torch.Tensor:
        if tokens.shape[-1] != self.slots:
            raise ValueError("packet width does not match the reader")
        token_embeddings = self.token_embedding(tokens)
        roles = self.slot_embeddings.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        embedded = F.silu(self.slot_projection(torch.cat([token_embeddings, roles], dim=-1)))
        if pad_id is None:
            pooled = embedded.mean(dim=-2)
        else:
            valid = (tokens != pad_id).unsqueeze(-1)
            embedded = embedded * valid
            pooled = embedded.sum(dim=-2) / valid.sum(dim=-2).clamp(min=1)
        return self.output_projection(F.silu(self.input_projection(pooled)))


def sample_independent(logits: torch.Tensor, generator: torch.Generator | None = None) -> IndependentSample:
    distribution = torch.distributions.Categorical(logits=logits)
    if generator is None:
        tokens = distribution.sample()
    else:
        probabilities = torch.softmax(logits, dim=-1)
        tokens = torch.multinomial(
            probabilities.reshape(-1, probabilities.shape[-1]),
            1,
            generator=generator,
        ).reshape(probabilities.shape[:-1])
    return IndependentSample(
        tokens=tokens,
        slot_log_probs=distribution.log_prob(tokens),
        entropy=distribution.entropy(),
    )


def mix_packets(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if a.shape != b.shape:
        raise ValueError("parent packets must have the same shape")
    if mask.dtype != torch.bool:
        raise ValueError("mask must be boolean")
    if torch.broadcast_shapes(a.shape, mask.shape) != a.shape:
        raise ValueError("mask must be broadcastable to the packet shape")
    return torch.where(mask, a, b)


def slot_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, pad_id: int) -> torch.Tensor:
    if logits.shape[:-1] != targets.shape:
        raise ValueError("target shape does not match the logits")
    valid = targets != pad_id
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], targets[valid])


def reader_distillation_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if student.shape != teacher.shape:
        raise ValueError("student and teacher states must have the same shape")
    losses = (student - teacher).square().mean(dim=-1)
    if mask is None:
        return losses.mean()
    if losses.shape != mask.shape:
        raise ValueError("mask shape does not match the distillation loss")
    if not mask.any():
        return student.sum() * 0.0
    return losses.masked_fill(~mask, 0.0).sum() / mask.sum()
