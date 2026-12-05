import inspect
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch

from .block_interface import DiscretePacketReader, mix_packets


@dataclass(frozen=True)
class PrefixState:
    hidden_states: torch.Tensor
    cache: Any
    attention_mask: torch.Tensor
    next_positions: torch.Tensor

    @property
    def sequence_length(self) -> int:
        return self.cache.get_seq_length()


@dataclass(frozen=True)
class PacketBranch:
    tokens: torch.Tensor
    packet_state: torch.Tensor
    hidden_states: torch.Tensor
    cache: Any
    attention_mask: torch.Tensor
    next_positions: torch.Tensor

    @property
    def sequence_length(self) -> int:
        return self.cache.get_seq_length()


@dataclass(frozen=True)
class ExpandedPacketBranch:
    tokens: torch.Tensor
    hidden_states: torch.Tensor
    cache: Any
    attention_mask: torch.Tensor
    next_positions: torch.Tensor

    @property
    def sequence_length(self) -> int:
        return self.cache.get_seq_length()


@dataclass(frozen=True)
class VariableExpandedTeacher:
    last_hidden_state: torch.Tensor
    branches: tuple[ExpandedPacketBranch, ...]
    lengths: tuple[int, ...]


class QwenPacketRuntime:
    def __init__(self, qwen_model, reader: DiscretePacketReader):
        self.backbone = qwen_model.model
        self.reader = reader
        parameters = inspect.signature(self.backbone.forward).parameters
        self._cache_argument = "cache" if "cache" in parameters else "past_key_values"

    @staticmethod
    def _cache(outputs):
        cache = getattr(outputs, "cache", None)
        return cache if cache is not None else outputs.past_key_values

    def encode_prefix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> PrefixState:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
        return PrefixState(
            outputs.last_hidden_state,
            self._cache(outputs),
            attention_mask,
            attention_mask.sum(dim=1),
        )

    def extend(
        self,
        prefix: PrefixState,
        tokens: torch.Tensor,
        pad_id: int | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> PacketBranch:
        packet_state = self.reader(tokens, pad_id=pad_id)
        cache = deepcopy(prefix.cache)
        attention_mask = torch.cat(
            [prefix.attention_mask, torch.ones_like(tokens[:, :1])],
            dim=1,
        )
        arguments = {
            self._cache_argument: cache,
            "inputs_embeds": packet_state.unsqueeze(1),
            "attention_mask": attention_mask,
            "use_cache": True,
            "return_dict": True,
        }
        if position_ids is None:
            position_ids = prefix.next_positions.unsqueeze(1)
        if position_ids.shape != (tokens.shape[0], 1):
            raise ValueError("position_ids must have shape [batch, 1]")
        arguments["position_ids"] = position_ids
        outputs = self.backbone(**arguments)
        return PacketBranch(
            tokens=tokens,
            packet_state=packet_state,
            hidden_states=outputs.last_hidden_state,
            cache=self._cache(outputs),
            attention_mask=attention_mask,
            next_positions=position_ids.squeeze(1) + 1,
        )

    def continue_tokens(
        self,
        branch,
        input_ids: torch.Tensor,
        pad_id: int | None = None,
    ) -> PrefixState:
        cache = deepcopy(branch.cache)
        if pad_id is None:
            continuation_mask = torch.ones_like(input_ids)
        else:
            continuation_mask = (input_ids != pad_id).long()
        attention_mask = torch.cat([branch.attention_mask, continuation_mask], dim=1)
        position_ids = torch.arange(
            input_ids.shape[1],
            device=input_ids.device,
        ).unsqueeze(0) + branch.next_positions.unsqueeze(1)
        arguments = {
            self._cache_argument: cache,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": True,
            "return_dict": True,
        }
        outputs = self.backbone(**arguments)
        return PrefixState(
            outputs.last_hidden_state,
            self._cache(outputs),
            attention_mask,
            position_ids[:, -1] + 1,
        )

    def expand(
        self,
        prefix: PrefixState,
        tokens: torch.Tensor,
        pad_id: int | None = None,
    ) -> ExpandedPacketBranch:
        if pad_id is not None and (tokens == pad_id).any():
            raise ValueError("expanded teacher branches require full packets")
        cache = deepcopy(prefix.cache)
        expanded_mask = torch.ones_like(tokens)
        attention_mask = torch.cat([prefix.attention_mask, expanded_mask], dim=1)
        position_ids = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0) + prefix.next_positions.unsqueeze(1)
        arguments = {
            self._cache_argument: cache,
            "inputs_embeds": self.reader.token_embedding(tokens),
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": True,
            "return_dict": True,
        }
        outputs = self.backbone(**arguments)
        return ExpandedPacketBranch(
            tokens=tokens,
            hidden_states=outputs.last_hidden_state,
            cache=self._cache(outputs),
            attention_mask=attention_mask,
            next_positions=prefix.next_positions + tokens.shape[1],
        )

    @staticmethod
    def _select_prefix(prefix: PrefixState, index: int) -> PrefixState:
        cache = deepcopy(prefix.cache)
        if hasattr(cache, "batch_select_indices"):
            indices = torch.tensor([index], device=prefix.hidden_states.device)
            cache.batch_select_indices(indices)
        elif hasattr(cache, "layers"):
            for layer in cache.layers:
                layer.keys = layer.keys[index:index + 1]
                layer.values = layer.values[index:index + 1]
        else:
            cache.key_cache = [keys[index:index + 1] for keys in cache.key_cache]
            cache.value_cache = [values[index:index + 1] for values in cache.value_cache]
        return PrefixState(
            prefix.hidden_states[index:index + 1],
            cache,
            prefix.attention_mask[index:index + 1],
            prefix.next_positions[index:index + 1],
        )

    def expand_variable(
        self,
        prefix: PrefixState,
        tokens: torch.Tensor,
        lengths,
        pad_id: int | None = None,
    ) -> VariableExpandedTeacher:
        length_list = tuple(int(length) for length in lengths)
        if len(length_list) != tokens.shape[0]:
            raise ValueError("lengths must match the packet batch size")
        branches = []
        last_hidden = []
        for index, length in enumerate(length_list):
            if length < 1 or length > tokens.shape[1]:
                raise ValueError("packet lengths must be in [1, slots]")
            valid_tokens = tokens[index:index + 1, :length]
            if pad_id is not None and (valid_tokens == pad_id).any():
                raise ValueError("valid teacher tokens cannot be padding")
            branch = self.expand(self._select_prefix(prefix, index), valid_tokens)
            branches.append(branch)
            last_hidden.append(branch.hidden_states[0, -1])
        return VariableExpandedTeacher(torch.stack(last_hidden), tuple(branches), length_list)

    @staticmethod
    def as_prefix(branch) -> PrefixState:
        return PrefixState(
            branch.hidden_states,
            branch.cache,
            branch.attention_mask,
            branch.next_positions,
        )

    def extend_macro(
        self,
        prefix: PrefixState,
        tokens: torch.Tensor,
        pad_id: int | None = None,
    ) -> PacketBranch:
        if pad_id is None:
            lengths = torch.full(
                (tokens.shape[0],),
                tokens.shape[1],
                dtype=torch.long,
                device=tokens.device,
            )
        else:
            lengths = (tokens != pad_id).sum(dim=1)
            if (lengths == 0).any():
                raise ValueError("macro packets cannot be empty")
        position_ids = prefix.next_positions + lengths - 1
        return self.extend(prefix, tokens, pad_id=pad_id, position_ids=position_ids.unsqueeze(1))

    def mix_macro(
        self,
        prefix: PrefixState,
        a: torch.Tensor,
        b: torch.Tensor,
        mask: torch.Tensor,
        pad_id: int | None = None,
    ) -> PacketBranch:
        return self.extend_macro(prefix, mix_packets(a, b, mask), pad_id=pad_id)

    def mix(
        self,
        prefix: PrefixState,
        a: torch.Tensor,
        b: torch.Tensor,
        mask: torch.Tensor,
        pad_id: int | None = None,
    ) -> PacketBranch:
        return self.extend(prefix, mix_packets(a, b, mask), pad_id=pad_id)
