from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PacketBatch:
    tokens: torch.Tensor
    lengths: torch.Tensor
    slots: int
    pad_id: int


def pack_sequence(token_ids: torch.Tensor, slots: int, pad_id: int) -> PacketBatch:
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional sequence")
    if slots < 1:
        raise ValueError("slots must be positive")
    if token_ids.numel() == 0:
        raise ValueError("cannot pack an empty sequence")
    packet_count = (token_ids.numel() + slots - 1) // slots
    tokens = torch.full(
        (packet_count, slots),
        pad_id,
        dtype=token_ids.dtype,
        device=token_ids.device,
    )
    tokens.reshape(-1)[:token_ids.numel()] = token_ids
    lengths = torch.tensor(
        [min(slots, token_ids.numel() - index * slots) for index in range(packet_count)],
        dtype=torch.long,
        device=token_ids.device,
    )
    return PacketBatch(tokens, lengths, slots, pad_id)


def unpack_sequence(batch: PacketBatch) -> torch.Tensor:
    if batch.tokens.ndim != 2 or batch.tokens.shape[1] != batch.slots:
        raise ValueError("invalid packet shape")
    if batch.lengths.shape != (batch.tokens.shape[0],):
        raise ValueError("invalid packet lengths")
    lengths = batch.lengths.tolist()
    if any(length < 1 or length > batch.slots for length in lengths):
        raise ValueError("packet lengths must be in [1, slots]")
    if any(length != batch.slots for length in lengths[:-1]):
        raise ValueError("only the final packet may be partial")
    pieces = [batch.tokens[index, :length] for index, length in enumerate(lengths)]
    return torch.cat(pieces)
