"""K-token block CoT on real text (GSM8K pilot).

Layout. A sequence is ``prompt tokens`` followed by *macro positions*. Macro position j>=1
receives ``reader(B_j)`` (one input embedding for a whole K-token block). The writer reads the
hidden state at the last prompt token and at every macro position and emits the next block
with K conditionally independent slots. Position ids of macro j are ``L - 1 + j*K`` so RoPE
distances match the expanded token sequence.

Both modules reduce exactly to the base LM for K=1 at initialisation:
* writer slot s = ``lm_head(h + U_s V_s^T z(h) + e_s)`` with ``U_s = 0, e_s = 0``;
* reader = embedding of the block's last token + per-slot low-rank residual with ``U = 0``.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .block_interface import CalibratedSlotWriter

IGNORE = -100


class SerialSlotWriter(CalibratedSlotWriter):
    """Block writer whose slot i also sees the tokens written in slots < i of the same block.

    One backbone forward per block is kept; only the cheap head runs K times sequentially.
    ``role_i = h + U_i V_i^T z(h) + e_i + A_i sum_{j<i} silu(B_j^T emb(b_j))`` with ``A = 0`` at
    initialisation, so it starts identical to the independent ``CalibratedSlotWriter``.
    ``B_j`` is indexed by the source slot, so the sum keeps position information.
    Training uses teacher forcing with the target block; the exclusive cumulative sum guarantees
    slot i never sees token i or later.
    """

    serial = True

    def __init__(self, lm_head: nn.Linear, embedding: nn.Embedding, slots: int, hidden_size: int,
                 rank: int = 64, serial_rank: int = 256):
        super().__init__(lm_head, slots, hidden_size, rank=rank)
        self.embedding = embedding
        self.source = nn.Parameter(torch.randn(slots, hidden_size, serial_rank) / hidden_size ** 0.5)
        self.target = nn.Parameter(torch.zeros(slots, serial_rank, hidden_size))

    def serial_context(self, tokens: torch.Tensor) -> torch.Tensor:
        messages = F.silu(torch.einsum("...kh,khr->...kr", self.embedding(tokens).float(), self.source))
        before = messages.cumsum(dim=-2) - messages
        return torch.einsum("...kr,krh->...kh", before, self.target)

    def forward(self, hidden_states: torch.Tensor, previous_tokens: torch.Tensor | None = None) -> torch.Tensor:
        roles = self.roles(hidden_states)
        if previous_tokens is not None:
            roles = roles + self.serial_context(previous_tokens)
        weight = self.lm_head.weight
        return F.linear(roles.to(weight.dtype), weight, self.lm_head.bias).float()

    @torch.no_grad()
    def decode_block(self, hidden_states: torch.Tensor, temperature: float = 0.0, generator=None) -> torch.Tensor:
        """Sequential in-block decoding: greedy when temperature == 0, otherwise sampling."""
        base = self.roles(hidden_states)  # [..., K, H]
        weight = self.lm_head.weight
        tokens = torch.zeros(base.shape[:-1], dtype=torch.long, device=base.device)
        accumulated = base.new_zeros(*base.shape[:-2], self.source.shape[-1])
        for slot in range(self.slots):
            role = base[..., slot, :] + accumulated @ self.target[slot]
            logits = F.linear(role.to(weight.dtype), weight, self.lm_head.bias).float()
            tokens[..., slot] = _choose(logits, temperature, generator)
            embedded = self.embedding(tokens[..., slot]).float()
            accumulated = accumulated + F.silu(embedded @ self.source[slot])
        return tokens

    def greedy_block(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.decode_block(hidden_states)


def _choose(logits: torch.Tensor, temperature: float, generator=None, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Greedy when temperature <= 0; otherwise temperature sampling with optional top-k / nucleus filtering."""
    if temperature <= 0:
        return logits.argmax(-1)
    scores = logits.float() / temperature
    if top_k and top_k > 0:
        kth = scores.topk(min(top_k, scores.shape[-1]), dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    if top_p < 1.0:
        ordered, index = scores.sort(dim=-1, descending=True)
        probs = ordered.softmax(-1)
        drop = probs.cumsum(-1) - probs > top_p          # keep the smallest prefix reaching top_p
        ordered = ordered.masked_fill(drop, float("-inf"))
        scores = torch.full_like(scores, float("-inf")).scatter(-1, index, ordered)
    probabilities = scores.softmax(-1)
    flat = probabilities.reshape(-1, probabilities.shape[-1])
    return torch.multinomial(flat, 1, generator=generator).reshape(probabilities.shape[:-1])


def writer_logits(writer, hidden, blocks):
    if getattr(writer, "serial", False):
        return writer(hidden, blocks)
    return writer(hidden)


def greedy_block(writer, hidden):
    return decode_block(writer, hidden)


def decode_block(writer, hidden, temperature: float = 0.0, generator=None, top_k: int = 0, top_p: float = 1.0):
    if getattr(writer, "serial", False):
        return writer.decode_block(hidden, temperature, generator)
    return _choose(writer(hidden), temperature, generator, top_k, top_p)


class ResidualBlockReader(nn.Module):
    def __init__(self, embedding: nn.Embedding, slots: int, hidden_size: int, rank: int = 64):
        super().__init__()
        self.embedding = embedding
        self.slots = slots
        self.down = nn.Parameter(torch.randn(slots, hidden_size, rank) / hidden_size ** 0.5)
        self.up = nn.Parameter(torch.zeros(slots, rank, hidden_size))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[-1] != self.slots:
            raise ValueError("block width does not match the reader")
        embedded = self.embedding(tokens).float()
        low = torch.einsum("...kh,khr->...kr", embedded, self.down)
        residual = torch.einsum("...kr,krh->...h", low, self.up)
        return embedded[..., -1, :] + residual


class MixingBlockReader(nn.Module):
    """Full-rank block reader: emb(b_K) + W [emb(b_1);..;emb(b_K)] + SwiGLU-MLP([emb(b_1);..;emb(b_K)]).

    ``W`` and the MLP output projection start at zero, so at initialisation it equals the residual
    reader (last-token embedding). Unlike the rank-64 residual reader it can mix all slots at full rank.
    """

    def __init__(self, embedding: nn.Embedding, slots: int, hidden_size: int, mlp_ratio: float = 1.0):
        super().__init__()
        self.embedding = embedding
        self.slots = slots
        width = slots * hidden_size
        inner = int(mlp_ratio * hidden_size)
        self.mix = nn.Linear(width, hidden_size, bias=False)
        self.gate = nn.Linear(width, inner, bias=False)
        self.up = nn.Linear(width, inner, bias=False)
        self.down = nn.Linear(inner, hidden_size, bias=False)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.down.weight)
        nn.init.normal_(self.gate.weight, std=width ** -0.5)
        nn.init.normal_(self.up.weight, std=width ** -0.5)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[-1] != self.slots:
            raise ValueError("block width does not match the reader")
        embedded = self.embedding(tokens).float()
        scale = embedded.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()   # RMS-normalise inputs to the mixers
        flat = (embedded * scale).flatten(-2).to(self.mix.weight.dtype)   # bf16 when deployed in bf16
        mixed = self.mix(flat) + self.down(F.silu(self.gate(flat)) * self.up(flat))
        return embedded[..., -1, :] + mixed.float()


def build_reader(kind, embedding, slots, hidden_size, rank=64):
    if kind == "mixing":
        return MixingBlockReader(embedding, slots, hidden_size)
    if kind == "residual":
        return ResidualBlockReader(embedding, slots, hidden_size, rank=rank)
    raise ValueError(f"unknown reader kind {kind}")


def make_blocks(completion_ids: list[int], eos_id: int, pad_id: int, k: int):
    """Split completion+EOS into K-token blocks; targets after EOS are IGNORE."""
    ids = list(completion_ids) + [eos_id]
    count = -(-len(ids) // k)
    padded = ids + [pad_id] * (count * k - len(ids))
    targets = ids + [IGNORE] * (count * k - len(ids))
    blocks = [padded[i * k:(i + 1) * k] for i in range(count)]
    target_blocks = [targets[i * k:(i + 1) * k] for i in range(count)]
    return blocks, target_blocks


@dataclass
class BlockBatch:
    prompt_ids: torch.Tensor      # [B, Lmax] right padded
    prompt_lengths: torch.Tensor  # [B]
    blocks: torch.Tensor          # [B, Mmax, K] (input blocks, pad_id where absent)
    targets: torch.Tensor         # [B, Mmax, K] (IGNORE where absent)
    block_counts: torch.Tensor    # [B]


def collate_blocks(examples, k: int, eos_id: int, pad_id: int, device) -> BlockBatch:
    """examples: list of (prompt_ids, completion_ids)."""
    prepared = [(p, *make_blocks(c, eos_id, pad_id, k)) for p, c in examples]
    batch = len(prepared)
    lmax = max(len(p) for p, _, _ in prepared)
    mmax = max(len(b) for _, b, _ in prepared)
    prompt_ids = torch.full((batch, lmax), pad_id, dtype=torch.long)
    blocks = torch.full((batch, mmax, k), pad_id, dtype=torch.long)
    targets = torch.full((batch, mmax, k), IGNORE, dtype=torch.long)
    for i, (p, b, t) in enumerate(prepared):
        prompt_ids[i, :len(p)] = torch.tensor(p)
        blocks[i, :len(b)] = torch.tensor(b)
        targets[i, :len(t)] = torch.tensor(t)
    return BlockBatch(
        prompt_ids.to(device),
        torch.tensor([len(p) for p, _, _ in prepared], device=device),
        blocks.to(device),
        targets.to(device),
        torch.tensor([len(b) for _, b, _ in prepared], device=device),
    )


def teacher_forced_full(backbone, reader, batch: BlockBatch, k: int):
    """Run prompt + reader(B_1..B_{M-1}). Returns (hidden_full [B,T,H], positions, mask, query_index [B,M], valid [B,M])."""
    embed = backbone.get_input_embeddings()
    device = batch.prompt_ids.device
    bsz, lmax = batch.prompt_ids.shape
    mmax = batch.blocks.shape[1]
    total = lmax + mmax - 1
    prompt_embeddings = embed(batch.prompt_ids)
    macro = reader(batch.blocks[:, :mmax - 1]).to(prompt_embeddings.dtype) if mmax > 1 else None
    hidden_size = prompt_embeddings.shape[-1]
    inputs = prompt_embeddings.new_zeros(bsz, total, hidden_size)
    positions = torch.zeros(bsz, total, dtype=torch.long, device=device)
    mask = torch.zeros(bsz, total, dtype=torch.long, device=device)
    query_index = torch.zeros(bsz, mmax, dtype=torch.long, device=device)
    for i in range(bsz):
        length = int(batch.prompt_lengths[i])
        count = int(batch.block_counts[i])
        inputs[i, :length] = prompt_embeddings[i, :length]
        positions[i, :length] = torch.arange(length, device=device)
        mask[i, :length] = 1
        if count > 1:
            inputs[i, length:length + count - 1] = macro[i, :count - 1]
            positions[i, length:length + count - 1] = length - 1 + k * torch.arange(1, count, device=device)
            mask[i, length:length + count - 1] = 1
        query_index[i, :count] = torch.arange(length - 1, length - 1 + count, device=device)
    hidden = backbone.model(inputs_embeds=inputs, position_ids=positions, attention_mask=mask,
                            use_cache=False).last_hidden_state
    valid = torch.arange(mmax, device=device)[None, :] < batch.block_counts[:, None]
    return hidden, positions, mask, query_index, valid


def teacher_forced_hidden(backbone, reader, batch: BlockBatch, k: int):
    """Run prompt + reader(B_1..B_{M-1}); return writer hiddens [B, Mmax, H] and a validity mask."""
    hidden, _, _, query_index, valid = teacher_forced_full(backbone, reader, batch, k)
    gathered = torch.gather(hidden, 1, query_index.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
    return gathered, valid


def block_loss(writer, hidden, targets, blocks=None):
    logits = writer_logits(writer, hidden, blocks)  # [B, M, K, V]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=IGNORE)


@torch.no_grad()
def block_generate(backbone, writer, reader, prompt_ids_list, k: int, eos_id: int, pad_id: int, max_tokens: int,
                   device, temperature: float = 0.0, generator=None, top_k: int = 0, top_p: float = 1.0):
    """Block decoding with a KV cache (greedy if temperature == 0, else sampling at that temperature).

    Returns (tokens_before_eos, forward_steps, raw_blocks, finished) per sequence, where raw_blocks
    are the full K-token blocks actually emitted (the last one may contain EOS) and finished says
    whether EOS was produced before ``max_tokens``.
    """
    from transformers import DynamicCache

    if getattr(writer, "kind", None) == "mtp":
        from .mtp import mtp_block_generate
        return mtp_block_generate(backbone, writer, reader, prompt_ids_list, k, eos_id, pad_id, max_tokens, device,
                                  temperature, generator, top_k, top_p)
    embed = backbone.get_input_embeddings()
    bsz = len(prompt_ids_list)
    lmax = max(len(p) for p in prompt_ids_list)
    ids = torch.full((bsz, lmax), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, lmax), dtype=torch.long, device=device)
    for i, p in enumerate(prompt_ids_list):
        ids[i, lmax - len(p):] = torch.tensor(p, device=device)
        mask[i, lmax - len(p):] = 1
    lengths = mask.sum(1)
    positions = (mask.cumsum(1) - 1).clamp(min=0)
    cache = DynamicCache(config=backbone.config)  # hybrid (linear + full attention) models need the config
    out = backbone.model(inputs_embeds=embed(ids), position_ids=positions, attention_mask=mask,
                         cache=cache, use_cache=True)
    hidden = out.last_hidden_state[:, -1]
    tokens = [[] for _ in range(bsz)]
    blocks = [[] for _ in range(bsz)]
    done = [False] * bsz
    finished = [False] * bsz
    steps = [0] * bsz
    max_blocks = -(-max_tokens // k) + 1
    for step in range(1, max_blocks + 1):
        rows = decode_block(writer, hidden, temperature, generator, top_k, top_p).tolist()  # [B, K]
        for i in range(bsz):
            if done[i]:
                continue
            steps[i] += 1
            row = rows[i]
            blocks[i].append(row)
            if eos_id in row:
                tokens[i].extend(row[:row.index(eos_id)])
                done[i] = finished[i] = True
            else:
                tokens[i].extend(row)
                if len(tokens[i]) >= max_tokens:
                    done[i] = True
        if all(done):
            break
        macro = reader(torch.tensor(rows, device=device)).to(out.last_hidden_state.dtype).unsqueeze(1)
        mask = torch.cat([mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1)
        position = (lengths - 1 + k * step).unsqueeze(1)
        out = backbone.model(inputs_embeds=macro, position_ids=position, attention_mask=mask,
                             cache=cache, use_cache=True)
        hidden = out.last_hidden_state[:, -1]
    return tokens, steps, blocks, finished


def block_decode(backbone, writer, reader, prompt_ids_list, k: int, eos_id: int, pad_id: int, max_tokens: int, device):
    """Greedy block decoding. Returns completions and forward-step counts."""
    tokens, steps, _, _ = block_generate(backbone, writer, reader, prompt_ids_list, k, eos_id, pad_id,
                                         max_tokens, device)
    return tokens, steps


def rollout_batch(prompts, block_lists, k: int, eos_id: int, pad_id: int, device) -> BlockBatch:
    """Teacher-forcing batch for sampled rollouts: every emitted slot up to and including EOS is a target."""
    bsz = len(prompts)
    lmax = max(len(p) for p in prompts)
    mmax = max(len(b) for b in block_lists)
    prompt_ids = torch.full((bsz, lmax), pad_id, dtype=torch.long)
    blocks = torch.full((bsz, mmax, k), pad_id, dtype=torch.long)
    targets = torch.full((bsz, mmax, k), IGNORE, dtype=torch.long)
    for i, (prompt, emitted) in enumerate(zip(prompts, block_lists)):
        prompt_ids[i, :len(prompt)] = torch.tensor(prompt)
        for j, block in enumerate(emitted):
            blocks[i, j] = torch.tensor(block)
            if eos_id in block:
                cut = block.index(eos_id) + 1
                targets[i, j, :cut] = torch.tensor(block[:cut])
            else:
                targets[i, j] = torch.tensor(block)
    return BlockBatch(
        prompt_ids.to(device),
        torch.tensor([len(p) for p in prompts], device=device),
        blocks.to(device),
        targets.to(device),
        torch.tensor([len(b) for b in block_lists], device=device),
    )
