"""Compressed K-token blocks that stay compressed in an agent's history (2026-12-08).

In plain compressed decoding (``Engine(mode="compressed")``) a turn is written in K-token blocks, one backbone
position per block, but the next call of the agent re-reads that turn as ordinary tokens, so the KV cache only
shrinks while a turn is being written. Here every assistant turn stays compressed in the context for the rest of the
conversation. The server (``neural/serving.py``, ``Engine(keep_blocks=True)``) and the trainers (block GRPO,
distillation) build the context from the same description, defined here.

Layout of one conversation, ``segments``:
  (TOK, ids)                one backbone position per token, input embed(token): chat-template text (system, user and
                            tool messages, each turn's generation prompt)
  (BLK, blocks, n_real)     one assistant turn: its generated tokens + the stop token if it stopped, cut into K-token
                            blocks, the last block filled up with the stop token; n_real = tokens before the fillers.
                            One backbone position per block, input reader(block)
  (TBLK, blocks, n)         (2026-12-09, template_segments(tools=True)) the content of a tool response, read-only: whole
                            K-token blocks (no fillers, n = len(blocks) * K), one position per block as BLK, but not an
                            assistant turn (no MTP targets, not in Flat.queries); the remainder (< K tokens) stays TOK
Flat stream F = every token in order (block slots and fillers included). Each fed position has a flat index (a token:
its own; a block: its last slot). RoPE position = flat index. MTP depth d at a fed position with flat index i reads
token F[i + d] (the pretraining pattern; at a block position that is slot d-1 of the next block, exactly as in
compressed decoding). Block j of a turn is written at the fed position just before it (the last template token for
block 0, block j-1 for j > 0): slot 0 = lm_head(s_0), slot d = lm_head(s_d) at that position.

The chat template text of a conversation must be prefix-stable: the text of call n+1 starts with the text of call n +
the generated text (trimmed, as the template renders it: closed_text) + the end-of-turn marker (checked by the server
and by rollout_segments). The context keeps the raw generated tokens either way.
"""
from dataclasses import dataclass

import torch

TOK, BLK, TBLK = "tok", "blk", "tblk"
TOOL_OPEN, TOOL_CLOSE = "<tool_response>\n", "\n</tool_response>"


def turn_blocks(tokens, stopped, eos, k):
    """generated tokens of one turn (stop token excluded) -> (K-token blocks, n_real)"""
    seq = list(tokens) + ([eos] if stopped else [])
    n_real = len(seq)
    if not stopped and n_real % k:
        raise ValueError(f"an unfinished turn must be whole blocks ({n_real} tokens, k={k})")
    seq += [eos] * (-len(seq) % k)
    return [seq[i:i + k] for i in range(0, len(seq), k)], n_real


@dataclass
class Flat:
    tokens: list        # F
    flat: list          # flat index of every fed position
    kind: list          # 0 = token, 1 = block
    value: list         # token id, or row of `blocks`
    blocks: list        # [n_blocks][k]
    queries: list       # per BLK segment: (fed index of its first block, n_blocks, n_real)


def flatten(segments, k):
    F, flat, kind, value, blocks, queries = [], [], [], [], [], []
    for seg in segments:
        if seg[0] == TOK:
            ids = list(seg[1])
            flat.extend(range(len(F), len(F) + len(ids)))
            kind.extend([0] * len(ids))
            value.extend(ids)
            F.extend(ids)
        else:
            _, bl, n_real = seg
            if seg[0] == BLK:
                queries.append((len(flat), len(bl), n_real))
            for b in bl:
                if len(b) != k:
                    raise ValueError(f"block of width {len(b)}, k={k}")
                F.extend(b)
                flat.append(len(F) - 1)
                kind.append(1)
                value.append(len(blocks))
                blocks.append(list(b))
    return Flat(F, flat, kind, value, blocks, queries)


def plain_tokens(seg):
    """the ordinary tokens of a segment (a turn without its fillers)"""
    if seg[0] == TOK:
        return list(seg[1])
    return [t for b in seg[1] for t in b][:seg[2]]


def template_segments(encode, text, k, tools=False):
    """segments of chat-template text: [(TOK, encode(text))], or with tools=True the content of every tool response
    (between TOOL_OPEN and TOOL_CLOSE, encoded on its own) as (TBLK, whole K-token blocks, n) + its remainder as TOK.
    Server and trainers split the same text the same way, so the layouts agree."""
    if not tools:
        return [(TOK, encode(text))]
    out, pos = [], 0
    while True:
        a = text.find(TOOL_OPEN, pos)
        b = text.find(TOOL_CLOSE, a + len(TOOL_OPEN)) if a >= 0 else -1
        if b < 0:
            break
        out.append((TOK, encode(text[pos:a + len(TOOL_OPEN)])))
        content = encode(text[a + len(TOOL_OPEN):b])
        n = len(content) // k * k
        if n:
            out.append((TBLK, [content[i:i + k] for i in range(0, n, k)], n))
        out.append((TOK, content[n:]))
        pos = b
    out.append((TOK, encode(text[pos:])))
    return [sg for sg in out if sg[0] != TOK or sg[1]]


def recent_layout(segments, n, tools=0):
    """``segments`` with its last ``n`` turns (BLK) read as ordinary tokens (their n_real tokens, no fillers), older
    turns as blocks (hybrid serving with plain_recent=n); with tools=N > 0 also the tool responses (TBLK) after the
    N-th turn from the end (N=1: the responses since the last turn; plain_tools). Returns the layout and the index of
    the segment where the layout of the next call (one more turn) first differs from this one: the oldest segment
    read as tokens here (None if none, or without turns)."""
    tools = int(tools)
    blk = [i for i, s in enumerate(segments) if s[0] == BLK]
    plain = set(blk[-n:]) if n else set()
    if tools:
        last = blk[-tools] if len(blk) >= tools else -1
        plain |= {i for i, s in enumerate(segments) if s[0] == TBLK and i > last}
    out = [(TOK, plain_tokens(s)) if i in plain else s for i, s in enumerate(segments)]
    if not tools:
        return out, (blk[max(0, len(blk) - n)] if blk else None)
    return out, (min(plain) if plain else None)


def mixed_embeds(embed, reader, fl: Flat, a, b, device):
    """backbone input embeddings [1, b-a, H] of fed positions [a, b) (differentiable in the reader and the embedding)"""
    kind = fl.kind[a:b]
    ids = torch.tensor([v if c == 0 else 0 for v, c in zip(fl.value[a:b], kind)], device=device)
    out = embed(ids)
    where = [j for j, c in enumerate(kind) if c == 1]
    if where:
        rows = torch.tensor([fl.blocks[fl.value[a + j]] for j in where], device=device)
        out = out.index_put((torch.tensor(where, device=device),), reader(rows).to(out.dtype))
    return out[None]


def mtp_tokens(fl: Flat, d, a, b, device, tail=None, fill=0):
    """[1, b-a] token ids read by MTP depth d at fed positions [a, b): F[flat + d]; beyond F, ``tail`` (the slots
    being sampled, a list of [1] tensors, slot j at F index len(F) + j) or ``fill``"""
    n = len(fl.tokens)
    idx = [i + d for i in fl.flat[a:b]]
    out = torch.tensor([fl.tokens[i] if i < n else fill for i in idx], device=device)[None]
    if tail is not None:
        for j, i in enumerate(idx):
            if i >= n:
                out[0, j] = tail[i - n].reshape(())
    return out


def score_targets(fl: Flat, k):
    """(query fed index, slot, target token) of every real slot of every block, in stream order"""
    out = []
    for first, n_blocks, n_real in fl.queries:
        for j in range(n_blocks):
            for d in range(k):
                if j * k + d < n_real:
                    out.append((first + j - 1, d, fl.blocks[fl.value[first + j]][d]))
    return out


def tool_targets(segments, k):
    """(query fed index, slot, target token, index in the plain token stream) of every token of every tool-response
    block (TBLK), in stream order: block j of a response is predicted at the fed position just before it (the last
    template token for block 0, block j-1 for j > 0), slot d = its d-th token -- the same pattern as the turns' blocks
    (score_targets). The plain token stream = plain_tokens of every segment in order."""
    out, fed, tpos = [], 0, 0
    for seg in segments:
        if seg[0] == TBLK:
            for j, b in enumerate(seg[1]):
                out += [(fed + j - 1, d, b[d], tpos + j * k + d) for d in range(k)]
        fed += len(seg[1])
        tpos += len(seg[1]) if seg[0] == TOK else seg[2]
    return out


def layout_states(core, reader, mtp, fl: Flat, k, device, checkpoint=None, upto=None):
    """Teacher-forced states over the fed positions [0, upto): [s_0, s_1, .., s_{k-1}], each [1, N, H].
    core = the backbone's inner model (``model.model``); checkpoint(fn, *args) wraps the MTP calls (training)."""
    n = len(fl.flat) if upto is None else upto
    pos = torch.tensor(fl.flat[:n], device=device)[None]
    mask = torch.ones((1, n), dtype=torch.long, device=device)     # explicit: position jumps are not packed sequences
    emb = mixed_embeds(core.get_input_embeddings(), reader, fl, 0, n, device)
    s = core(inputs_embeds=emb, position_ids=pos, attention_mask=mask, use_cache=False).last_hidden_state
    states = [s]
    for d in range(1, k):
        toks = mtp_tokens(fl, d, 0, n, device)
        if checkpoint is not None:
            s = checkpoint(lambda st, tk: mtp(st, tk, pos, attention_mask=mask), s, toks)
        else:
            s = mtp(s, toks, pos, attention_mask=mask)
        states.append(s)
    return states


def rollout_segments(tok, msgs, turns, k, eos, render, tools=False):
    """segments of a finished rollout, as the server built them (tools: template_segments).
    msgs: the conversation (the first two = system + task); turns: per assistant message (tokens, stopped) with the
    generated token ids (stop token excluded); render(messages) = chat-template text with the generation prompt.
    Raises ValueError when the rendering is not prefix-stable or the tokens do not decode to the message."""
    context, rest = msgs[:2], msgs[2:]
    where = [i for i, m in enumerate(rest) if m["role"] == "assistant"]
    if len(where) != len(turns):
        raise ValueError(f"{len(where)} assistant turns, {len(turns)} recorded")
    segments, done = [], ""
    for i, (toks, stopped) in zip(where, turns):
        prompt = render(context + rest[:i])
        if not prompt.startswith(done):
            raise ValueError(f"rendering is not prefix-stable at message {i}")
        if tok.decode(toks, skip_special_tokens=True) != (rest[i]["content"] or ""):
            raise ValueError(f"tokens do not decode to the message at {i}")
        enc = lambda x: tok(x, add_special_tokens=False)["input_ids"]
        segments += template_segments(enc, prompt[len(done):], k, tools) if done else [(TOK, enc(prompt))]
        blocks, n_real = turn_blocks(toks, stopped, eos, k)
        segments.append((BLK, blocks, n_real))
        done = prompt + closed_text(rest[i]["content"] or "")
    return segments


def closed_text(content):
    """how the chat template renders a finished assistant turn after its generation prompt: Qwen3.x templates trim the
    content (a turn that ended with a newline is re-rendered without it); the served context keeps the raw tokens"""
    return content.strip() + "<|im_end|>"
