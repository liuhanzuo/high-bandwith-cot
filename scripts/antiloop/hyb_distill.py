"""Hybrid-layout scoring for distillation (2026-12-08): the turn being written is read token by token, every finished
turn sits in the history as compressed K-token blocks (block_server.py --mode hybrid, Engine(plain_turn=True)).

For one rollout, ``segments`` (neural/comp_history.py) describe the compressed layout of the whole conversation. Turn t
is written, in hybrid serving, after the fed positions [0, P_t) of that layout (history blocks + this call's template
text), as ordinary tokens. Because the model is causal, [0, P_t) is the same in the compressed layout and in the hybrid
context of turn t. So one pass over the compressed layout, with caches and without gradients ("main path"), reaches
every P_t; at the turns that are scored, a "branch" re-reads the last few fed positions and the turn's own tokens as
ordinary tokens from a read-only view of the main caches, with gradients. The branch's states equal
``layout_states(flatten(segments up to P_t + [(TOK, turn tokens)]))`` (checked by scripts/swe/test_hyb_distill.py).

Gradients reach the LoRA and the MTP head through the branch positions, and the reader through the history blocks
the branch re-reads (``branch_max`` positions before P_t, from the start of the previous turn's blocks at most).
"""
import copy
import types

import torch
from transformers.cache_utils import DynamicCache, LinearAttentionCacheLayerMixin

from neural.comp_history import BLK, TBLK, TOK, flatten, mixed_embeds, mtp_tokens, plain_tokens
from neural.masked_lora import lora_mask


def _conv_view(self, conv_states, state_idx=0, conv_kernel_size=None, **kwargs):
    full = torch.cat([self.conv_states[state_idx], conv_states], dim=-1)
    self.conv_states[state_idx] = full[..., -self.conv_kernel_size[state_idx]:]      # the view's own dict
    return full


def _recurrent_view(self, recurrent_states, state_idx=0, **kwargs):
    self.recurrent_states[state_idx] = recurrent_states
    return recurrent_states


def read_only_view(cache):
    """A cache that continues from ``cache`` without ever writing to it: attention layers append by concatenation
    into the view's own layer objects; linear-attention layers keep new states in the view's own dicts (HF updates
    those in place, which would also break autograd)."""
    out = copy.copy(cache)
    out.layers = []
    for layer in cache.layers:
        new = copy.copy(layer)
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            new.conv_states, new.recurrent_states = dict(layer.conv_states), dict(layer.recurrent_states)
            new.has_previous_state = dict(layer.has_previous_state)
            new.update_conv_state = types.MethodType(_conv_view, new)
            new.update_recurrent_state = types.MethodType(_recurrent_view, new)
        out.layers.append(new)
    return out


def turn_plan(segments, k, branch_max, branch_turns=1, plain_tools=False):
    """per assistant turn: dict(seg = index of its BLK segment, P = fed index of its first block in the compressed
    layout, start = first fed index the branch re-reads, tokens = the turn's tokens incl. the stop token).
    The branch re-reads at most branch_max fed positions, back to the first block of the turn branch_turns before
    at most (fed index 0 for the first turns).
    plain_tools (2026-12-09, serving with --compress-tools --plain-tools): the tool responses (TBLK) between the previous
    turn and this one are read as ordinary tokens in this turn's context; the turn then also carries prefix = its
    context segments and Pb = the fed index of its first token in that context, and the branch starts at the first
    of those tool responses at the latest."""
    fl = flatten(segments, k)
    plan, firsts = [], []
    seg_start, x = [], 0
    for s in segments:
        seg_start.append(x)
        x += len(s[1])
    blk = [i for i, s in enumerate(segments) if s[0] == BLK]
    for t, (i, (first, n_blocks, n_real)) in enumerate(zip(blk, fl.queries)):
        tokens = [x for b in segments[i][1] for x in b][:n_real]
        floor = firsts[t - branch_turns] if t >= branch_turns else 0
        turn = dict(seg=i, P=first, start=max(floor, first - branch_max), tokens=tokens)
        if plain_tools:
            prev = blk[t - 1] if t else -1
            tools = [j for j in range(prev + 1, i) if segments[j][0] == TBLK]
            prefix = [(TOK, plain_tokens(s)) if j in tools else s for j, s in enumerate(segments[:i])]
            turn.update(prefix=prefix, Pb=len(flatten(prefix, k).flat))
            if tools:
                turn["start"] = min(turn["start"], seg_start[tools[0]])
        plan.append(turn)
        firsts.append(first)
    return fl, plan


class HybridScorer:
    """states of scored turns in the hybrid layout. core = backbone inner model, mtp = MTP head, k = tokens written
    per step (= history block width here)."""

    def __init__(self, core, reader, mtp, k, device, chunk=8192, block_lora=False):
        """block_lora: the LoRA only at block positions (neural/masked_lora.py; patch_peft must have been applied)"""
        self.core, self.reader, self.mtp, self.k, self.device, self.chunk = core, reader, mtp, k, device, chunk
        self.block_lora = block_lora
        self.config = core.config

    def _new_caches(self):
        return [DynamicCache(config=self.config)] + [DynamicCache(config=self.mtp.config) for _ in range(self.k - 1)]

    def _feed(self, fl, a, b, caches, tail=None):
        """backbone + MTP chain over fed positions [a, b) of ``fl`` continuing ``caches``; returns [s_0 .. s_{k-1}]"""
        dev = self.device
        outs = [[] for _ in range(self.k)]
        for x in range(a, b, self.chunk):
            y = min(b, x + self.chunk)
            pos = torch.tensor(fl.flat[x:y], device=dev)[None]
            emb = mixed_embeds(self.core.get_input_embeddings(), self.reader, fl, x, y, dev)
            mask = torch.tensor(fl.kind[x:y], device=dev)[None] if self.block_lora else None
            with lora_mask(mask):
                s = self.core(inputs_embeds=emb, position_ids=pos, cache=caches[0], use_cache=True).last_hidden_state
            outs[0].append(s)
            for d in range(1, self.k):
                s = self.mtp(s, mtp_tokens(fl, d, x, y, dev), pos, cache=caches[d])
                outs[d].append(s)
        return [torch.cat(o, 1) if len(o) > 1 else o[0] for o in outs]

    def run(self, segments, plan, scored, branch_fn):
        """Main path over the compressed layout of ``segments``; at every turn index in ``scored`` (ascending),
        branch_fn(t, states, offset) gets the branch states [s_0 .. s_{k-1}] ([1, n, H], fed positions
        [offset, offset + n) of the hybrid layout of turn t, whose turn tokens start at fed index plan[t]['P'], or
        plan[t]['Pb'] with plain_tools)."""
        fl = flatten(segments, self.k)
        caches, p = self._new_caches(), 0
        for t in scored:
            turn = plan[t]
            start = turn["start"]
            assert start >= p, (start, p)
            if start > p:
                with torch.no_grad():
                    self._feed(fl, p, start, caches)
                p = start
            fb = flatten(turn.get("prefix", segments[:turn["seg"]]) + [(TOK, turn["tokens"])], self.k)
            view = [read_only_view(c) for c in caches] if p > 0 else self._new_caches()
            states = self._feed(fb, start, len(fb.flat), view)
            branch_fn(t, states, start)
            del states, view
