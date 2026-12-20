"""Serving engine for agent workloads on Qwen3.5-family hybrid models (Gated DeltaNet + full attention):
continuous batching + a per-session prompt-prefix cache, for every decoding mode of this project.

Modes (decoding is token-for-token the same algorithm as the offline functions in ``neural/mtp.py``):
  chain, k=1   plain autoregressive decoding (== ``mtp_chain_generate(k=1)``)
  chain, k>1   backbone token + k-1 chained MTP tokens per step, fed back as k positions, no verification
               (== ``mtp_chain_generate``)
  adaptive     uncompressed MTP chain with a confidence-gated block size (== ``neural/adaptive.py``): up to k
               drafted tokens per step, slot d accepted while slots 1..d all have p(token) >= tau; every row feeds
               k positions per step, the first n_i real (accepted) and the rest masked fillers
  compressed   trained K-block model: k tokens per step from one backbone position; the reader compresses the
               block into ONE input position (== ``mtp_block_generate``)
  spec         lossless speculative decoding with the MTP head as drafter: each step feeds [c, d_1..d_{k-1}]
               (c = the last verified token, d = chained MTP drafts), verifies the drafts against the backbone's own
               distributions at those positions (greedy: draft == argmax; sampling: accept with min(1, p/q), resample
               a rejection from max(p - q, 0)), so the output distribution is exactly that of plain AR decoding.
               Uses the adaptive bookkeeping (rejected columns masked out for good, per-row DeltaNet states), except
               that the accepted length is only known after the forward, so the DeltaNet states are selected
               afterwards (_DEFER)
  spec + plain_turn (keep_blocks, k=2; 2026-12-20, "hybrid with speculative writing"): the turn being written is
               decoded as in spec mode, so it has exactly the distribution of writing it one token per step on the
               same compressed history (hybrid with k=1); finished turns join the history as blocks as in hybrid

Continuous batching: rows join after their own (batch-1, chunked) prefill and leave as soon as they finish, so a long
generation never holds the others. Rows of different lengths share one left-padded KV cache (2-D attention mask);
linear-attention states are per row and need no padding.

Prefix cache: an agent re-sends the whole history every call, and the new prompt extends the previous prompt. Per
session we keep a snapshot taken right after the prompt prefill (before decoding): backbone cache over the prompt
[0, P), MTP depth-d cache over [0, P-d) (its last d positions read sampled slots, so they are dropped) and, for
each depth d, the depth d-1 state at position P-d (the one position the next prefill cannot recompute). The next
call then prefills only the new suffix. Recurrent states cannot be rolled back, so a prompt that does not extend
the snapshot exactly falls back to a full prefill (counted as a miss).

forward_steps per request = number of blocks emitted (backbone forwards that produced tokens, prefill included).
"""
import copy
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache
from transformers.cache_utils import LinearAttentionCacheLayerMixin

from .comp_history import (BLK, TOK, closed_text, flatten, mixed_embeds, mtp_tokens, pending_commands,
                           recent_layout, template_segments, turn_blocks)
from .masked_lora import lora_mask
from .mtp import _choose, _head

_FLAGS = ("is_conv_states_initialized", "is_recurrent_states_initialized", "has_previous_state", "conv_kernel_size")

# cuDNN SDPA (picked by default with torch 2.14 on B300) returns wrong values -- sometimes NaN -- for multi-token
# queries that continue from a KV cache with an explicit mask (found 2026-12-02: continued prefill of a real agent
# prompt, logit error up to 28 / NaN, which crashed the first full SWE runs with a device-side assert in sampling).
# The efficient and math kernels are correct there; square prefill, q=1 and q=2 decode were within bf16 noise.
# Every process that uses this engine (block_server, distill_chat) therefore runs without cuDNN attention.
torch.backends.cuda.enable_cudnn_sdp(False)


def _install_packed_gqa_sdpa(max_packed_query=64):
    """GQA without repeat_kv for short multi-token queries.

    transformers' sdpa path packs the query onto the KV heads only for q_len == 1; with a mask and 1 < q_len it
    calls repeat_kv, which copies the whole KV cache num_key_value_groups times in every full-attention layer at
    every step (27B: 6x). That made MTP K=2 decoding (q_len = 2) ~5x slower per step than AR on long agent contexts
    (found 2026-12-03). Here a (B, H, q, D) query becomes (B, KV, n_rep*q, D) -- rows ordered (group, position), the
    same head order as repeat_kv -- and the (B, 1, q, L) mask is tiled n_rep times along the query axis.
    """
    import torch.nn.functional as F
    from transformers.integrations import sdpa_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    original = sdpa_attention.sdpa_attention_forward

    def forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        n_rep = getattr(module, "num_key_value_groups", 1)
        bsz, heads, q_len, dim = query.shape
        if (DECODE_ATTENTION is not None and q_len <= max_packed_query and dropout == 0.0
                and not kwargs.get("output_attentions") and kwargs.get("position_bias") is None
                and DECODE_ATTENTION.supported(query, key, value, attention_mask)):
            out = DECODE_ATTENTION.decode_attention(query, key, value, attention_mask,
                                                    scaling if scaling is not None else dim ** -0.5)
            return out.transpose(1, 2).contiguous(), None
        if (n_rep > 1 and 1 < q_len <= max_packed_query and attention_mask is not None
                and attention_mask.dim() == 4 and attention_mask.shape[1] == 1 and key.shape[1] * n_rep == heads
                and not kwargs.get("output_attentions") and kwargs.get("position_bias") is None):
            packed = query.reshape(bsz, heads // n_rep, n_rep * q_len, dim)
            mask = attention_mask.repeat(1, 1, n_rep, 1)
            out = F.scaled_dot_product_attention(packed, key, value, attn_mask=mask, dropout_p=0.0, scale=scaling)
            return out.reshape(bsz, heads, q_len, dim).transpose(1, 2).contiguous(), None
        return original(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                        is_causal=is_causal, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = forward
    sdpa_attention.sdpa_attention_forward = forward
    return original


def _load_decode_attention():
    """Split-KV Triton decode attention (neural/decode_attention.py) for masked short queries; opt-in with
    HBCOT_DECODE_ATTN=1 until it has run end to end."""
    if os.environ.get("HBCOT_DECODE_ATTN", "0") != "1":
        return None
    from . import decode_attention
    return decode_attention


DECODE_ATTENTION = _load_decode_attention()
_ORIGINAL_SDPA = _install_packed_gqa_sdpa()


def _install_short_query_recurrent(max_tokens=4):
    """Route short multi-token continuations of the Gated DeltaNet layers through the decode kernels.

    transformers uses the fused per-step conv update and the recurrent delta rule only for seq_len == 1; a 2-token
    MTP step falls into the chunked prefill kernels (padded to 64-token chunks) in all 48 linear-attention layers of
    the 27B model. Both decode functions handle seq_len > 1 (the conv update concatenates the state, the recurrent
    rule loops over time), so with a cached state, seq_len <= max_tokens now takes that path. Mathematically the
    same computation; returns False (and leaves transformers untouched) if the source does not match.
    """
    import inspect
    import textwrap
    import warnings
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module

    cls = module.Qwen3_5GatedDeltaNet
    source = textwrap.dedent(inspect.getsource(cls.forward))
    conv = "if conv_state is not None and seq_len == 1 and not cache.is_recording_past(self.layer_idx):"
    recurrent = "if recurrent_state is not None and seq_len == 1:"
    if source.count(conv) != 1 or source.count(recurrent) != 1:
        warnings.warn("Qwen3_5GatedDeltaNet.forward changed; short-query recurrent path not installed")
        return False
    source = source.replace(conv, conv.replace("seq_len == 1", f"seq_len <= {max_tokens}"))
    source = source.replace(recurrent, recurrent.replace("seq_len == 1", f"seq_len <= {max_tokens}"))
    namespace = {}
    exec(compile(source, module.__file__, "exec"), module.__dict__, namespace)
    cls._original_forward = cls.forward
    cls.forward = namespace["forward"]
    return True


SHORT_QUERY_RECURRENT = _install_short_query_recurrent()


def _install_contiguous_kv_update(room=256, max_inplace=64):
    """For q_len > 1 the new key/value states reach DynamicLayer.update as a transposed, non-contiguous view
    ([B, KV, q, D] from [B, q, KV, D]); torch.cat then copies the WHOLE cached KV with its slow generic kernel.
    That was most of the remaining MTP K=2 step cost on 27B (cat 167 ms vs 24 ms per step for AR; 2026-12-03).
    Making the few new rows contiguous first keeps cat on the fast path (q_len == 1 views are already contiguous).

    Even on the fast path, cat still copied the whole KV of every full-attention layer at every decode step (27B,
    24 rows of 10k-40k tokens: 35 cats, ~20 ms per step in every mode; 2026-12-06). Appends of up to ``max_inplace``
    positions now go into ``room`` spare columns of a preallocated [B, KV, L + room, D] buffer, and ``keys`` /
    ``values`` stay prefix views of it. Longer appends (prefill chunks) still use cat (exact size, no spare memory).
    Anything that replaces ``keys`` with a fresh tensor (stack_caches, select_rows) costs one reallocation at the
    next append; a cropped view (session snapshots) appends into its own buffer's dropped columns."""
    from transformers.cache_utils import DynamicLayer

    original = DynamicLayer.update

    def append(cached, new):
        bsz, heads, length, dim = cached.shape
        q = new.shape[2]
        base = cached._base
        if (base is not None and base.dim() == 4 and base.shape[0] == bsz and base.shape[1] == heads
                and base.shape[3] == dim and cached.data_ptr() == base.data_ptr() and cached.stride() == base.stride()
                and length + q <= base.shape[2]):
            buf = base
        else:
            buf = cached.new_empty(bsz, heads, length + q + room, dim)
            buf[:, :, :length].copy_(cached)
        buf[:, :, length:length + q].copy_(new)
        return buf[:, :, :length + q]

    def update(self, key_states, value_states, *args, **kwargs):
        if (key_states.shape[2] > max_inplace or not self.is_initialized or self.keys.dim() != 4
                or self.keys.shape[2] == 0):
            return original(self, key_states.contiguous(), value_states.contiguous(), *args, **kwargs)
        self.keys = append(self.keys, key_states)
        self.values = append(self.values, value_states)
        return self.keys, self.values

    DynamicLayer.update = update
    return original


_ORIGINAL_KV_UPDATE = _install_contiguous_kv_update()

# Per-row number of real tokens in the current multi-token backbone step (adaptive mode); None = all tokens real.
_ROW_LENGTHS = [None]
# spec mode: a list while the backbone runs a block whose accepted length is not known yet. The linear-attention
# layers then leave their cached states alone and append (conv_state, [state | inputs]) and (recurrent_state,
# its inputs as a _Rerun) here; _apply_deferred writes each row's state after its accepted length.
_DEFER = [None]


def _mask_after(n, g, beta):
    """g, beta: [B, T, H]; zero both after each row's first n[b] positions (the delta rule then keeps the state)."""
    live = (torch.arange(g.shape[1], device=g.device)[None] < n[:, None])[..., None]
    return g * live.to(g.dtype), beta * live.to(beta.dtype)


class _Rerun:
    """A deferred recurrent state: the layer's inputs, rerun once n (accepted lengths) is known."""
    __slots__ = ("fn", "query", "key", "value", "g", "beta", "l2norm", "kwargs")

    def __init__(self, fn, query, key, value, g, beta, l2norm, kwargs):
        self.fn, self.query, self.key, self.value, self.g, self.beta = fn, query, key, value, g, beta
        self.l2norm, self.kwargs = l2norm, kwargs


def _cat(tensors):
    return torch.cat(tensors, 0) if len(tensors) > 1 else tensors[0]


def _copy_all(targets, sources):
    if hasattr(torch, "_foreach_copy_"):
        torch._foreach_copy_(targets, sources)
    else:
        for target, source in zip(targets, sources):
            target.copy_(source)


def _apply_deferred(records, n):
    """Write each row's linear-attention states after its first n[b] block inputs. All layers of one kind go
    through ONE batched call (layers stacked on the batch axis): 12-06, per-layer reruns cost ~14 ms per 27B step
    in kernel launches (48 fused-kernel calls plus their masking), against ~2 ms of GPU work."""
    bsz = n.shape[0]
    reruns, convs = {}, {}
    for target, data in records:
        if isinstance(data, _Rerun):
            key = (tuple(data.query.shape), tuple(data.value.shape), tuple(target.shape), target.dtype, data.l2norm,
                   tuple(sorted(data.kwargs.items())))
            reruns.setdefault(key, []).append((target, data))
        else:
            convs.setdefault((tuple(data.shape), data.dtype, tuple(target.shape)), []).append((target, data))
    for group in reruns.values():
        first, layers = group[0][1], len(group)
        g, beta = _mask_after(n.repeat(layers), _cat([d.g for _, d in group]), _cat([d.beta for _, d in group]))
        _, final = first.fn(_cat([d.query for _, d in group]), _cat([d.key for _, d in group]),
                            _cat([d.value for _, d in group]), g=g, beta=beta,
                            initial_state=_cat([t for t, _ in group]), output_final_state=True,
                            use_qk_l2norm_in_kernel=first.l2norm, **first.kwargs)
        _copy_all([t for t, _ in group], list(final.to(group[0][0].dtype).split(bsz, 0)))
    for group in convs.values():                        # conv: window ending at the n-th new input
        full = _cat([d for _, d in group])
        width = group[0][0].shape[-1]
        index = n.repeat(len(group))[:, None] + torch.arange(width, device=n.device)[None]
        window = full.gather(2, index[:, None, :].expand(-1, full.shape[1], -1))
        _copy_all([t for t, _ in group], list(window.to(group[0][0].dtype).split(bsz, 0)))


def filtered_probs(logits, temperature, top_k=0, top_p=1.0):
    """The distribution neural.text_blocks._choose samples from (temperature, top-k, nucleus), as probabilities
    (same operations, so the same tensor bit for bit)."""
    scores = logits.float() / temperature
    if top_k and top_k > 0:
        kth = scores.topk(min(top_k, scores.shape[-1]), dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    if top_p < 1.0:
        ordered, index = scores.sort(dim=-1, descending=True)
        probs = ordered.softmax(-1)
        drop = probs.cumsum(-1) - probs > top_p
        ordered = ordered.masked_fill(drop, float("-inf"))
        scores = torch.full_like(scores, float("-inf")).scatter(-1, index, ordered)
    return scores.softmax(-1)


def _multinomial(probs, generator):
    flat = probs.reshape(-1, probs.shape[-1])
    return torch.multinomial(flat, 1, generator=generator).reshape(probs.shape[:-1])


def speculative_accept(p, q, drafts, generator):
    """Speculative sampling (Leviathan et al. 2023; Chen et al. 2023) for one block per row.
    p: [B, W, V] target distributions at the W fed positions (p[:, j] = next token after block[:j+1]);
    q: [B, W-1, V] the distributions the drafts [B, W-1] were sampled from.
    Draft j is accepted with probability min(1, p(d_j) / q(d_j)) while all earlier drafts were; after a rejection the
    next token comes from max(p - q, 0) renormalised, after full acceptance from p at the last position.
    Returns n = 1 + accepted drafts (tokens of the block that stand) and the next token, sampled at position n-1."""
    width = p.shape[1]
    rows = torch.arange(p.shape[0], device=p.device)
    pd = p[:, :-1].gather(-1, drafts[..., None]).squeeze(-1)
    qd = q.gather(-1, drafts[..., None]).squeeze(-1)
    u = torch.rand(pd.shape, generator=generator, device=p.device)
    n = (u * qd < pd).long().cumprod(1).sum(1) + 1
    pn = p[rows, n - 1]
    resid = (pn - q[rows, (n - 1).clamp(max=width - 2)]).clamp_min(0)
    total = resid.sum(-1, keepdim=True)
    dist = torch.where((n < width)[:, None] & (total > 0), resid / total.clamp_min(1e-30), pn)
    return n, _multinomial(dist, generator)


def _install_row_length_deltanet():
    """Adaptive decoding feeds every row W positions per step but only its first n_i are accepted tokens; the rest
    are fillers, masked out of full attention for good. Linear-attention layers take no mask, so while _ROW_LENGTHS
    holds the per-row n_i, the short-query conv update keeps each row's conv window ending at its n_i-th token and
    the recurrent delta rule keeps each row's state after its n_i-th token. Outputs at filler positions are never
    used (they come after the real positions, and attention is causal). None everywhere else: other modes and
    prefill are untouched."""
    import torch.nn.functional as F
    from transformers.activations import ACT2FN
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module

    conv_original = module.causal_conv1d_update
    recurrent_original = module.torch_recurrent_gated_delta_rule

    def conv_update(hidden_states, conv_state, weight, bias=None, activation=None):
        lengths, record = _ROW_LENGTHS[0], _DEFER[0]
        if lengths is None and record is None:
            return conv_original(hidden_states, conv_state, weight, bias, activation)
        _, channels, seq_len = hidden_states.shape
        state_len = conv_state.shape[-1]
        full = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
        if record is not None:                                # spec: state chosen after verification
            record.append((conv_state, full))
        else:
            index = lengths.to(full.device)[:, None] + torch.arange(state_len, device=full.device)[None]
            conv_state.copy_(full.gather(2, index[:, None, :].expand(-1, channels, -1)))
        out = F.conv1d(full, weight.unsqueeze(1), bias, padding=0, groups=channels)[:, :, -seq_len:]
        if activation is not None:
            out = ACT2FN[activation](out)
        return out.to(hidden_states.dtype)

    def recurrent(query, key, value, g, beta, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, **kwargs):
        """Per-row state lengths on top of the regular implementation (FLA's fused kernel when installed). The
        gated delta rule leaves the state exactly unchanged at a position with g = 0 (decay exp(0) = 1) and beta = 0
        (zero write), so masking g and beta after each row's length gives the state after that length; outputs at
        the real positions are untouched (causal). 12-06: this replaced a per-position PyTorch loop that cost
        ~30 ms per 27B step (2,100 extra kernel launches) against the fused kernel."""
        lengths, record = _ROW_LENGTHS[0], _DEFER[0]
        call = lambda gg, bb, init, final: recurrent_original(
            query, key, value, g=gg, beta=bb, initial_state=init, output_final_state=final,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
        if (lengths is None and record is None) or initial_state is None:
            return call(g, beta, initial_state, output_final_state)
        if record is not None:        # spec: outputs from the real inputs; the state is set after verification
            out, _ = call(g, beta, initial_state, False)
            record.append((initial_state, _Rerun(recurrent_original, query, key, value, g, beta,
                                                 use_qk_l2norm_in_kernel, kwargs)))
            return out, (initial_state if output_final_state else None)    # the cache copies it onto itself
        return call(*_mask_after(lengths.to(g.device), g, beta), initial_state, output_final_state)

    module.causal_conv1d_update = conv_update
    module.torch_recurrent_gated_delta_rule = recurrent
    return True


ROW_LENGTH_DELTANET = _install_row_length_deltanet()


def _pad_left(t, n):
    if n == 0:
        return t
    return torch.cat([t.new_zeros(t.shape[0], t.shape[1], n, t.shape[3]), t], dim=2)


def stack_caches(parts):
    """parts: [(cache, seq_len)], each cache with batch B_i and full-attention length seq_len. Returns a new cache
    with batch sum(B_i), KV left-padded to the max length. Always allocates new tensors (inputs stay valid)."""
    lmax = max(length for _, length in parts)
    base = parts[0][0]
    out = copy.copy(base)
    out.layers = []
    for i, layer in enumerate(base.layers):
        group = [cache.layers[i] for cache, _ in parts]
        new = copy.copy(layer)
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            new.conv_states = {s: (torch.cat([g.conv_states[s] for g in group]) if layer.is_conv_states_initialized[s]
                                   else None) for s in layer.conv_states}
            new.recurrent_states = {s: (torch.cat([g.recurrent_states[s] for g in group])
                                        if layer.is_recurrent_states_initialized[s] else None)
                                    for s in layer.recurrent_states}
            for attr in _FLAGS:
                setattr(new, attr, dict(getattr(layer, attr)))
        else:
            new.keys = torch.cat([_pad_left(g.keys, lmax - length) for g, (_, length) in zip(group, parts)])
            new.values = torch.cat([_pad_left(g.values, lmax - length) for g, (_, length) in zip(group, parts)])
        out.layers.append(new)
    return out


def select_rows(cache, index, trim=0):
    """Keep batch rows ``index`` (LongTensor) and drop the first ``trim`` (all-padding) KV columns, in place."""
    for layer in cache.layers:
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            for s in layer.conv_states:
                if layer.is_conv_states_initialized[s]:
                    layer.conv_states[s] = layer.conv_states[s][index]
                if layer.is_recurrent_states_initialized[s]:
                    layer.recurrent_states[s] = layer.recurrent_states[s][index]
        else:
            layer.keys = layer.keys[index, :, trim:]
            layer.values = layer.values[index, :, trim:]


def extract_row(cache, i, length):
    """A new batch-1 cache with row i: its last ``length`` KV columns (rows are left-padded) and its linear-attention
    states, copied (the batch cache keeps changing)."""
    out = copy.copy(cache)
    out.layers = []
    for layer in cache.layers:
        new = copy.copy(layer)
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            new.conv_states = {s: (layer.conv_states[s][i:i + 1].clone() if layer.is_conv_states_initialized[s]
                                   else None) for s in layer.conv_states}
            new.recurrent_states = {s: (layer.recurrent_states[s][i:i + 1].clone()
                                        if layer.is_recurrent_states_initialized[s] else None)
                                    for s in layer.recurrent_states}
            for attr in _FLAGS:
                setattr(new, attr, dict(getattr(layer, attr)))
        else:
            new.keys = layer.keys[i:i + 1, :, layer.keys.shape[2] - length:].clone()
            new.values = layer.values[i:i + 1, :, layer.values.shape[2] - length:].clone()
        out.layers.append(new)
    return out


def _crop(cache, length):
    for layer in cache.layers:
        if not isinstance(layer, LinearAttentionCacheLayerMixin):
            layer.keys = layer.keys[:, :, :length]
            layer.values = layer.values[:, :, :length]


def _cache_bytes(caches):
    total = 0
    for cache in caches:
        for layer in cache.layers:
            if isinstance(layer, LinearAttentionCacheLayerMixin):
                tensors = list(layer.conv_states.values()) + list(layer.recurrent_states.values())
            else:                                   # KV may be a prefix view of a buffer with spare columns
                total += sum(t.untyped_storage().nbytes() for t in (layer.keys, layer.values) if t is not None)
                continue
            total += sum(t.numel() * t.element_size() for t in tensors if t is not None)
    return total


@dataclass
class Session:
    ids: list
    caches: list
    bounds: list
    nbytes: int
    last_used: float
    fed: int = 0                   # keep_blocks: backbone/MTP positions in the caches


@dataclass
class History:
    """keep_blocks: one conversation so far (CPU; survives GPU-cache evictions, the context is rebuilt from it).
    text = what the next call's chat-template text must start with; segments: neural/comp_history.py."""
    text: str
    segments: list


@dataclass
class Row:
    item: dict
    plen: int
    last: int
    tokens: list = field(default_factory=list)
    steps: int = 0
    finished: bool = False
    started: float = 0.0
    n: int = 1                     # adaptive: tokens accepted (and fed) this step
    verified: list = field(default_factory=list)   # spec: drafts accepted in the last step, emitted next step
    hist: list = None              # keep_blocks: segments up to this call's prompt


class Engine:
    def __init__(self, backbone, mode, k, eos_id, mtp=None, reader=None, max_new_tokens=8192, temperature=0.7,
                 top_k=20, top_p=0.8, seed=0, max_batch=24, token_budget=1_200_000, prefill_chunk=8192,
                 session_budget_bytes=80 * 2**30, device="cuda", on_done=None, tau=0.9, keep_blocks=False,
                 encode=None, detok=None, close=None, plain_turn=False, block_k=None, plain_recent=0,
                 block_lora=False, compress_tools=False, plain_tools=False, keep_head=0, keep_tail=0, force_after=None):
        """keep_blocks (compressed mode, 2026-12-08): every finished assistant turn stays compressed in its session's
        context (neural/comp_history.py); items then carry "text" (the chat-template text of ``ids``), encode(text)
        -> ids tokenizes a suffix, detok(tokens) -> the reply text, close(reply) -> how the template renders the finished
        turn after its generation prompt (default: comp_history.closed_text).
        plain_turn (chain mode + keep_blocks, 2026-12-08, "hybrid"): the turn being written is decoded like chain mode
        (K tokens per step, fed back as K ordinary positions), and once it stops it joins the history as compressed
        blocks, exactly as in keep_blocks compressed mode. The session keeps the caches as they were right after this
        call's prefill (linear-attention states cannot be cut back); the next call feeds the finished turn's blocks
        through the reader from there.
        block_k (plain_turn only): width of the history blocks when it differs from k, the tokens written per step
        (e.g. k=1, block_k=2: the turn written autoregressively, history read as 2-token blocks).
        plain_recent (plain_turn only, 2026-12-08): the last ``plain_recent`` finished turns of the history are read as
        ordinary tokens, older ones as blocks (recent_layout). The histories still record every turn as blocks. The
        session then keeps the caches at the start of the turn that the next call reads as blocks (or, while the
        history has fewer turns, at the end of the prompt, as with plain_recent=0).
        block_lora (keep_blocks only, 2026-12-08): the backbone calls that feed history blocks set
        neural/masked_lora.lora_mask to the block positions, so a HookLoRA adapter applies there only; every other
        call (decoding, template text) runs without a mask = the base weights.
        compress_tools (keep_blocks only, 2026-12-09): the content of every tool response in the new template text of
        a call joins the history as read-only blocks (comp_history.template_segments, TBLK), read through the reader
        like the turns' blocks (and with block_lora, the LoRA applies there too). "reads" (2026-12-10): only the
        responses that are not file content -- a cat/sed -n/head/tail or `git show`/`git diff` response stays
        ordinary tokens, a grep/find listing or a test log becomes blocks (comp_history.tool_kind).
        plain_tools (plain_turn + compress_tools, False/True or N): the tool responses after the N-th turn from the end
        (True = 1: since the last turn) are read as ordinary tokens, older ones as blocks (recent_layout(tools=N));
        the session keeps the caches at the start of the first of them, which the next call reads as blocks.
        keep_head/keep_tail (compress_tools only, 2026-12-10): every compressed tool response keeps its first/last
        this many tokens as ordinary tokens, only the middle becomes blocks (comp_history.template_segments). A
        listing or a log says what it found in its first lines; with the whole response unreadable the model
        re-issues the command that produced it (the loops that cost --compress-tools reads 30 points).
        force_after (chain mode, 2026-12-09): [(context token ids, token id)] -- a row whose last written tokens equal
        a context gets that token instead of the sampled one, at any slot of a step (format guard for the fixed end of
        a tool call: block_server --call-guard). The first block of a reply (written in the prefill) is not guarded.
        plain_turn with mode="spec" (2026-12-20): the turn is written by lossless speculative decoding (MTP draft,
        verified against the backbone on the same mixed context), i.e. with the distribution of plain_turn with k=1
        at about 1/(1 + acceptance) backbone forwards per token. k=2 only: the session keeps the MTP depth-d columns
        of the prompt's last d positions, which read the reply's first d tokens; at k=2 that is the backbone's own
        token (final), at k>2 it would include a draft that may be rejected."""
        assert mode in ("chain", "compressed", "adaptive", "spec")
        assert not plain_turn or (mode in ("chain", "spec") and keep_blocks and reader is not None), \
            "plain_turn: chain or spec + keep_blocks"
        assert not (plain_turn and mode == "spec") or k == 2, "plain_turn + spec: k=2 only"
        assert not keep_blocks or ((mode == "compressed" or plain_turn) and encode is not None and detok is not None)
        self.keep_blocks, self.encode, self.detok, self.close = keep_blocks, encode, detok, close or closed_text
        self.plain_turn = plain_turn
        self.block_k = block_k or k
        self.plain_recent = plain_recent
        self.block_lora = block_lora
        assert not block_lora or keep_blocks, "block_lora needs keep_blocks"
        assert plain_recent == 0 or plain_turn, "plain_recent needs plain_turn"
        assert self.block_k == k or plain_turn, "block_k != k needs plain_turn"
        self.compress_tools, self.plain_tools = compress_tools, int(plain_tools)
        self.keep_head, self.keep_tail = int(keep_head), int(keep_tail)
        assert not compress_tools or keep_blocks, "compress_tools needs keep_blocks"
        assert not plain_tools or (plain_turn and compress_tools), "plain_tools needs plain_turn and compress_tools"
        assert not (keep_head or keep_tail) or compress_tools, "keep_head/keep_tail need compress_tools"
        self.histories = {}
        assert not force_after or mode == "chain", "force_after: chain mode only"
        self.force_after = [(torch.tensor(list(ctx), device=device), int(tok)) for ctx, tok in (force_after or [])]
        self._tail = None           # force_after: the last written tokens of every row [B, longest context]
        assert k == 1 or mtp is not None, "k > 1 needs the MTP head"
        assert mode != "compressed" or reader is not None
        self.backbone, self.mode, self.k, self.eos = backbone, mode, k, eos_id
        self.mtp, self.reader = mtp, reader
        self.depths = k - 1
        self.max_new_tokens, self.temperature, self.top_k, self.top_p = max_new_tokens, temperature, top_k, top_p
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.max_batch, self.token_budget, self.chunk = max_batch, token_budget, prefill_chunk
        self.session_budget_bytes = session_budget_bytes
        self.device = device
        self.on_done = on_done or (lambda row, result: None)
        self.inbox = queue.Queue()
        self.sessions = {}
        self.rows, self.caches, self.mask, self.block = [], None, None, None
        self.row_ok = None          # per-row flag: all logits of the last step were finite
        self._ok = None
        self.fatal = None           # set on an unrecoverable CUDA error; the server then refuses requests
        self.stats = {"requests": 0, "generated_tokens": 0, "forward_steps": 0, "prompt_tokens": 0,
                      "prefill_tokens": 0, "prefix_hits": 0, "prefix_misses": 0, "evictions": 0, "engine_steps": 0,
                      "max_rows": 0, "oom_recoveries": 0, "errors": 0, "nonfinite_rows": 0}
        if keep_blocks:
            self.stats.update(history_fresh=0, history_hit=0, history_rebuilt=0, history_reset=0, fed_tokens=0,
                              flat_tokens=0)
        self.adaptive, self.spec, self.tau = mode in ("adaptive", "spec"), mode == "spec", tau
        self._conf_log = None       # adaptive: _choose appends p(chosen token) per call
        self._q_log = None          # spec: _choose appends the distribution each draft was sampled from
        self.conf = self.dmasks = self.bounds = None     # spec: self.conf holds the drafts' q [B, k-1, V]
        self.phase_times = None     # benchmarking: {phase: seconds}; when a dict, steps synchronize at phase ends
        self._phase_t = None
        if self.adaptive:
            assert 2 <= k <= 4 and SHORT_QUERY_RECURRENT and ROW_LENGTH_DELTANET, f"{mode} needs 2 <= k <= 4"
            self.stats["accept_hist"] = [0] * (k + 1)

    # ------------------------------------------------------------------ helpers
    def _choose(self, logits):
        """Sample; rows with non-finite logits are sampled from zeros (never a device assert) and flagged."""
        logits = logits.float()
        finite = torch.isfinite(logits).all(-1)
        self._ok = finite if self._ok is None else self._ok & finite
        logits = torch.where(finite[..., None], logits, torch.zeros_like(logits))
        if self._q_log is not None:      # spec: remember the draft distribution (greedy: placeholder)
            if self.temperature <= 0:
                token = logits.argmax(-1)
                self._q_log.append(logits.new_zeros(token.shape + (1,)))
            else:
                probs = filtered_probs(logits, self.temperature, self.top_k, self.top_p)
                token = _multinomial(probs, self.generator)
                self._q_log.append(probs)
            return token
        token = _choose(logits, self.temperature, self.generator, self.top_k, self.top_p)
        if self._conf_log is not None:   # confidence = untempered p(chosen token) (greedy: the max probability)
            self._conf_log.append(logits.softmax(-1).gather(-1, token[..., None]).squeeze(-1))
        return token

    def _guard(self, token):
        """force_after: rows whose last written tokens equal a rule's context take that rule's token (no-op without
        rules); keeps self._tail up to date with the tokens of this step"""
        if not self.force_after:
            return token
        for ctx, forced in self.force_after:
            hit = (self._tail[:, -len(ctx):] == ctx).all(-1)
            token = torch.where(hit, torch.full_like(token, forced), token)
        self._tail = torch.cat([self._tail[:, 1:], token[:, None]], 1)
        return token

    def _phase(self, name=None):
        """Benchmark-only phase timer: synchronizes and charges the time since the last mark to ``name``
        (no-op unless self.phase_times is a dict)."""
        if self.phase_times is None:
            return
        torch.cuda.synchronize()
        now = time.perf_counter()
        if name is not None and self._phase_t is not None:
            self.phase_times[name] = self.phase_times.get(name, 0.0) + now - self._phase_t
        self._phase_t = now

    def _new_caches(self):
        caches = [DynamicCache(config=self.backbone.config)]
        caches += [DynamicCache(config=self.mtp.config) for _ in range(self.depths)]
        return caches

    def _evict(self, keep=()):
        total = sum(s.nbytes for s in self.sessions.values())
        for sid, sess in sorted(self.sessions.items(), key=lambda kv: kv[1].last_used):
            if total <= self.session_budget_bytes:
                break
            if sid in keep:
                continue
            total -= sess.nbytes
            del self.sessions[sid]
            self.stats["evictions"] += 1

    # ------------------------------------------------------------------ prefill (batch 1, chunked, prefix-cached)
    @torch.no_grad()
    def _prefill(self, sid, ids):
        dev, chunk, depths = self.device, self.chunk, self.depths
        sess = self.sessions.pop(sid, None) if sid else None
        p = 0
        if (sess is not None and depths < len(sess.ids) < len(ids) and ids[:len(sess.ids)] == sess.ids):
            p, caches, bounds = len(sess.ids), sess.caches, sess.bounds
            self.stats["prefix_hits"] += 1
        else:
            if sess is not None:
                self.stats["prefix_misses"] += 1
            caches, bounds = self._new_caches(), None
        length = len(ids)
        self.stats["prefill_tokens"] += length - p
        t = torch.tensor([ids], device=dev)
        hidden = []
        for a in range(p, length, chunk):
            b = min(length, a + chunk)
            pos = torch.arange(a, b, device=dev)[None]
            hidden.append(self.backbone.model(input_ids=t[:, a:b], position_ids=pos, cache=caches[0],
                                              use_cache=True).last_hidden_state)
        state = torch.cat(hidden, 1) if len(hidden) > 1 else hidden[0]       # s_0 over [p, length)
        start_prev = p
        slots = [self._choose(self.backbone.lm_head(state[:, -1]))]
        new_bounds = []
        for d in range(1, depths + 1):
            new_bounds.append(state[:, length - d - start_prev].clone())      # s_{d-1} at length-d (next call)
            start = p - d if p else 0
            state_in = torch.cat([bounds[d - 1][:, None], state], 1) if p else state     # s_{d-1} over [start, L)
            tokens = torch.cat([t[:, start + d:], torch.stack(slots[:d], 1)], 1)       # token_{pos+d}
            outs = []
            for a in range(start, length, chunk):
                b = min(length, a + chunk)
                pos = torch.arange(a, b, device=dev)[None]
                outs.append(self.mtp(state_in[:, a - start:b - start], tokens[:, a - start:b - start], pos,
                                     cache=caches[d]))
            state = torch.cat(outs, 1) if len(outs) > 1 else outs[0]
            start_prev = start
            slots.append(self._choose(_head(self.mtp, state[:, -1])))
        return caches, torch.stack(slots, 1), new_bounds

    def _snapshot(self, sid, ids, caches, bounds):
        if not sid:
            return
        for d in range(1, self.depths + 1):
            _crop(caches[d], len(ids) - d)
        self.sessions[sid] = Session(list(ids), caches, bounds, _cache_bytes(caches), time.monotonic())

    # ------------------------------------------------------------------ keep_blocks: compressed history
    @torch.no_grad()
    def _prefill_mixed(self, item):
        """Prefill for keep_blocks: the session's compressed history (cached on the GPU, or rebuilt from its segments
        after an eviction) + this call's new template text, as ordinary tokens. Returns (caches, first block, info)."""
        dev, chunk, depths, sid = self.device, self.chunk, self.depths, item.get("sid")
        hist = self.histories.get(sid) if sid else None
        sess = self.sessions.pop(sid, None) if sid else None
        text = item["text"]
        if hist is not None and len(text) > len(hist.text) and text.startswith(hist.text):
            # (2026-12-10, compress_tools="reads") the calls that produced this call's tool responses sit in the
            # earlier history, not in this suffix: pair the suffix's responses with the calls history left unanswered
            segments = hist.segments + template_segments(self.encode, text[len(hist.text):], self.block_k,
                                                         self.compress_tools, pending_commands(hist.text),
                                                         self.keep_head, self.keep_tail)
            kind = "hit" if sess is not None else "rebuilt"
        else:
            segments, kind, sess = [(TOK, list(item["ids"]))], ("fresh" if hist is None else "reset"), None
        self.stats["history_" + kind] += 1
        if sess is not None:
            self.stats["prefix_hits"] += 1
        elif hist is not None:
            self.stats["prefix_misses"] += 1
        layout, snap_seg = (recent_layout(segments, self.plain_recent, self.plain_tools)
                            if self.plain_recent or self.plain_tools else (segments, None))
        fl = flatten(layout, self.block_k)
        n, p = len(fl.flat), (sess.fed if sess is not None else 0)
        caches = sess.caches if sess is not None else self._new_caches()
        if not (p < n and fl.kind[-1] == 0 and all(c == 0 for c in fl.kind[n - depths - 1:])):
            raise ValueError("keep_blocks: the prompt must end with at least k template tokens")
        self.stats["prefill_tokens"] += n - p
        embed = self.backbone.get_input_embeddings()
        snap = None
        if snap_seg is not None:     # plain_recent/_tools: the next call reads layout[snap_seg] as blocks; keep the caches
            q = len(flatten(layout[:snap_seg], self.block_k).flat)                     # at its start
            assert p <= q < n, (p, q, n)
            self._feed_mixed(fl, p, q, caches)
            snap, p = ([extract_row(c, 0, q) for c in caches], q), q
        hidden = []
        for a in range(p, n, chunk):
            b = min(n, a + chunk)
            pos = torch.tensor(fl.flat[a:b], device=dev)[None]      # no mask (one row, no padding), as in _prefill:
            emb = mixed_embeds(embed, self.reader, fl, a, b, dev)   # with a cache, position jumps are not read as
            with lora_mask(torch.tensor(fl.kind[a:b], device=dev)[None] if self.block_lora else None):  # packed seqs
                hidden.append(self.backbone.model(inputs_embeds=emb, position_ids=pos, cache=caches[0],
                                                  use_cache=True).last_hidden_state)
        state = torch.cat(hidden, 1) if len(hidden) > 1 else hidden[0]           # s_0 over [p, n)
        assert not self.spec or n - depths >= p, (n, p, depths)
        slots = [self._choose(self.backbone.lm_head(state[:, -1]))]
        bounds = []                  # spec: s_{d-1} at fed index n-d (the next step re-feeds depth d from there)
        for d in range(1, depths + 1):
            if self.spec:
                bounds.append(state[:, n - d - p].clone())
            outs = []
            for a in range(p, n, chunk):
                b = min(n, a + chunk)
                pos = torch.tensor(fl.flat[a:b], device=dev)[None]
                outs.append(self.mtp(state[:, a - p:b - p], mtp_tokens(fl, d, a, b, dev, tail=slots[:d]), pos,
                                     cache=caches[d]))
            state = torch.cat(outs, 1) if len(outs) > 1 else outs[0]
            slots.append(self._choose(_head(self.mtp, state[:, -1])))
        self.stats["fed_tokens"] += n
        self.stats["flat_tokens"] += len(fl.tokens)
        return caches, torch.stack(slots, 1), dict(fed=n, flat=len(fl.tokens), segments=segments, kind=kind, snap=snap,
                                                   bounds=bounds)

    def _feed_mixed(self, fl, a0, b0, caches):
        """backbone + MTP chain over fed positions [a0, b0) of ``fl`` (all MTP inputs inside fl), into ``caches``"""
        dev, embed = self.device, self.backbone.get_input_embeddings()
        for a in range(a0, b0, self.chunk):
            b = min(b0, a + self.chunk)
            pos = torch.tensor(fl.flat[a:b], device=dev)[None]
            with lora_mask(torch.tensor(fl.kind[a:b], device=dev)[None] if self.block_lora else None):
                s = self.backbone.model(inputs_embeds=mixed_embeds(embed, self.reader, fl, a, b, dev),
                                        position_ids=pos, cache=caches[0], use_cache=True).last_hidden_state
            for d in range(1, self.depths + 1):
                s = self.mtp(s, mtp_tokens(fl, d, a, b, dev), pos, cache=caches[d])

    def _close_turn(self, i, row):
        """keep_blocks: row i stopped -- its session continues from its compressed context (the last block is fed at
        the next call, when the MTP inputs after it are known)."""
        sid = row.item.get("sid")
        if not sid:
            return
        blocks, n_real = turn_blocks(row.tokens, True, self.eos, self.block_k)
        blk = (BLK, blocks, n_real)
        if self.plain_turn:          # the session holds the caches of this call's prompt (saved in _admit); the next
            self.histories[sid] = History(row.item["text"] + self.close(self.detok(row.tokens)),   # call feeds this
                                          row.hist + [blk])                                      # turn's blocks
            if sid in self.sessions:
                self.sessions[sid].last_used = time.monotonic()
            return
        fed = int(self.mask[i].sum())
        caches = [extract_row(cache, i, fed) for cache in self.caches]
        self.histories[sid] = History(row.item["text"] + self.close(self.detok(row.tokens)), row.hist + [blk])
        self.sessions[sid] = Session(None, caches, None, _cache_bytes(caches), time.monotonic(), fed=fed)
        self._evict(keep={r.item.get("sid") for r in self.rows})

    # ------------------------------------------------------------------ batch management
    def _admit(self, items):
        if self.adaptive:
            return self._admit_adaptive(items)
        parts, new_rows, snaps, plain_snaps = [], [], [], []
        for item in items:
            self._ok = None
            if self.keep_blocks:
                caches, block, info = self._prefill_mixed(item)
                fed, flat, hist = info["fed"], info["flat"], info["segments"]
                item["history"] = info["kind"]
            else:
                caches, block, bounds = self._prefill(item.get("sid"), item["ids"])
                fed = flat = len(item["ids"])
                hist = None
            if not bool(self._ok.all()):                   # corrupt prefill: fail this request only
                self.stats["nonfinite_rows"] += 1
                self.sessions.pop(item.get("sid"), None)
                self._finish(Row(item=item, plen=len(item["ids"]), last=0), "non-finite logits in prefill")
                continue
            parts.append((caches, fed, block))
            new_rows.append(Row(item=item, plen=flat, last=flat - 1, started=time.monotonic(), hist=hist))
            if not self.keep_blocks:
                snaps.append((item.get("sid"), item["ids"], caches, bounds))
            elif self.plain_turn and item.get("sid"):
                plain_snaps.append((item["sid"], *(info["snap"] or (caches, fed))))
        if not parts:
            return
        old = [(self.caches, self.mask.shape[1], self.block)] if self.rows else []
        everything = old + parts
        lmax = max(length for _, length, _ in everything)
        self.caches = [stack_caches([(c[j], length) for c, length, _ in everything]) for j in range(1 + self.depths)]
        masks = []
        if old:
            masks.append(torch.nn.functional.pad(self.mask, (lmax - self.mask.shape[1], 0)))
        for _, length, _ in parts:
            m = torch.zeros((1, lmax), dtype=torch.long, device=self.device)
            m[:, lmax - length:] = 1
            masks.append(m)
        self.mask = torch.cat(masks)
        self.block = torch.cat([blk for _, _, blk in everything])
        if self.row_ok is not None:
            self.row_ok = torch.cat([self.row_ok, torch.ones(len(parts), dtype=torch.bool, device=self.device)])
        self.rows += new_rows
        for sid, ids, caches, bounds in snaps:            # after stacking: the batch holds its own copies
            self._snapshot(sid, ids, caches, bounds)
        for sid, caches, fed in plain_snaps:              # plain_turn: the prompt's caches, for the next call
            self.sessions[sid] = Session(None, caches, None, _cache_bytes(caches), time.monotonic(), fed=fed)
        self._evict(keep={r.item.get("sid") for r in self.rows})
        self.stats["max_rows"] = max(self.stats["max_rows"], len(self.rows))

    def _keep(self, keep):
        if len(keep) == len(self.rows):
            return
        self.rows = [self.rows[i] for i in keep]
        if not self.rows:
            self.caches = self.mask = self.block = self.row_ok = None
            return
        index = torch.tensor(keep, device=self.device)
        if self.adaptive:
            return self._keep_adaptive(index)
        mask = self.mask[index]
        trim = int((mask.sum(0) > 0).nonzero()[0])
        for cache in self.caches:
            select_rows(cache, index, trim)
        self.mask = mask[:, trim:]
        self.block = self.block[index]
        if self.row_ok is not None:
            self.row_ok = self.row_ok[index]

    def _finish(self, row, error=None):
        if self.keep_blocks and (error is not None or not row.finished):    # this conversation cannot continue
            self.histories.pop(row.item.get("sid"), None)                   # as it was served: start it over
            self.sessions.pop(row.item.get("sid"), None)
        self.stats["requests"] += 1
        if error is None:
            self.stats["generated_tokens"] += len(row.tokens)
            self.stats["forward_steps"] += row.steps
            self.stats["prompt_tokens"] += row.plen
        else:
            self.stats["errors"] += 1
        self.on_done(row, error)

    # ------------------------------------------------------------------ one decoding step for all rows
    @torch.no_grad()
    def _step(self):
        if self.adaptive:
            return self._step_spec() if self.spec else self._step_adaptive()
        self.stats["engine_steps"] += 1
        blocks = self.block.tolist()
        oks = self.row_ok.tolist() if self.row_ok is not None else [True] * len(self.rows)
        keep = []
        for i, row in enumerate(self.rows):
            if not oks[i]:                                  # its state went non-finite: fail this row only
                self.stats["nonfinite_rows"] += 1
                self.sessions.pop(row.item.get("sid"), None)
                self._finish(row, "non-finite logits in decoding")
                continue
            row.steps += 1
            done = False
            if self.mode == "chain":
                for token in blocks[i]:
                    if token == self.eos:
                        done = row.finished = True
                        break
                    row.tokens.append(token)
                    if len(row.tokens) >= self.max_new_tokens:
                        done = True
                        break
            elif self.eos in blocks[i]:
                row.tokens.extend(blocks[i][:blocks[i].index(self.eos)])
                done = row.finished = True
            else:
                row.tokens.extend(blocks[i])
                done = len(row.tokens) >= self.max_new_tokens
            if done and self.keep_blocks and row.finished:
                self._close_turn(i, row)
            if done:
                self._finish(row)
            else:
                keep.append(i)
        self._keep(keep)
        if not self.rows:
            return
        bsz, dev, k = len(self.rows), self.device, self.k
        self._ok = None
        if self.mode == "chain":
            last = torch.tensor([r.last for r in self.rows], device=dev)
            positions = last[:, None] + torch.arange(1, k + 1, device=dev)[None]
            self.mask = torch.cat([self.mask, torch.ones((bsz, k), dtype=self.mask.dtype, device=dev)], 1)
            if self.force_after:                            # row.tokens already holds the block fed in this step
                n = max(len(ctx) for ctx, _ in self.force_after)
                self._tail = torch.tensor([([-1] * n + r.tokens)[-n:] for r in self.rows], device=dev)
            self._phase("bookkeeping")
            hidden = self.backbone.model(input_ids=self.block, attention_mask=self.mask, position_ids=positions,
                                         cache=self.caches[0], use_cache=True).last_hidden_state
            self._phase("backbone")
            slots = [self._guard(self._choose(self.backbone.lm_head(hidden[:, -1])))]
            self._phase("sample")
            stream, state = self.block, hidden
            for d in range(1, k):
                nxt = torch.cat([stream[:, d:]] + [s[:, None] for s in slots[:d]], dim=1)[:, :k]
                state = self.mtp(state, nxt, positions, attention_mask=self.mask, cache=self.caches[d])
                slots.append(self._guard(self._choose(_head(self.mtp, state[:, -1]))))
            self._phase("draft")
            for r in self.rows:
                r.last += k
        else:
            positions = torch.tensor([r.plen - 1 + k * r.steps for r in self.rows], device=dev)[:, None]
            self.mask = torch.cat([self.mask, torch.ones((bsz, 1), dtype=self.mask.dtype, device=dev)], 1)
            macro = self.reader(self.block).to(self.backbone.lm_head.weight.dtype).unsqueeze(1)
            hidden = self.backbone.model(inputs_embeds=macro, position_ids=positions, attention_mask=self.mask,
                                         cache=self.caches[0], use_cache=True).last_hidden_state
            slots = [self._choose(self.backbone.lm_head(hidden[:, -1]))]
            state = hidden
            for d in range(1, k):
                state = self.mtp(state, slots[-1][:, None], positions, attention_mask=self.mask, cache=self.caches[d])
                slots.append(self._choose(_head(self.mtp, state[:, -1])))
        self.block = torch.stack(slots, 1)
        self.row_ok = self._ok
        self._phase("bookkeeping")

    # ------------------------------------------------------------------ adaptive block size
    # Per row: backbone cache over the fed positions [0, P) and MTP depth-d cache whose CONFIRMED columns cover
    # [0, P-d) (columns reading an unconfirmed draft and filler columns stay in the cache but are masked out for good
    # by that depth's own 2-D mask), plus the depth d-1 state at P-d (self.bounds). A step with n_i accepted tokens:
    # backbone over W = k positions [P, P+W) (first n_i real); depth d over [P-d, P+W) with input tokens = accepted
    # tokens, then the d new drafts, then fillers; its last real output is at index n_i+d-1. Same algorithm as
    # neural/adaptive.py (which batches rows by n instead).
    def _admit_adaptive(self, items):
        parts, new_rows, snaps, plain_snaps = [], [], [], []
        for item in items:
            self._ok = None
            if self.spec:
                self._q_log = []
            else:
                self._conf_log = []
            try:
                if self.keep_blocks:     # spec + plain_turn: mixed history prefill; fed columns != positions
                    caches, block, info = self._prefill_mixed(item)
                    bounds, fed, flat = info["bounds"], info["fed"], info["flat"]
                    item["history"] = info["kind"]
                else:
                    caches, block, bounds = self._prefill(item.get("sid"), item["ids"])
                    fed = flat = len(item["ids"])
                conf = torch.stack(self._q_log[1:] if self.spec else self._conf_log, 1)   # spec: drafts' q only
            finally:
                self._conf_log = self._q_log = None
            if not bool(self._ok.all()):
                self.stats["nonfinite_rows"] += 1
                self.sessions.pop(item.get("sid"), None)
                self._finish(Row(item=item, plen=len(item["ids"]), last=0), "non-finite logits in prefill")
                continue
            parts.append((caches, fed, block, conf, bounds))
            new_rows.append(Row(item=item, plen=flat, last=flat - 1, started=time.monotonic(),
                                hist=info["segments"] if self.keep_blocks else None))
            if not self.keep_blocks:
                snaps.append((item.get("sid"), item["ids"], caches, bounds))
            elif item.get("sid"):        # as in _admit: the prompt's caches (uncropped), for the next call
                plain_snaps.append((item["sid"], *(info["snap"] or (caches, fed))))
        if not parts:
            return
        running = bool(self.rows)
        caches, masks = [], []
        for j in range(1 + self.depths):
            group = ([(self.caches[j], self.dmasks[j].shape[1])] if running else []) + \
                    [(c[j], length) for c, length, _, _, _ in parts]
            lmax = max(length for _, length in group)
            caches.append(stack_caches(group))
            rows = [torch.nn.functional.pad(self.dmasks[j], (lmax - self.dmasks[j].shape[1], 0))] if running else []
            for _, length, _, _, _ in parts:
                m = torch.zeros((1, lmax), dtype=torch.long, device=self.device)
                m[:, lmax - length:lmax - j] = 1          # depth j: its last j columns read unconfirmed drafts
                rows.append(m)
            masks.append(torch.cat(rows))
        self.caches, self.dmasks, self.mask = caches, masks, masks[0]
        self.block = torch.cat(([self.block] if running else []) + [p[2] for p in parts])
        self.conf = torch.cat(([self.conf] if running else []) + [p[3] for p in parts])
        self.bounds = [torch.cat(([self.bounds[d]] if running else []) + [p[4][d] for p in parts])
                       for d in range(self.depths)]
        if self.row_ok is not None:
            self.row_ok = torch.cat([self.row_ok, torch.ones(len(parts), dtype=torch.bool, device=self.device)])
        self.rows += new_rows
        for sid, ids, c, b in snaps:
            self._snapshot(sid, ids, c, b)
        for sid, c, fed in plain_snaps:
            self.sessions[sid] = Session(None, c, None, _cache_bytes(c), time.monotonic(), fed=fed)
        self._evict(keep={r.item.get("sid") for r in self.rows})
        self.stats["max_rows"] = max(self.stats["max_rows"], len(self.rows))

    def _keep_adaptive(self, index):
        for j, cache in enumerate(self.caches):
            mask = self.dmasks[j][index]
            trim = int((mask.sum(0) > 0).nonzero()[0])
            select_rows(cache, index, trim)
            self.dmasks[j] = mask[:, trim:]
        self.mask = self.dmasks[0]
        self.block, self.conf = self.block[index], self.conf[index]
        self.bounds = [b[index] for b in self.bounds]
        if self.row_ok is not None:
            self.row_ok = self.row_ok[index]

    @torch.no_grad()
    def _step_adaptive(self):
        self.stats["engine_steps"] += 1
        blocks, confs = self.block.tolist(), self.conf.tolist()
        oks = self.row_ok.tolist() if self.row_ok is not None else [True] * len(self.rows)
        keep = []
        for i, row in enumerate(self.rows):
            if not oks[i]:
                self.stats["nonfinite_rows"] += 1
                self.sessions.pop(row.item.get("sid"), None)
                self._finish(row, "non-finite logits in decoding")
                continue
            row.steps += 1
            n = 1
            while n < self.k and confs[i][n] >= self.tau:
                n += 1
            self.stats["accept_hist"][n] += 1
            row.n, done = n, False
            for token in blocks[i][:n]:
                if token == self.eos:
                    done = row.finished = True
                    break
                row.tokens.append(token)
                if len(row.tokens) >= self.max_new_tokens:
                    done = True
                    break
            if done:
                self._finish(row)
            else:
                keep.append(i)
        self._keep(keep)
        if not self.rows:
            return
        bsz, dev, width = len(self.rows), self.device, self.k
        rows = torch.arange(bsz, device=dev)
        n = torch.tensor([r.n for r in self.rows], device=dev)
        base = torch.tensor([r.last + 1 for r in self.rows], device=dev)            # P_i
        self._ok, self._conf_log = None, []
        try:
            cols = torch.arange(width, device=dev)[None]
            self.dmasks[0] = torch.cat([self.dmasks[0], (cols < n[:, None]).long()], 1)
            self.mask = self.dmasks[0]
            self._phase("bookkeeping")
            _ROW_LENGTHS[0] = n
            try:
                hidden = self.backbone.model(input_ids=self.block, attention_mask=self.mask,
                                             position_ids=base[:, None] + cols, cache=self.caches[0],
                                             use_cache=True).last_hidden_state                # s_0 over [P, P+W)
            finally:
                _ROW_LENGTHS[0] = None
            self._phase("backbone")
            slots = [self._choose(self.backbone.lm_head(hidden[rows, n - 1]))]
            self._phase("sample")
            new_bounds = self._draft(hidden, n, base, slots)
            conf = torch.stack(self._conf_log, 1)
            self._phase("draft")
        finally:
            self._conf_log = None
        for r in self.rows:
            r.last += r.n
        self.block, self.conf, self.bounds = torch.stack(slots, 1), conf, new_bounds
        self.row_ok = self._ok
        self._phase("bookkeeping")

    def _draft(self, state, n, base, slots):
        """MTP depths 1..k-1 after a backbone step over [P, P+W) whose first n_i tokens stand: depth d confirms the
        columns of the standing tokens and appends draft d to ``slots`` (slots[0] = the next backbone token, at
        P+n). Returns the new bounds (depth d-1 state at P+n-d)."""
        dev, width = self.device, self.k
        rows = torch.arange(state.shape[0], device=dev)
        new_bounds = []
        for d in range(1, self.depths + 1):
            new_bounds.append(state[rows, n - 1].clone())                     # s_{d-1} at P+n-d (next bound)
            state_in = torch.cat([self.bounds[d - 1][:, None].to(state.dtype), state], 1)   # over [P-d, P+W)
            j = torch.arange(width + d, device=dev)[None]
            drafts = torch.stack(slots[:d], 1)
            is_draft = (j >= n[:, None]) & (j < n[:, None] + d)
            tokens = torch.where(is_draft, drafts.gather(1, (j - n[:, None]).clamp(0, d - 1)),
                                 torch.nn.functional.pad(self.block, (0, d)))     # token at pos+d
            live = torch.cat([self.dmasks[d], (j < (n + d)[:, None]).long()], 1)
            state = self.mtp(state_in, tokens, base[:, None] - d + j, attention_mask=live, cache=self.caches[d])
            slots.append(self._choose(_head(self.mtp, state[rows, n + d - 1])))
            self.dmasks[d] = torch.cat([self.dmasks[d], (j < n[:, None]).long()], 1)   # confirmed columns
        return new_bounds

    # ------------------------------------------------------------------ lossless speculative decoding
    # self.block = [c, d_1..d_{k-1}]: c is final (sampled from the backbone), the drafts are not. A step feeds the
    # whole block (all columns visible, causal), verifies the drafts against the backbone at the same positions,
    # masks the rejected columns out for good (as adaptive fillers), fixes the DeltaNet states to the accepted
    # length n_i, samples the next c at P+n_i-1 and drafts after it with the MTP head exactly as adaptive mode.
    # Tokens are emitted at the start of the next step (accepted drafts, then the new c).
    @torch.no_grad()
    def _step_spec(self):
        self.stats["engine_steps"] += 1
        first = self.block[:, 0].tolist()
        oks = self.row_ok.tolist() if self.row_ok is not None else [True] * len(self.rows)
        keep = []
        for i, row in enumerate(self.rows):
            if not oks[i]:
                self.stats["nonfinite_rows"] += 1
                self.sessions.pop(row.item.get("sid"), None)
                self._finish(row, "non-finite logits in decoding")
                continue
            row.steps += 1                    # tokens of one backbone forward (the prefill for the first step)
            done = False
            for token in row.verified + [first[i]]:
                if token == self.eos:
                    done = row.finished = True
                    break
                row.tokens.append(token)
                if len(row.tokens) >= self.max_new_tokens:
                    done = True
                    break
            row.verified = []
            if done and self.keep_blocks and row.finished:
                self._close_turn(i, row)
            if done:
                self._finish(row)
            else:
                keep.append(i)
        self._keep(keep)
        if not self.rows:
            return
        bsz, dev, width = len(self.rows), self.device, self.k
        rows = torch.arange(bsz, device=dev)
        cols = torch.arange(width, device=dev)[None]
        base = torch.tensor([r.last + 1 for r in self.rows], device=dev)            # P_i
        self.dmasks[0] = torch.cat([self.dmasks[0], torch.ones((bsz, width), dtype=self.dmasks[0].dtype,
                                                               device=dev)], 1)
        records = []
        self._phase("bookkeeping")
        _DEFER[0] = records
        try:
            hidden = self.backbone.model(input_ids=self.block, attention_mask=self.dmasks[0],
                                         position_ids=base[:, None] + cols, cache=self.caches[0],
                                         use_cache=True).last_hidden_state                    # s_0 over [P, P+W)
        finally:
            _DEFER[0] = None
        self._phase("backbone")
        logits = self.backbone.lm_head(hidden).float()               # [B, W, V]; column j predicts P+j+1
        finite = torch.isfinite(logits).all(-1).all(-1)
        logits = torch.where(finite[:, None, None], logits, torch.zeros_like(logits))
        if self.temperature <= 0:
            target = logits.argmax(-1)
            n = (self.block[:, 1:] == target[:, :-1]).long().cumprod(1).sum(1) + 1
            c = target[rows, n - 1]
        else:
            p = filtered_probs(logits, self.temperature, self.top_k, self.top_p)
            n, c = speculative_accept(p, self.conf, self.block[:, 1:], self.generator)
            del p
        self._phase("verify")
        _apply_deferred(records, n)
        del records
        self._phase("apply_states")
        self.dmasks[0][:, -width:] = (cols < n[:, None]).long()
        self.mask = self.dmasks[0]
        self._ok, self._q_log = finite, []
        try:
            slots = [c]
            new_bounds = self._draft(hidden, n, base, slots)
            q = torch.stack(self._q_log, 1)
        finally:
            self._q_log = None
        self._phase("draft")
        blocks, accepted = self.block.tolist(), n.tolist()
        for i, r in enumerate(self.rows):
            r.verified = blocks[i][1:accepted[i]]
            r.last += accepted[i]
            r.n = accepted[i]
            self.stats["accept_hist"][accepted[i]] += 1
        self.block, self.conf, self.bounds = torch.stack(slots, 1), q, new_bounds
        self.row_ok = self._ok
        self._phase("bookkeeping")

    # ------------------------------------------------------------------ scheduler
    def submit(self, item):
        """item: {"ids": [...], "sid": str|None}; on_done(row, error) is called from the engine thread."""
        self.inbox.put(item)

    def release(self, sid):
        self.inbox.put({"release": sid})

    def _fits(self, admit, nxt):
        rows = len(self.rows) + len(admit) + 1
        if rows > self.max_batch:
            return False
        if not self.rows and not admit:
            return True
        lmax = max([self.mask.shape[1] if self.rows else 0] + [len(i["ids"]) for i in admit] + [len(nxt["ids"])])
        return rows * lmax <= self.token_budget

    def _requeue_all(self, pending):
        """Drop the running batch and restart its requests from scratch (the client only sees latency)."""
        for row in reversed(self.rows):
            pending.appendleft(row.item)
        self.rows, self.caches, self.mask, self.block, self.row_ok = [], None, None, None, None

    def run_between_steps(self, fn):
        """Run fn() on the engine thread between two engine steps (e.g. swap LoRA weights in place, async GRPO);
        returns fn's exception or None once it has run. Rows in flight continue with the changed weights."""
        done, box = threading.Event(), {}
        self.inbox.put({"call": fn, "done": done, "box": box})
        done.wait()
        return box.get("error")

    def _take(self, item, pending):
        if "release" in item:
            self.sessions.pop(item["release"], None)
            self.histories.pop(item["release"], None)
        elif "call" in item:
            try:
                item["call"]()
            except Exception as error:      # never kill the engine thread
                item["box"]["error"] = error
            item["done"].set()
        else:
            pending.append(item)

    def loop(self):
        pending = deque()
        hold = False                      # after an OOM: admit nothing new until the batch shrinks
        while True:
            try:
                if not self.rows and not pending:
                    self._take(self.inbox.get(), pending)
                while True:
                    self._take(self.inbox.get_nowait(), pending)
            except queue.Empty:
                pass
            admit = []
            if not hold or not self.rows:
                while pending and self._fits(admit, pending[0]):
                    admit.append(pending.popleft())
            hold = hold and bool(self.rows)
            try:
                if admit:
                    self._admit(admit)
                if self.rows:
                    before = len(self.rows)
                    self._step()
                    if len(self.rows) < before:
                        hold = False
            except torch.OutOfMemoryError:
                self.stats["oom_recoveries"] += 1
                admitted = {id(r.item) for r in self.rows}
                lonely = not self.rows or len(self.rows) == 1
                for item in reversed([i for i in admit if id(i) not in admitted]):
                    pending.appendleft(item)
                self._requeue_all(pending)
                self.sessions.clear()
                torch.cuda.empty_cache()
                self.token_budget = max(200_000, int(self.token_budget * 0.8))
                hold = True
                if lonely and pending and pending[0].get("_oom"):
                    item = pending.popleft()
                    self._finish(Row(item=item, plen=len(item["ids"]), last=0), "OutOfMemoryError on a single request")
                elif pending:
                    pending[0]["_oom"] = True
            except Exception as error:  # report instead of hanging the requests
                message = f"{type(error).__name__}: {error}"
                for item in admit:
                    if not any(r.item is item for r in self.rows):
                        self._finish(Row(item=item, plen=len(item["ids"]), last=0), message)
                for row in self.rows:
                    self._finish(row, message)
                self.rows, self.caches, self.mask, self.block, self.row_ok = [], None, None, None, None
                try:
                    torch.cuda.empty_cache()
                except Exception as sticky:              # the CUDA context is gone (e.g. device-side assert)
                    self.fatal = f"{message} / {type(sticky).__name__}"
                if isinstance(error, getattr(torch, "AcceleratorError", ())) or self.fatal:
                    self.fatal = self.fatal or message
                    for item in pending:
                        self._finish(Row(item=item, plen=len(item["ids"]), last=0), "server fatal: " + message)
                    pending.clear()
                    while True:                          # refuse everything from now on
                        item = self.inbox.get()
                        if "call" in item:
                            item["box"]["error"] = RuntimeError("engine fatal: " + self.fatal)
                            item["done"].set()
                        elif "release" not in item:
                            self._finish(Row(item=item, plen=len(item["ids"]), last=0), "server fatal: " + self.fatal)
