"""Confidence-gated adaptive block size for MTP-chain decoding (uncompressed, no verification).

Every step drafts up to `kmax` tokens: slot 0 from the backbone (always accepted) and slots 1..kmax-1 from the
chained pretrained MTP head. Slot d is accepted only if slots 1..d-1 were accepted and its greedy probability is at
least `tau`. The n accepted tokens are fed back as n ordinary positions, so attention over the generated text stays
token-level; n varies per row and per step (tau = 0 -> fixed K = kmax, tau > 1 -> plain AR).

State per row (the snapshot layout of neural/serving.py's prefix cache): backbone cache over the fed positions
[0, P); MTP depth-d cache over [0, P-d) -- positions whose input token would be an unconfirmed draft are never
cached -- plus, for each depth d, the depth d-1 state at position P-d. A step is a batched continuation of the rows
that accepted the same n (rows grouped by n, caches left-padded and stacked, then split back).
"""
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache
from transformers.cache_utils import LinearAttentionCacheLayerMixin

from .mtp import _head
from .serving import stack_caches          # importing serving also installs its numerical/speed patches


def _greedy(logits):
    probs = logits.float().softmax(-1)
    conf, token = probs.max(-1)
    return token, conf


def _row_cache(cache, i, pad, crop=0):
    """Batch row i of a stacked cache as a batch-1 cache: drop its left padding and the last `crop` KV columns."""
    import copy
    out = copy.copy(cache)
    out.layers = []
    for layer in cache.layers:
        new = copy.copy(layer)
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            new.conv_states = {s: (t[i:i + 1].clone() if t is not None else None) for s, t in layer.conv_states.items()}
            new.recurrent_states = {s: (t[i:i + 1].clone() if t is not None else None)
                                    for s, t in layer.recurrent_states.items()}
            for attr in ("is_conv_states_initialized", "is_recurrent_states_initialized", "has_previous_state",
                         "conv_kernel_size"):
                setattr(new, attr, dict(getattr(layer, attr)))
        else:
            end = layer.keys.shape[2] - crop
            new.keys = layer.keys[i:i + 1, :, pad:end].clone()
            new.values = layer.values[i:i + 1, :, pad:end].clone()
        out.layers.append(new)
    return out


@dataclass
class Row:
    index: int
    ids: list                      # prompt + fed (accepted) tokens
    caches: list = None
    bounds: list = None
    block: list = None             # drafted tokens for the next step, slot 0..kmax-1
    confs: list = None
    out: list = field(default_factory=list)
    steps: int = 0
    accepted: list = field(default_factory=list)
    done: bool = False


class AdaptiveMTPDecoder:
    def __init__(self, backbone, mtp, kmax, eos_id, device="cuda"):
        self.backbone, self.mtp, self.kmax, self.eos, self.device = backbone, mtp, kmax, eos_id, device
        self.depths = kmax - 1

    def _new_caches(self):
        return [DynamicCache(config=self.backbone.config)] + \
               [DynamicCache(config=self.mtp.config) for _ in range(self.depths)]

    @torch.no_grad()
    def prefill(self, row):
        dev, depths = self.device, self.depths
        caches = self._new_caches()
        t = torch.tensor([row.ids], device=dev)
        length = t.shape[1]
        pos = torch.arange(length, device=dev)[None]
        state = self.backbone.model(input_ids=t, position_ids=pos, cache=caches[0], use_cache=True).last_hidden_state
        tok, conf = _greedy(self.backbone.lm_head(state[:, -1]))
        slots, confs, bounds = [tok], [conf], []
        for d in range(1, depths + 1):
            bounds.append(state[:, length - d].clone())                 # s_{d-1} at P-d
            tokens = torch.cat([t[:, d:], torch.stack(slots[:d], 1).to(t.device)], 1)
            state = self.mtp(state, tokens, pos, cache=caches[d])
            tok, conf = _greedy(_head(self.mtp, state[:, -1]))
            slots.append(tok)
            confs.append(conf)
        for d in range(1, depths + 1):                                  # drop draft-input positions
            for layer in caches[d].layers:
                if not isinstance(layer, LinearAttentionCacheLayerMixin):
                    layer.keys, layer.values = layer.keys[:, :, :length - d], layer.values[:, :, :length - d]
        row.caches, row.bounds = caches, bounds
        row.block = [int(s) for s in torch.cat(slots).tolist()]
        row.confs = [float(c) for c in torch.cat(confs).tolist()]

    @torch.no_grad()
    def continue_group(self, rows, n):
        """Feed n accepted tokens to every row of the group (same n) and draft the next block."""
        dev, depths = self.device, self.depths
        lengths = [len(r.ids) - n for r in rows]                        # P_i: positions fed before this step
        lmax = max(lengths)
        pads = [lmax - p for p in lengths]
        x = torch.tensor([r.ids[-n:] for r in rows], device=dev)          # [G, n]
        mask = torch.zeros((len(rows), lmax + n), dtype=torch.long, device=dev)
        for i, pad in enumerate(pads):
            mask[i, pad:] = 1
        base = torch.tensor(lengths, device=dev)[:, None]
        caches = [stack_caches([(r.caches[0], p) for r, p in zip(rows, lengths)])]
        caches += [stack_caches([(r.caches[d], p - d) for r, p in zip(rows, lengths)]) for d in range(1, depths + 1)]
        positions = base + torch.arange(n, device=dev)[None]
        state = self.backbone.model(input_ids=x, attention_mask=mask, position_ids=positions, cache=caches[0],
                                    use_cache=True).last_hidden_state   # s_0 over [P, P+n)
        tok, conf = _greedy(self.backbone.lm_head(state[:, -1]))
        slots, confs, new_bounds = [tok], [conf], []
        for d in range(1, depths + 1):
            new_bounds.append(state[:, n - 1].clone())                  # s_{d-1} at P'-d (next step's bound)
            bound = torch.stack([r.bounds[d - 1][0] for r in rows]).to(state.device)   # s_{d-1} at P-d
            state_in = torch.cat([bound[:, None], state], 1)            # s_{d-1} over [P-d, P+n)
            tokens = torch.cat([x, torch.stack(slots[:d], 1).to(x.device)], 1)  # token at pos+d, pos in [P-d, P+n)
            pos_d = base - d + torch.arange(n + d, device=dev)[None]
            state = self.mtp(state_in, tokens, pos_d, attention_mask=mask, cache=caches[d])
            tok, conf = _greedy(_head(self.mtp, state[:, -1]))
            slots.append(tok)
            confs.append(conf)
        block = torch.stack(slots, 1).tolist()
        conf_rows = torch.stack(confs, 1).tolist()
        for i, r in enumerate(rows):
            r.caches = [_row_cache(caches[0], i, pads[i])] + \
                       [_row_cache(caches[d], i, pads[i], crop=d) for d in range(1, depths + 1)]
            r.bounds = [b[i:i + 1] for b in new_bounds]
            r.block, r.confs = block[i], conf_rows[i]

    def generate(self, prompts, tau, max_tokens):
        rows = [Row(index=i, ids=list(p)) for i, p in enumerate(prompts)]
        for r in rows:
            self.prefill(r)
        active = rows
        while active:
            groups = {}
            for r in active:
                n = 1
                while n < self.kmax and r.confs[n] >= tau:
                    n += 1
                take = r.block[:n]
                r.steps += 1
                if self.eos in take:
                    r.out.extend(take[:take.index(self.eos)])
                    r.accepted.append(take.index(self.eos) + 1)
                    r.done = True
                    continue
                r.out.extend(take)
                r.accepted.append(n)
                r.ids.extend(take)
                if len(r.out) >= max_tokens:
                    r.out = r.out[:max_tokens]
                    r.done = True
                    continue
                groups.setdefault(n, []).append(r)
            for n, group in groups.items():
                self.continue_group(group, n)
            active = [r for r in active if not r.done]
        return [r.out for r in rows], [r.steps for r in rows], [r.accepted for r in rows]
