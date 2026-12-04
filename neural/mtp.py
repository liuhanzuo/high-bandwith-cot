"""Pretrained multi-token-prediction (MTP) head of Qwen3.5-family checkpoints (e.g. Qwen3.8-27B).

Architecture (weights ``mtp.*`` in the checkpoint, one layer):

    x_t   = fc( concat[ norm_e(embed(token_{t+1})), norm_h(h_t) ] )      # 2H -> H
    x_t   = DecoderLayer_full_attention(x_t)   (causal over the MTP sequence, own KV cache)
    out_t = norm(x_t);  logits = lm_head(out_t)  -> predicts token_{t+2}

``h_t`` is the backbone's final (post-norm) hidden state at position t, i.e. the state whose
lm_head logits predict token_{t+1}. Embedding table and lm_head are shared with the backbone.

The concat order and the use of the post-norm hidden state follow vLLM's Qwen3-Next MTP; both
are verified empirically by the draft acceptance rate on the base model's own greedy outputs
(``scripts/mtp_eval.py``).
"""
import copy
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm


class FeatureCapture:
    """Keep the outputs of selected backbone decoder layers (EAGLE-3 style multi-layer drafting).

    Forward hooks on ``backbone.model.layers[i]`` store layer ``i``'s output; ``take()`` returns them in the order
    given. The engine/training loops call the backbone right before the head, so the stored tensors match the
    positions the head is called on; ``clear()`` before a forward that should not be captured."""

    def __init__(self, backbone, layers):
        self.layers = [int(i) for i in layers]
        self.out = {}
        self.handles = [backbone.model.layers[i].register_forward_hook(self._make(i)) for i in self.layers]

    def _make(self, index):
        def hook(module, args, output):
            self.out[index] = output[0] if isinstance(output, (tuple, list)) else output
        return hook

    def take(self):
        if not all(i in self.out for i in self.layers):
            return None
        return [self.out[i] for i in self.layers]

    def clear(self):
        self.out.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class MTPHead(nn.Module):
    def __init__(self, text_config, embed_tokens: nn.Embedding, lm_head: nn.Linear, rotary_emb: nn.Module,
                 num_layers: int = 1, feature_layers=None):
        super().__init__()
        config = copy.deepcopy(text_config)
        config.num_hidden_layers = num_layers
        config.layer_types = ["full_attention"] * num_layers
        config._attn_implementation = "sdpa"
        self.config = config
        hidden = config.hidden_size
        # EAGLE-3 style input: the final hidden state plus the outputs of these frozen backbone layers (same
        # positions). Every chain depth reads the same features at position t, exactly like its final hidden state.
        self.feature_layers = [int(i) for i in feature_layers] if feature_layers else []
        self.capture = None
        self.feature_norms = nn.ModuleList(Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
                                           for _ in self.feature_layers)
        # Shared backbone modules are kept out of this module's parameters/state_dict.
        object.__setattr__(self, "embed_tokens", embed_tokens)
        object.__setattr__(self, "lm_head", lm_head)
        object.__setattr__(self, "rotary_emb", rotary_emb)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
        self.fc = nn.Linear((2 + len(self.feature_layers)) * hidden, hidden, bias=False)
        self.layer = Qwen3_5DecoderLayer(config, 0)
        # Optional deeper head: extra decoder layers after the pretrained one. Their output projections start at
        # zero, so a deeper head is exactly the pretrained 1-layer head at initialisation.
        self.extra = nn.ModuleList(Qwen3_5DecoderLayer(config, i) for i in range(1, num_layers))
        for layer in self.extra:
            nn.init.zeros_(layer.self_attn.o_proj.weight)
            nn.init.zeros_(layer.mlp.down_proj.weight)
        self.norm = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)

    @classmethod
    def from_checkpoint(cls, path, backbone, device="cuda", dtype=torch.bfloat16, num_layers=1, weights=None,
                        feature_layers=None):
        """Pretrained MTP head from the model checkpoint; `weights` = a trained head saved by scripts/mtp_train.py
        (its num_layers is taken from the file)."""
        if weights is not None:
            saved = torch.load(weights, map_location="cpu")
            head = cls(backbone.config, backbone.get_input_embeddings(), backbone.get_output_embeddings(),
                       backbone.model.rotary_emb, num_layers=saved["num_layers"],
                       feature_layers=saved.get("feature_layers"))
            head.load_state_dict(saved["state"], strict=True)
            if head.feature_layers:
                head.attach(FeatureCapture(backbone, head.feature_layers))
            return head.to(device=device, dtype=dtype)
        head = cls(backbone.config, backbone.get_input_embeddings(), backbone.get_output_embeddings(),
                   backbone.model.rotary_emb, num_layers=num_layers, feature_layers=feature_layers)
        index = json.loads((Path(path) / "model.safetensors.index.json").read_text())["weight_map"]
        rename = {"mtp.fc.": "fc.", "mtp.layers.0.": "layer.", "mtp.norm.": "norm.",
                  "mtp.pre_fc_norm_embedding.": "pre_fc_norm_embedding.",
                  "mtp.pre_fc_norm_hidden.": "pre_fc_norm_hidden."}
        state = {}
        by_file = {}
        for key, file in index.items():
            if key.startswith("mtp."):
                by_file.setdefault(file, []).append(key)
        for file, keys in by_file.items():
            with safe_open(str(Path(path) / file), "pt") as handle:
                for key in keys:
                    new = next(new + key[len(old):] for old, new in rename.items() if key.startswith(old))
                    state[new] = handle.get_tensor(key)
        if head.feature_layers:            # extra fc input columns for the layer features start at zero, so the
            extra = head.fc.weight.shape[1] - state["fc.weight"].shape[1]   # head equals the pretrained one at init
            state["fc.weight"] = torch.cat([state["fc.weight"],
                                            state["fc.weight"].new_zeros(state["fc.weight"].shape[0], extra)], 1)
        result = head.load_state_dict(state, strict=False)
        assert not result.unexpected_keys and all(k.startswith(("extra.", "feature_norms."))
                                                  for k in result.missing_keys), result
        return head.to(device=device, dtype=dtype)

    def attach(self, capture):
        """Read multi-layer features from this FeatureCapture on every forward (None: only the final state)."""
        self.capture = capture
        return self

    def forward(self, hidden, next_tokens, position_ids, attention_mask=None, cache=None, order="embed_first",
                features=None):
        """hidden [B,T,H] (backbone post-norm), next_tokens [B,T] (token_{t+1}), position_ids [B,T].

        features: optional list of [B,T,H] backbone layer outputs (else taken from self.capture, if attached).
        Returns the MTP output state [B,T,H] (post norm); ``self.lm_head`` of it predicts token_{t+2}.
        """
        dtype = self.fc.weight.dtype  # float32 when the head is trained, bf16 when frozen
        device = self.fc.weight.device  # shared embedding / lm_head / rotary may live on other GPUs (split model)
        embeds = self.embed_tokens(next_tokens.to(self.embed_tokens.weight.device))
        embeds = self.pre_fc_norm_embedding(embeds.to(device=device, dtype=dtype))
        states = self.pre_fc_norm_hidden(hidden.to(device=device, dtype=dtype))
        if features is None and self.capture is not None:
            features = self.capture.take()
        if self.feature_layers:
            assert features is not None and len(features) == len(self.feature_layers), \
                "head was built with feature layers: pass their outputs (or attach a FeatureCapture)"
            features = [norm(f.to(device=device, dtype=dtype)) for norm, f in zip(self.feature_norms, features)]
        else:
            features = []
        pair = [embeds, states] + features if order == "embed_first" else [states, embeds] + features
        x = self.fc(torch.cat(pair, dim=-1))
        position_ids = position_ids.to(device)
        attention_mask = attention_mask.to(device) if attention_mask is not None else None
        position_embeddings = tuple(t.to(device) for t in self.rotary_emb(x, position_ids))
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=attention_mask,
                                  cache=cache, position_ids=position_ids)
        x = self.layer(x, position_embeddings=position_embeddings, attention_mask=mask,
                       position_ids=position_ids, cache=cache)
        for layer in self.extra:
            x = layer(x, position_embeddings=position_embeddings, attention_mask=mask, position_ids=position_ids,
                      cache=cache)
        return self.norm(x)

    def logits(self, hidden, next_tokens, position_ids, attention_mask=None, cache=None, order="embed_first"):
        out = self.forward(hidden, next_tokens, position_ids, attention_mask, cache, order)
        return self.lm_head(out.to(self.lm_head.weight.dtype)).float()


@torch.no_grad()
def draft_acceptance(backbone, mtp, sequences, prompt_lengths, pad_id, order="embed_first"):
    """Teacher-forced 1-token MTP draft acceptance on fixed (greedy) completions.

    sequences: list of token lists (prompt + completion + EOS). For every completion position t
    (backbone at t predicts token t+1 which is a completion token), the MTP draft for token t+2 is
    accepted if its argmax equals the actual token t+2. Also reports the backbone's own greedy
    agreement (should be ~1.0 when ``sequences`` are its greedy outputs).
    """
    device = next(mtp.parameters()).device
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(sequences):
        ids[i, :len(s)] = torch.tensor(s, device=device)
        mask[i, :len(s)] = 1
    positions = torch.arange(width, device=device).unsqueeze(0).expand(len(sequences), -1)
    hidden = backbone.model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
    main_pred = backbone.lm_head(hidden).argmax(-1)                     # predicts t+1
    next_tokens = torch.roll(ids, shifts=-1, dims=1)                      # token t+1 at index t
    mtp_pred = mtp.logits(hidden, next_tokens, positions, mask, order=order).argmax(-1)   # predicts t+2
    target2 = torch.roll(ids, shifts=-2, dims=1)
    main_hits = main_total = draft_hits = draft_total = 0
    per_seq = []
    for i, (s, length) in enumerate(zip(sequences, prompt_lengths)):
        n = len(s)
        t1 = torch.arange(length - 1, n - 1, device=device)              # main predicts s[length..n-1]
        main_hits += int((main_pred[i, t1] == ids[i, t1 + 1]).sum()); main_total += len(t1)
        t2 = torch.arange(length - 1, n - 2, device=device)              # drafts for s[length+1..n-1]
        hits = (mtp_pred[i, t2] == target2[i, t2])
        draft_hits += int(hits.sum()); draft_total += len(t2)
        per_seq.append(hits.tolist())
    return {"main_greedy_agreement": main_hits / max(1, main_total),
            "draft_acceptance": draft_hits / max(1, draft_total),
            "positions": draft_total, "flags": per_seq}


def speculative_steps(flags, completion_length):
    """Exact target-model forward count of greedy 1-draft speculative decoding (MTP drafter).

    flags[j] is whether the MTP draft made at completion offset j (backbone position L-1+j, which
    predicts completion token j via lm_head and token j+1 via MTP) is correct. Each target forward
    advances by 2 tokens on acceptance and 1 on rejection; the prefill is not counted (same as AR).
    ``completion_length`` counts EOS, matching the AR step count (tokens + 1).
    """
    position, steps = 0, 0
    while position < completion_length:
        steps += 1
        accepted = position < len(flags) and flags[position]
        position += 2 if accepted else 1
    return steps


@torch.no_grad()
def mtp_pair_generate(backbone, mtp, prompt_ids_list, eos_id, pad_id, max_tokens, device):
    """Training-free K=2 decoding without verification: each step emits the backbone token a and
    the MTP token b, then feeds BOTH tokens (two positions) to the backbone. No compression, no
    verification. Returns (completion tokens, backbone forward steps after prefill)."""
    from transformers import DynamicCache

    bsz = len(prompt_ids_list)
    lmax = max(len(p) for p in prompt_ids_list)
    ids = torch.full((bsz, lmax), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, lmax), dtype=torch.long, device=device)
    for i, p in enumerate(prompt_ids_list):
        ids[i, lmax - len(p):] = torch.tensor(p, device=device)
        mask[i, lmax - len(p):] = 1
    positions = (mask.cumsum(1) - 1).clamp(min=0)
    cache = DynamicCache(config=backbone.config)
    mtp_cache = DynamicCache(config=mtp.config)
    hidden = backbone.model(input_ids=ids, attention_mask=mask, position_ids=positions, cache=cache,
                            use_cache=True).last_hidden_state
    a = backbone.lm_head(hidden[:, -1]).argmax(-1)
    next_tokens = torch.cat([ids[:, 1:], a[:, None]], dim=1)
    mtp_out = mtp(hidden, next_tokens, positions, attention_mask=mask, cache=mtp_cache)
    b = mtp.lm_head(mtp_out[:, -1]).argmax(-1)
    last_position = positions[:, -1]
    tokens = [[] for _ in range(bsz)]
    done = [False] * bsz
    steps = [0] * bsz
    for _ in range(max_tokens // 2 + 2):
        pair = torch.stack([a, b], dim=1)
        rows = pair.tolist()
        for i in range(bsz):
            if done[i]:
                continue
            for token in rows[i]:
                if token == eos_id:
                    done[i] = True
                    break
                tokens[i].append(token)
                if len(tokens[i]) >= max_tokens:
                    done[i] = True
                    break
        if all(done):
            break
        for i in range(bsz):
            if not done[i]:
                steps[i] += 1
        mask = torch.cat([mask, torch.ones((bsz, 2), dtype=torch.long, device=device)], dim=1)
        pair_positions = last_position[:, None] + torch.arange(1, 3, device=device)[None, :]
        hidden = backbone.model(input_ids=pair, attention_mask=mask, position_ids=pair_positions, cache=cache,
                                use_cache=True).last_hidden_state                     # h_a, h_b
        a_next = backbone.lm_head(hidden[:, -1]).argmax(-1)
        mtp_out = mtp(hidden, torch.stack([b, a_next], dim=1), pair_positions, attention_mask=mask, cache=mtp_cache)
        b = mtp.lm_head(mtp_out[:, -1]).argmax(-1)
        a = a_next
        last_position = pair_positions[:, -1]
    return tokens, steps


class MTPBlockWriter(nn.Module):
    """K-slot block writer: slot 0 = backbone lm_head(h); slot d (d>=1) = the pretrained MTP head
    chained d times (depth d reads the depth d-1 output state and the slot d-1 token), as in
    multi-draft MTP speculative decoding. All slots come from ONE backbone forward and the reader
    compresses the K tokens into ONE input position. Each chain depth has its own causal lane.
    """

    kind = "mtp"
    serial = False

    def __init__(self, mtp: MTPHead, slots: int = 2):
        super().__init__()
        if slots < 2:
            raise ValueError("the MTP writer needs at least two slots")
        self.mtp = mtp
        self.slots = slots

    def calibrate(self, *args, **kwargs):
        return None


def _choose(logits, temperature, generator, top_k=0, top_p=1.0):
    from .text_blocks import _choose as choose
    return choose(logits, temperature, generator, top_k, top_p)


def _head(mtp, state):
    return mtp.lm_head(state.to(device=mtp.lm_head.weight.device, dtype=mtp.lm_head.weight.dtype)).float()


def mtp_block_logits(backbone, reader, writer, batch, k=2):
    """Teacher-forced slot logits [B, M, K, V] for compressed K-token blocks with chained MTP slots.

    Every depth runs causally over the whole backbone sequence. At prompt position t, depth d reads
    (state_{d-1,t}, token_{t+d}) and predicts token_{t+d+1} -- exactly the pretraining pattern
    (state_0 = backbone hidden). At block query position q_j, depth d reads the slot d-1 target.
    """
    from .text_blocks import teacher_forced_full

    if k != writer.slots:
        raise ValueError("block width does not match the MTP writer")
    hidden, positions, mask, query_index, valid = teacher_forced_full(backbone, reader, batch, k)
    bsz, total, size = hidden.shape
    gather = lambda states: torch.gather(states, 1, query_index.unsqueeze(-1).expand(-1, -1, size))
    logits = [backbone.lm_head(gather(hidden)).float()]
    # Flat token stream per row: prompt tokens followed by every block token (teacher forcing).
    streams = []
    for i in range(bsz):
        length = int(batch.prompt_lengths[i])
        count = int(batch.block_counts[i])
        streams.append(torch.cat([batch.prompt_ids[i, :length], batch.blocks[i, :count].reshape(-1)]))
    state = hidden
    for depth in range(1, k):
        tokens = torch.zeros_like(mask)
        for i in range(bsz):
            length = int(batch.prompt_lengths[i])
            count = int(batch.block_counts[i])
            stream = streams[i]
            # prompt positions t = 0..length-1 read token_{t+depth}
            take = min(length, stream.numel() - depth)
            tokens[i, :take] = stream[depth:depth + take]
            # block query positions read slot depth-1 of their own block
            tokens[i, query_index[i, :count]] = batch.blocks[i, :count, depth - 1]
        state = writer.mtp(state, tokens, positions, attention_mask=mask)
        logits.append(_head(writer.mtp, gather(state)))
    return torch.stack(logits, dim=2)


def _left_pad(prompt_ids_list, pad_id, device):
    bsz = len(prompt_ids_list)
    lmax = max(len(p) for p in prompt_ids_list)
    ids = torch.full((bsz, lmax), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, lmax), dtype=torch.long, device=device)
    for i, p in enumerate(prompt_ids_list):
        ids[i, lmax - len(p):] = torch.tensor(p, device=device)
        mask[i, lmax - len(p):] = 1
    return ids, mask


def _prefill_chain(backbone, mtp, ids, mask, positions, depths, temperature, generator, caches, top_k=0, top_p=1.0):
    """Backbone + chained-MTP prefill over the prompt. Returns (hidden, first block tokens [B, depths+1])."""
    hidden = backbone.model(input_ids=ids, attention_mask=mask, position_ids=positions, cache=caches[0],
                            use_cache=True).last_hidden_state
    slots = [_choose(backbone.lm_head(hidden[:, -1]).float(), temperature, generator, top_k, top_p)]
    state = hidden
    for depth in range(1, depths + 1):
        # prompt position t reads token_{t+depth}; the last `depth` of those are freshly chosen slots
        tokens = torch.cat([ids[:, depth:]] + [s[:, None] for s in slots[:depth]], dim=1)[:, :ids.shape[1]]
        state = mtp(state, tokens, positions, attention_mask=mask, cache=caches[depth])
        slots.append(_choose(_head(mtp, state[:, -1]), temperature, generator, top_k, top_p))
    return hidden, torch.stack(slots, dim=1)


@torch.no_grad()
def mtp_block_generate(backbone, writer, reader, prompt_ids_list, k, eos_id, pad_id, max_tokens, device,
                       temperature=0.0, generator=None, top_k=0, top_p=1.0):
    """Compressed K-token block decoding with chained MTP slots. Same return signature as
    ``text_blocks.block_generate``: (tokens, forward_steps, raw_blocks, finished)."""
    from transformers import DynamicCache

    mtp = writer.mtp
    ids, mask = _left_pad(prompt_ids_list, pad_id, device)
    bsz = ids.shape[0]
    lengths = mask.sum(1)
    positions = (mask.cumsum(1) - 1).clamp(min=0)
    caches = [DynamicCache(config=backbone.config)] + [DynamicCache(config=mtp.config) for _ in range(k - 1)]
    hidden, block = _prefill_chain(backbone, mtp, ids, mask, positions, k - 1, temperature, generator, caches,
                                   top_k, top_p)
    tokens = [[] for _ in range(bsz)]
    blocks = [[] for _ in range(bsz)]
    done = [False] * bsz
    finished = [False] * bsz
    steps = [0] * bsz
    for step in range(1, -(-max_tokens // k) + 2):
        rows = block.tolist()
        for i in range(bsz):
            if done[i]:
                continue
            steps[i] += 1
            blocks[i].append(rows[i])
            if eos_id in rows[i]:
                tokens[i].extend(rows[i][:rows[i].index(eos_id)])
                done[i] = finished[i] = True
            else:
                tokens[i].extend(rows[i])
                if len(tokens[i]) >= max_tokens:
                    done[i] = True
        if all(done):
            break
        macro = reader(block).to(hidden.dtype).unsqueeze(1)
        mask = torch.cat([mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1)
        position = (lengths - 1 + k * step).unsqueeze(1)
        hidden = backbone.model(inputs_embeds=macro, position_ids=position, attention_mask=mask,
                                cache=caches[0], use_cache=True).last_hidden_state
        slots = [_choose(backbone.lm_head(hidden[:, -1]).float(), temperature, generator, top_k, top_p)]
        state = hidden
        for depth in range(1, k):
            state = mtp(state, slots[-1][:, None], position, attention_mask=mask, cache=caches[depth])
            slots.append(_choose(_head(mtp, state[:, -1]), temperature, generator, top_k, top_p))
        block = torch.stack(slots, dim=1)
    return tokens, steps, blocks, finished


@torch.no_grad()
def chain_acceptance(backbone, mtp, sequences, prompt_lengths, pad_id, depths=3):
    """Teacher-forced chained-MTP draft correctness on fixed (greedy) completions.

    Returns per sequence a list (over completion offsets j) of tuples of booleans: element d-1 says
    whether the depth-d draft made at backbone position L-1+j (predicting completion token j+d) is
    correct. Depth d at position t reads (state_{d-1,t}, token_{t+d})."""
    device = next(mtp.parameters()).device
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(sequences):
        ids[i, :len(s)] = torch.tensor(s, device=device)
        mask[i, :len(s)] = 1
    positions = torch.arange(width, device=device).unsqueeze(0).expand(len(sequences), -1)
    state = backbone.model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
    correct = []
    for depth in range(1, depths + 1):
        tokens = torch.roll(ids, shifts=-depth, dims=1)
        state = mtp(state, tokens, positions, attention_mask=mask)
        pred = _head(mtp, state).argmax(-1)
        correct.append(pred == torch.roll(ids, shifts=-(depth + 1), dims=1))
    out = []
    for i, (s, length) in enumerate(zip(sequences, prompt_lengths)):
        n = len(s)
        flags = []
        for j in range(n - length):
            t = length - 1 + j
            flags.append(tuple(bool(correct[d - 1][i, t]) if t + d + 1 < n else False for d in range(1, depths + 1)))
        out.append(flags)
    return out


def speculative_steps_chain(flags, completion_length, drafts):
    """Target forwards of greedy chained-MTP speculative decoding with ``drafts`` draft tokens."""
    position, steps = 0, 0
    while position < completion_length:
        steps += 1
        accepted = 0
        if position < len(flags):
            for d in range(drafts):
                if flags[position][d]:
                    accepted += 1
                else:
                    break
        position += 1 + accepted
    return steps


@torch.no_grad()
def mtp_chain_generate(backbone, mtp, prompt_ids_list, k, eos_id, pad_id, max_tokens, device,
                       temperature=0.0, generator=None, top_k=0, top_p=1.0):
    """Training-free K-token decoding without verification and WITHOUT compression: each step emits
    the backbone token and k-1 chained MTP tokens, then feeds all k tokens (k positions) back."""
    from transformers import DynamicCache

    ids, mask = _left_pad(prompt_ids_list, pad_id, device)
    bsz = ids.shape[0]
    positions = (mask.cumsum(1) - 1).clamp(min=0)
    caches = [DynamicCache(config=backbone.config)] + [DynamicCache(config=mtp.config) for _ in range(k - 1)]
    _, block = _prefill_chain(backbone, mtp, ids, mask, positions, k - 1, temperature, generator, caches, top_k, top_p)
    last = positions[:, -1]
    tokens = [[] for _ in range(bsz)]
    done = [False] * bsz
    steps = [0] * bsz
    for _ in range(max_tokens // k + 2):
        rows = block.tolist()
        for i in range(bsz):
            if done[i]:
                continue
            for token in rows[i]:
                if token == eos_id:
                    done[i] = True
                    break
                tokens[i].append(token)
                if len(tokens[i]) >= max_tokens:
                    done[i] = True
                    break
        if all(done):
            break
        for i in range(bsz):
            if not done[i]:
                steps[i] += 1
        new_positions = last[:, None] + torch.arange(1, k + 1, device=device)[None, :]
        mask = torch.cat([mask, torch.ones((bsz, k), dtype=torch.long, device=device)], dim=1)
        hidden = backbone.model(input_ids=block, attention_mask=mask, position_ids=new_positions, cache=caches[0],
                                use_cache=True).last_hidden_state                       # states of the k new tokens
        slots = [_choose(backbone.lm_head(hidden[:, -1]).float(), temperature, generator, top_k, top_p)]
        stream = block                                                                    # tokens at the new positions
        state = hidden
        for depth in range(1, k):
            # new position p_i reads token at p_i + depth: inside the block, then the freshly chosen slots
            nxt = torch.cat([stream[:, depth:]] + [s[:, None] for s in slots[:depth]], dim=1)[:, :k]
            state = mtp(state, nxt, new_positions, attention_mask=mask, cache=caches[depth])
            slots.append(_choose(_head(mtp, state[:, -1]), temperature, generator, top_k, top_p))
        block = torch.stack(slots, dim=1)
        last = new_positions[:, -1]
    return tokens, steps
