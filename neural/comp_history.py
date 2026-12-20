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
import re
from dataclasses import dataclass

import torch

TOK, BLK, TBLK = "tok", "blk", "tblk"
TOOL_OPEN, TOOL_CLOSE = "<tool_response>\n", "\n</tool_response>"


# ------------------------------------------------------------------------------------------- tool response kinds
# (2026-12-10) Which tool responses are worth keeping verbatim. Measured on the main K=2 SWE run (share of the tool
# output's tokens): 43.7% file content (`cat`/`sed -n`/`head`/`tail`, and `git diff`/`git show`), 37.3% grep/find
# listings, 7.5% test runs, 3.5% heredocs that write a file. A later edit has to reproduce the *tokens of a file*, not
# a listing or a log, so compress_tools="reads" keeps exactly those plain.
_READ = re.compile(r'(^|[\s;&|(])(cat|sed\s+-n|head|tail|less|nl|awk)\b')
_VIEW = re.compile(r'str_replace_editor\s+view|^\s*python[0-9.]*\s+-c[^\n]*open\(')
_GITSHOW = re.compile(r'git\s+(diff|show)\b')      # patches and file contents; never `git log` / `git status`
_PARAM_CMD = re.compile(r'<parameter=command>\n?(.*?)\n?</parameter>', re.S)
_TEST = re.compile(r'(^|[\s;&|(])(pytest|py\.test|tox|nosetests)\b|-m\s+(pytest|unittest)|runtests\.py\b'
                   r'|(^|[\s;&|(])python[0-9.]*\s+(tests?/|-\s*<<)')


def tool_kind(cmd):
    """'read' (file content, keep verbatim), 'write' (a heredoc into a file: output is an exit code), 'test',
    'search' (grep/find/listing behind a pipe or alone), or 'other'. ``cmd`` None -> 'unknown'."""
    if cmd is None:
        return "unknown"
    if "<<" in cmd and re.search(r'(?<![>\d])>\s*[^\s|&;<>]', cmd.split("<<", 1)[0]):
        return "write"
    if _TEST.search(cmd):
        return "test"
    if _VIEW.search(cmd) or _GITSHOW.search(cmd):
        return "read"
    if _READ.search(cmd) and "|" not in cmd:
        return "read"
    if _READ.search(cmd) or re.search(r'(^|[\s;&|(])(grep|rg|find|ls|wc|git\s+(log|status|grep))\b', cmd):
        return "search"
    return "other"


def _commands(text):
    """the bash command of every tool call in this text, in order. The template renders a turn's calls (one or
    several, when the model issued parallel calls) before their responses, and both in the same order, so the k-th
    command belongs to the k-th tool response."""
    return [m.group(1) for m in _PARAM_CMD.finditer(text)]


def pending_commands(text):
    """the commands of the tool calls in ``text`` from the (number of tool responses in ``text``)-th one on, in order:
    the commands that answer the tool responses that come *next*. A response and a call are rendered as
    "the turn's calls, then their responses", and both in the same order, so the r-th response of a rendering answers
    its r-th call -- which is what ``template_segments(cmds=...)`` needs for the next slice of the conversation (the
    server's and the trainers' slices start after a closed turn, so the senders of their responses lie in the prefix)."""
    return tuple(_commands(text)[text.count(TOOL_OPEN):])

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


def template_segments(encode, text, k, tools=False, cmds=None, head=0, tail=0):
    """segments of chat-template text: [(TOK, encode(text))], or with tools=True the content of every tool response
    (between TOOL_OPEN and TOOL_CLOSE, encoded on its own) as (TBLK, whole K-token blocks, n) + its remainder as TOK.
    ``tools="reads"`` (2026-12-10) compresses only what is not file content: a response whose command reads a file
    (tool_kind == 'read') is left as ordinary tokens, so the blocks it would have replaced are TOK instead. The
    commands are those of the responses in ``text``, in order: the tool calls in the text itself, or (the server and
    the trainers hand it one slice of a conversation, whose responses were asked for by calls in an earlier slice)
    ``pending_commands`` of the text before this one.
    ``head``/``tail`` (2026-12-10) are the tokens kept as ordinary tokens at the start/end of every compressed
    response, the rest becoming blocks: a listing or a log says what it found in its first lines, and a model that
    cannot see them re-issues the same call (the loops that cost `--compress-tools reads` 30 points). They take
    effect only on compressed responses (tools=all: every one; tools="reads": the non-file-reads).
    Server and trainers split the same text the same way, so the layouts agree."""
    if not tools:
        return [(TOK, encode(text))]
    only_reads = tools == "reads"
    cmds = list(cmds or ()) + (_commands(text) if only_reads else [])
    out, pos, j = [], 0, 0
    while True:
        a = text.find(TOOL_OPEN, pos)
        b = text.find(TOOL_CLOSE, a + len(TOOL_OPEN)) if a >= 0 else -1
        if b < 0:
            break
        out.append((TOK, encode(text[pos:a + len(TOOL_OPEN)])))
        content = encode(text[a + len(TOOL_OPEN):b])
        keep = only_reads and tool_kind(cmds[j] if j < len(cmds) else None) == "read"
        h = 0 if keep else min(head, len(content))
        t = 0 if keep else min(tail, len(content) - h)
        mid = content[h:len(content) - t]
        n = 0 if keep else len(mid) // k * k
        out[-1] = (TOK, out[-1][1] + content[:h])
        if n:
            out.append((TBLK, [mid[i:i + k] for i in range(0, n, k)], n))
        out.append((TOK, mid[n:] + content[len(content) - t:]))
        pos, j = b, j + 1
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


def rollout_segments(tok, msgs, turns, k, eos, render, tools=False, head=0, tail=0, check=None, truncate=False):
    """segments of a finished rollout, as the server built them (tools/head/tail: template_segments).
    msgs: the conversation (the first two = system + task); turns: per assistant message (tokens, stopped) with the
    generated token ids (stop token excluded); render(messages) = chat-template text with the generation prompt.
    Raises ValueError when the rendering is not prefix-stable or the tokens do not decode to the message.
    check(decoded, message) (2026-12-18, thinking runs): whether a turn's decoded tokens belong to its message (default:
    equal to its content; with thinking the tokens hold reasoning + '</think>' + content, the message splits them).
    The server closes a turn as closed_text(decoded tokens), which equals closed_text(content) when they are equal.
    truncate: at the first turn that fails either check, return the segments of the turns before it instead of raising
    (the server reset its history there: from then on it read the whole prompt as ordinary tokens)."""
    context, rest = msgs[:2], msgs[2:]
    where = [i for i, m in enumerate(rest) if m["role"] == "assistant"]
    if len(where) != len(turns):
        raise ValueError(f"{len(where)} assistant turns, {len(turns)} recorded")
    check = check or (lambda dec, m: dec == (m["content"] or ""))
    segments, done, cmds = [], "", []
    for i, (toks, stopped) in zip(where, turns):
        prompt = render(context + rest[:i])
        dec = tok.decode(toks, skip_special_tokens=True)
        bad = ("rendering is not prefix-stable" if not prompt.startswith(done) else
               "tokens do not decode to the message" if not check(dec, rest[i]) else None)
        if bad:
            if truncate and segments:
                return segments
            raise ValueError(f"{bad} at message {i}")
        enc = lambda x: tok(x, add_special_tokens=False)["input_ids"]
        # (2026-12-10, tools="reads") a slice's tool responses were asked for by the calls of the turn before it, and
        # those were rendered into ``done`` by closed_text: pair the slice with the calls ``done`` left unanswered
        segments += (template_segments(enc, prompt[len(done):], k, tools, cmds, head, tail) if done
                     else [(TOK, enc(prompt))])
        blocks, n_real = turn_blocks(toks, stopped, eos, k)
        segments.append((BLK, blocks, n_real))
        done = prompt + closed_text(dec)
        if tools:              # the slice after ``done`` (the next turn's tool responses) is answered by this turn's
            cmds = pending_commands(done)                    # calls, which closed_text just wrote into it
    return segments


def served_history(encode, detok, render, msgs, calls, k, eos, tools=False, head=0, tail=0):
    """(2026-12-20, resuming a run that hit its call cap) the History a keep_blocks server held for one conversation
    after its last call, replayed from the agent's record, so a new server can continue it with the earlier turns read
    as blocks again (block_server.py /restore). msgs: the conversation as the agent kept it (assistant messages in call
    order); calls: per call (generated token ids, stopped, the history kind the server reported, prompt tokens or None).
    Mirrors Engine._prefill_mixed + _close_turn call for call: "fresh"/"reset" starts over from the whole prompt as
    ordinary tokens, "hit"/"rebuilt" appends this call's new template text, and a stopped turn then joins as blocks
    (an unstopped one leaves the history as it was). render(messages) = the server's chat-template text with the
    generation prompt. Raises ValueError where the record disagrees with the replay (a prompt's token count, or a kind
    the prefix test contradicts). Returns (text, segments)."""
    where = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    if len(where) != len(calls):
        raise ValueError(f"{len(where)} assistant messages, {len(calls)} calls")
    text, segments = None, None
    for n, (i, (toks, stopped, kind, ptoks)) in enumerate(zip(where, calls)):
        prompt = render(msgs[:i])
        ids = encode(prompt)
        if ptoks is not None and len(ids) != ptoks:
            raise ValueError(f"call {n}: prompt renders to {len(ids)} tokens, the server saw {ptoks}")
        extends = text is not None and len(prompt) > len(text) and prompt.startswith(text)
        if kind in ("hit", "rebuilt"):
            if not extends:
                raise ValueError(f"call {n}: server reported {kind}, but the prompt does not extend the history")
            segs = segments + template_segments(encode, prompt[len(text):], k, tools, pending_commands(text), head, tail)
        elif kind in ("fresh", "reset"):
            if extends or (kind == "fresh") != (text is None):
                raise ValueError(f"call {n}: server reported {kind}, the replay disagrees")
            segs = [(TOK, ids)]
        else:
            raise ValueError(f"call {n}: unknown history kind {kind!r}")
        if stopped:
            blocks, n_real = turn_blocks(toks, True, eos, k)
            text, segments = prompt + closed_text(detok(toks)), segs + [(BLK, blocks, n_real)]
    if text is None:
        raise ValueError("no finished turn")
    return text, segments


def closed_text(content):
    """how the chat template renders a finished assistant turn after its generation prompt: Qwen3.x templates trim the
    content (a turn that ended with a newline is re-rendered without it); the served context keeps the raw tokens"""
    return content.strip() + "<|im_end|>"
