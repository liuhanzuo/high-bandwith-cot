"""Correctness and speed of neural/decode_attention.py against PyTorch SDPA (2026-12-06). Needs one GPU, a few GB.

Correctness: random q/k/v, KV as a prefix view of a larger buffer (as the engine's preallocated cache), masks with
per-row left padding, causal new positions and random holes (rejected draft columns), bf16 and fp32; reference is
SDPA math in fp64 on repeated KV heads.
Speed: the 27B attention shape (24 rows, 4 KV heads x 6 query heads, head dim 256) with the left padding of the 24
real SWE contexts of scripts/swe/bench_engine.py, q = 1..4: the engine's current path (packed GQA SDPA with a mask)
vs the split-KV kernel, plus a small sweep of the kernel's launch settings. Output: one JSON line per test.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from neural import decode_attention as da

LENGTHS = [10774, 11081, 12396, 14466, 17451, 21530, 21890, 24854, 27417, 29355, 29811, 30045, 32458, 35935, 36178,
           36988, 37045, 37620, 38335, 38433, 38818, 39196, 39436, 39545]


def make_mask(lengths, q_len, total, holes=0.0, gen=None):
    """[B, 1, q, total] bool: row b sees its last lengths[b] columns, causal over the last q, minus random holes."""
    bsz = len(lengths)
    cols = torch.arange(total, device="cuda")
    mask = torch.zeros(bsz, 1, q_len, total, dtype=torch.bool, device="cuda")
    for b, n in enumerate(lengths):
        mask[b, 0, :, total - n:] = True
    for i in range(q_len):                                    # query i sees new columns up to its own position
        mask[:, 0, i, total - q_len + i + 1:] = False
    if holes:
        drop = torch.rand(bsz, total, generator=gen, device="cuda") < holes
        drop[:, total - q_len:] = False
        mask &= ~drop[:, None, None, :]
    return mask


def reference(query, key, value, mask, scale):
    n_rep = query.shape[1] // key.shape[1]
    k = key.double().repeat_interleave(n_rep, 1)
    v = value.double().repeat_interleave(n_rep, 1)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(query.double(), k, v, attn_mask=mask, scale=scale)


def engine_path(query, key, value, mask, scale):
    """What neural/serving.py ran before: q == 1 -> transformers' pack_gqa; q > 1 -> packed GQA with tiled mask."""
    bsz, heads, q_len, dim = query.shape
    n_rep = heads // key.shape[1]
    packed = query.reshape(bsz, heads // n_rep, n_rep * q_len, dim)
    m = mask.repeat(1, 1, n_rep, 1) if q_len > 1 else mask
    out = F.scaled_dot_product_attention(packed, key, value, attn_mask=m, scale=scale)
    return out.reshape(bsz, heads, q_len, dim)


def timed(fn, iters=20):
    for _ in range(3):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    torch.backends.cuda.enable_cudnn_sdp(False)                   # as neural/serving.py
    gen = torch.Generator(device="cuda").manual_seed(0)
    worst = {}
    cases = [(dtype, bsz, kvh, n_rep, q_len, total, holes)
             for dtype in (torch.bfloat16, torch.float32)
             for bsz, kvh, n_rep, total in ((3, 2, 4, 257), (5, 4, 6, 3000), (8, 2, 4, 9001))
             for q_len in (1, 2, 3, 4) for holes in (0.0, 0.1)]
    for dtype, bsz, kvh, n_rep, q_len, total, holes in cases:
        dim = 256
        lengths = [int(x) for x in torch.randint(q_len, total + 1, (bsz,), generator=gen, device="cuda")]
        lengths[0] = total
        lengths[-1] = q_len                                      # a row that sees only its new positions
        room = 37
        kbuf = torch.randn(bsz, kvh, total + room, dim, generator=gen, device="cuda", dtype=dtype)
        vbuf = torch.randn(bsz, kvh, total + room, dim, generator=gen, device="cuda", dtype=dtype)
        key, value = kbuf[:, :, :total], vbuf[:, :, :total]
        query = torch.randn(bsz, kvh * n_rep, q_len, dim, generator=gen, device="cuda", dtype=dtype)
        mask = make_mask(lengths, q_len, total, holes, gen)
        da._START[0] = None
        assert da.supported(query, key, value, mask)
        got = da.decode_attention(query, key, value, mask, dim ** -0.5).double()
        want = reference(query, key, value, mask, dim ** -0.5)
        err = (got - want).abs().max().item()
        name = str(dtype).split(".")[-1]
        worst[name] = max(worst.get(name, 0.0), err)
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        print(json.dumps(dict(test="correct", dtype=name, bsz=bsz, kv_heads=kvh, n_rep=n_rep, q=q_len, L=total,
                              holes=holes, max_abs_err=err, ok=err < tol)), flush=True)
        if not err < tol:
            sys.exit(f"decode attention mismatch: {err}")
    print(json.dumps(dict(test="correct_summary", worst=worst)), flush=True)

    bsz, kvh, n_rep, dim, total = 24, 4, 6, 256, max(LENGTHS)
    key = torch.randn(bsz, kvh, total, dim, generator=gen, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(bsz, kvh, total, dim, generator=gen, device="cuda", dtype=torch.bfloat16)
    defaults = (da.SPLIT_FACTOR, da.NUM_WARPS, da.NUM_STAGES)
    for q_len in (1, 2, 3, 4):
        query = torch.randn(bsz, kvh * n_rep, q_len, dim, generator=gen, device="cuda", dtype=torch.bfloat16)
        mask = make_mask(LENGTHS, q_len, total)
        da._START[0] = None
        old = timed(lambda: engine_path(query, key, value, mask, dim ** -0.5))
        sweep = {}
        for factor, warps, stages in itertools.product((4, 8, 16), (4, 8), (2, 3)):
            da.SPLIT_FACTOR, da.NUM_WARPS, da.NUM_STAGES = factor, warps, stages
            try:
                sweep[f"{factor}/{warps}/{stages}"] = round(timed(
                    lambda: da.decode_attention(query, key, value, mask, dim ** -0.5)), 3)
            except Exception as error:                            # e.g. out of shared memory
                sweep[f"{factor}/{warps}/{stages}"] = type(error).__name__
        da.SPLIT_FACTOR, da.NUM_WARPS, da.NUM_STAGES = defaults
        new = timed(lambda: da.decode_attention(query, key, value, mask, dim ** -0.5))
        diff = (da.decode_attention(query, key, value, mask, dim ** -0.5).float()
                - engine_path(query, key, value, mask, dim ** -0.5).float()).abs().max().item()
        visible = sum(LENGTHS) * kvh * dim * 2 * 2
        print(json.dumps(dict(test="speed", q=q_len, engine_sdpa_ms=round(old, 3), split_kv_ms=round(new, 3),
                              speedup=round(old / new, 2), split_kv_TBps=round(visible / new / 1e9, 2),
                              max_abs_diff_vs_sdpa=diff, defaults="/".join(map(str, defaults)),
                              sweep=sweep)), flush=True)


if __name__ == "__main__":
    main()
