"""Split-KV ("flash-decoding") attention for short queries over a long, left-padded KV cache (2026-12-06).

Profile of a 27B decode step (24 rows with 10k-40k-token contexts, MTP K=2): PyTorch SDPA with a mask runs the
memory-efficient CUTLASS kernel (an sm80 build), which parallelises over batch x heads only -- 96 programs that
each walk a whole 40k-token KV -- and reads the cache at ~1.6 TB/s: 41 ms of a 102 ms step, in every decode mode.
Here every (row, KV head) is also split into chunks along the KV axis, all query heads of a GQA group and all q
positions share one program (each K/V tile is read once per group), tiles before a row's first visible column
(left padding) are skipped, and the partial results are merged by log-sum-exp.

decode_attention(query, key, value, mask, scale) == F.scaled_dot_product_attention(query, key, value, mask,
scale=scale, enable_gqa=True) for query [B, H, q, D], key/value [B, KVH, L, D] (any strides, last dim contiguous)
and a boolean mask [B, 1, q, L] (True = visible; may be an expanded view). Tested in
scripts/swe/test_decode_attention.py.
"""
import torch
import triton
import triton.language as tl

SPLIT_FACTOR = 8          # aim for SPLIT_FACTOR x (number of SMs) programs
NUM_WARPS = 4
NUM_STAGES = 2
MAX_ROWS = 32             # n_rep * q_len handled per program


@triton.jit
def _split_kv_kernel(Q, K, V, Mask, Start, Out, Lse,
                     s_qb, s_qh, s_qm,
                     s_kb, s_kh, s_kn,
                     s_vb, s_vh, s_vn,
                     s_mb, s_mq, s_mn,
                     s_ob, s_oh, s_os, s_om,
                     s_lb, s_lh, s_ls,
                     M, L, q_len, chunk, scale,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, IEEE: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)            # row offsets of a long cache pass 2**31 elements
    h = tl.program_id(1).to(tl.int64)
    s = tl.program_id(2)
    first = tl.load(Start + b)
    lo = tl.maximum(s * chunk, (first // BLOCK_N) * BLOCK_N)
    hi = tl.minimum(s * chunk + chunk, L)
    rows = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, D)
    cols0 = tl.arange(0, BLOCK_N)
    row_ok = rows < M
    qpos = rows % q_len                      # packed row m = r * q_len + i is query position i of head r
    q = tl.load(Q + b * s_qb + h * s_qh + rows[:, None] * s_qm + dims[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for n0 in range(lo, hi, BLOCK_N):
        cols = n0 + cols0
        col_ok = cols < hi
        k = tl.load(K + b * s_kb + h * s_kh + cols[None, :] * s_kn + dims[:, None], mask=col_ok[None, :], other=0.0)
        if IEEE:
            scores = tl.dot(q, k, input_precision="ieee")
        else:
            scores = tl.dot(q, k)
        scores = scores * scale
        allow = tl.load(Mask + b * s_mb + qpos[:, None] * s_mq + cols[None, :] * s_mn,
                        mask=row_ok[:, None] & col_ok[None, :], other=0)
        scores = tl.where(allow != 0, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(scores - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + b * s_vb + h * s_vh + cols[:, None] * s_vn + dims[None, :], mask=col_ok[:, None], other=0.0)
        if IEEE:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / tl.where(l_i == 0, 1.0, l_i)[:, None]
    tl.store(Out + b * s_ob + h * s_oh + s * s_os + rows[:, None] * s_om + dims[None, :], out, mask=row_ok[:, None])
    lse = tl.where(l_i == 0, float("-inf"), m_i + tl.log(l_i))
    tl.store(Lse + b * s_lb + h * s_lh + s * s_ls + rows, lse, mask=row_ok)


_START = [None, None]     # (mask, first visible column per row): one mask serves every layer of a forward
_SMS = {}


def _first_visible(mask):
    if _START[0] is not mask:
        _START[0], _START[1] = mask, mask[:, 0, -1].to(torch.int8).argmax(-1).to(torch.int32)
    return _START[1]


def supported(query, key, value, mask):
    if not (query.is_cuda and mask is not None and mask.dtype == torch.bool and mask.dim() == 4 and mask.shape[1] == 1
            and mask.shape[2] in (1, query.shape[2]) and mask.shape[3] == key.shape[2]
            and mask.shape[0] in (1, query.shape[0])):
        return False
    heads, kv_heads = query.shape[1], key.shape[1]
    return (heads % kv_heads == 0 and heads // kv_heads * query.shape[2] <= MAX_ROWS
            and query.shape[-1] in (64, 128, 256) and query.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and key.dtype == query.dtype and value.dtype == query.dtype)


def decode_attention(query, key, value, mask, scale):
    bsz, heads, q_len, dim = query.shape
    kv_heads, length = key.shape[1], key.shape[2]
    n_rep = heads // kv_heads
    rows = n_rep * q_len
    packed = query.reshape(bsz, kv_heads, rows, dim).contiguous()
    key = key if key.stride(-1) == 1 else key.contiguous()
    value = value if value.stride(-1) == 1 else value.contiguous()
    start = _first_visible(mask)
    if start.shape[0] != bsz:
        start = start.expand(bsz).contiguous()
    allow = mask.expand(bsz, 1, q_len, length).view(torch.uint8)
    ieee = query.dtype == torch.float32
    block_n = 32 if ieee else 64
    device = query.device
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    splits = max(1, min(triton.cdiv(length, 4 * block_n), triton.cdiv(SPLIT_FACTOR * _SMS[device], bsz * kv_heads)))
    chunk = triton.cdiv(triton.cdiv(length, splits), block_n) * block_n
    splits = triton.cdiv(length, chunk)
    part = torch.empty(bsz, kv_heads, splits, rows, dim, device=device, dtype=torch.float32)
    lse = torch.empty(bsz, kv_heads, splits, rows, device=device, dtype=torch.float32)
    _split_kv_kernel[(bsz, kv_heads, splits)](
        packed, key, value, allow, start, part, lse,
        packed.stride(0), packed.stride(1), packed.stride(2),
        key.stride(0), key.stride(1), key.stride(2),
        value.stride(0), value.stride(1), value.stride(2),
        allow.stride(0), allow.stride(2), allow.stride(3),
        part.stride(0), part.stride(1), part.stride(2), part.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        rows, length, q_len, chunk, float(scale),
        BLOCK_M=max(16, triton.next_power_of_2(rows)), BLOCK_N=block_n, D=dim, IEEE=ieee,
        num_warps=NUM_WARPS, num_stages=NUM_STAGES)
    if splits == 1:
        out = part[:, :, 0]
    else:
        weight = torch.softmax(lse, dim=2)                      # every row sees at least its own position
        out = (part * weight[..., None]).sum(2)
    return out.reshape(bsz, heads, q_len, dim).to(query.dtype)
