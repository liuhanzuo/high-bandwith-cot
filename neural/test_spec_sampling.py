"""CPU tests for the sampling side of lossless speculative decoding in neural/serving.py (2026-12-06).

* filtered_probs + multinomial draws the same tokens as text_blocks._choose with the same seed (so spec mode samples
  from exactly the AR distribution, top-k and top-p included).
* speculative_accept on a synthetic Markov chain: target P, a different drafter Q (supports differ, as with top-k).
  Sequences decoded block by block must follow P exactly (total variation of the 3-token joint at sampling-noise
  level), while naively accepting every draft does not.
Run: python -m unittest neural.test_spec_sampling
"""
import unittest

import torch

from neural.serving import filtered_probs, speculative_accept, _multinomial
from neural.text_blocks import _choose


def decode(P, Q, start, steps, width, generator, accept=speculative_accept):
    """Block-wise speculative decoding of the Markov chain P with drafter Q. Returns [B, >= steps + 1] tokens."""
    bsz = start.shape[0]
    rows = torch.arange(bsz)
    seq = torch.full((bsz, 1 + steps * width), -1)
    seq[:, 0] = start
    length = torch.ones(bsz, dtype=torch.long)
    cur = start
    for _ in range(steps):
        drafts, qs, prev = [], [], cur
        for _ in range(width - 1):
            q = Q[prev]
            prev = _multinomial(q, generator)
            drafts.append(prev)
            qs.append(q)
        drafts, q = torch.stack(drafts, 1), torch.stack(qs, 1)
        p = torch.stack([P[cur]] + [P[drafts[:, j]] for j in range(width - 1)], 1)
        n, nxt = accept(p, q, drafts, generator)
        for j in range(width - 1):
            m = j < n - 1
            seq[rows[m], (length + j)[m]] = drafts[m, j]
        seq[rows, length + n - 1] = nxt
        length += n
        cur = nxt
    return seq, length


def joint_tv(seq, P, start, depth=3):
    V = P.shape[0]
    codes = torch.zeros(seq.shape[0], dtype=torch.long)
    for j in range(1, depth + 1):
        codes = codes * V + seq[:, j]
    freq = torch.bincount(codes, minlength=V ** depth).double() / seq.shape[0]
    exact = torch.ones(1, dtype=torch.float64)
    prev = torch.tensor([start])
    for _ in range(depth):                      # exact joint of (x_1..x_depth) under P, same code order
        exact = (exact[:, None] * P.double()[prev]).reshape(-1)
        prev = torch.arange(V).repeat(exact.numel() // V)
    return 0.5 * (freq - exact).abs().sum().item()


class SpecSamplingTest(unittest.TestCase):
    def test_filtered_probs_matches_choose(self):
        logits = torch.randn(64, 1000) * 3
        for temperature, top_k, top_p in [(0.7, 20, 0.8), (1.0, 0, 1.0), (0.6, 0, 0.95), (1.3, 5, 1.0)]:
            g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
            want = _choose(logits, temperature, g1, top_k, top_p)
            got = _multinomial(filtered_probs(logits, temperature, top_k, top_p), g2)
            self.assertTrue(torch.equal(want, got), (temperature, top_k, top_p))

    def test_marginal_is_target(self):
        g = torch.Generator().manual_seed(0)
        V = 5
        P = torch.softmax(torch.randn(V, V, generator=g) * 1.5, -1)
        P[:, 4] = 0                                     # the target never emits token 4 (outside its top-k)
        P = P / P.sum(-1, keepdim=True)
        Q = torch.softmax(torch.randn(V, V, generator=g) * 1.5, -1)
        Q[:, 3] = 0                                     # the drafter never proposes token 3
        Q = Q / Q.sum(-1, keepdim=True)
        bsz = 200_000
        start = torch.zeros(bsz, dtype=torch.long)
        for width in (2, 3, 4):
            seq, length = decode(P, Q, start, steps=3, width=width, generator=g)
            self.assertTrue(bool((length >= 4).all()))
            tv = joint_tv(seq, P, 0)
            self.assertLess(tv, 0.015, f"width {width}: TV {tv:.4f}")

        def naive(p, q, drafts, generator):             # accept every draft: samples Q, not P
            n = torch.full((p.shape[0],), p.shape[1], dtype=torch.long)
            return n, _multinomial(p[:, -1], generator)
        seq, _ = decode(P, Q, start, steps=3, width=3, generator=g, accept=naive)
        self.assertGreater(joint_tv(seq, P, 0), 0.1)

    def test_identical_drafter_accepts_all(self):
        g = torch.Generator().manual_seed(2)
        P = torch.softmax(torch.randn(6, 6, generator=g), -1)
        p = torch.stack([P[0], P[1], P[2]], 0)[None].repeat(1000, 1, 1)
        drafts = torch.tensor([[1, 2]]).repeat(1000, 1)
        n, _ = speculative_accept(p, p[:, :2], drafts, g)
        self.assertTrue(bool((n == 3).all()))


if __name__ == "__main__":
    unittest.main()
