"""Where engine adaptive-K and the offline AdaptiveMTPDecoder disagree (2026-12-06): threshold near-tie or a bug?

Same 6 prompts and settings as scripts/swe/test_engine.py (Qwen3.5-2B fp32, cuDNN TF32 off, pretrained MTP head,
k=3, tau 0.6, greedy). Records every step's (block, confidences) on both sides; at the first divergence prints both
steps' blocks and confidences. A confidence within ~1e-4 of tau on one side and across tau on the other is a
threshold near-tie; anything else is a bug. Then reruns the engine with the preallocated KV buffer switched off
(plain contiguous cat, as before 12-06) to show whether the buffer changes anything.
Usage: adapt_diverge_check.py [--model /jfs/hf/Qwen/Qwen3.5-2B] [--k 3] [--tau 0.6] [--max-new 128] [--doc FILE]
--doc: the long document of the odd prompts (default neural/serving.py as it is now; test_engine.py reads the same
file, so its prompts change whenever serving.py does -- pass a saved copy to rebuild an earlier run's prompts).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicLayer

from neural import serving
from neural.adaptive import AdaptiveMTPDecoder
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead
from neural.serving import Engine
from test_engine import Runner, first_diff


def prompts_like_test_engine(tok, doc=None):
    questions = [json.loads(l)["question"] for l in open("/jfs/liuhanzuo/datasets/gsm8k/test.jsonl")][:6]
    long_doc = Path(doc or Path(__file__).resolve().parents[2] / "neural" / "serving.py").read_text()
    out = []
    for i, q in enumerate(questions):
        content = q if i % 2 == 0 else (long_doc[: 3000 * i] + "\n\nQuestion: " + q)
        out.append(tok(tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False),
                       add_special_tokens=False)["input_ids"])
    return out


def locate(history, index, k, tau):
    """Step whose accepted tokens cover output position ``index``; history = [(block, confs)] per step."""
    done = 0
    for step, (block, confs) in enumerate(history):
        n = 1
        while n < k and confs[n] >= tau:
            n += 1
        if done + n > index:
            return step, block, confs, n
        done += n
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3.5-2B")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--tau", type=float, default=0.6)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--doc", default=None)
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_causal_lm(args.model, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad = False
    mtp = MTPHead.from_checkpoint(args.model, model, dtype=torch.float32).eval()
    eos = tok.eos_token_id
    prompts = prompts_like_test_engine(tok, args.doc)

    decoder = AdaptiveMTPDecoder(model, mtp, args.k, eos)
    ref_hist = {}
    prefill, cont = decoder.prefill, decoder.continue_group

    def rec_prefill(row):
        prefill(row)
        ref_hist.setdefault(row.index, []).append((row.block, row.confs))

    def rec_continue(rows, n):
        cont(rows, n)
        for r in rows:
            ref_hist.setdefault(r.index, []).append((r.block, r.confs))

    decoder.prefill, decoder.continue_group = rec_prefill, rec_continue
    want = []
    for i, p in enumerate(prompts):
        out = decoder.generate([list(p)], args.tau, args.max_new)[0][0]
        want.append(out)
        ref_hist[i] = ref_hist.pop(0)

    buffered = DynamicLayer.update

    def plain(self, key_states, value_states, *a, **kw):
        return serving._ORIGINAL_KV_UPDATE(self, key_states.contiguous(), value_states.contiguous(), *a, **kw)

    for label, update in (("kv_buffer", buffered), ("plain_cat", plain)):
        DynamicLayer.update = update
        engine = Engine(model, "adaptive", args.k, eos, mtp=mtp, tau=args.tau, max_new_tokens=args.max_new,
                        temperature=0.0, max_batch=8, token_budget=400_000, prefill_chunk=1024)
        hist = []
        step = engine._step_adaptive

        def rec_step(engine=engine, hist=hist, step=step):
            if engine.rows:
                hist.append((engine.block.tolist()[0], engine.conf.tolist()[0]))
            return step()

        engine._step_adaptive = rec_step
        run = Runner(engine)
        for i, p in enumerate(prompts):
            hist.clear()
            got = run.wait([run.submit(p)])[0]
            d = first_diff(got, want[i])
            entry = {"kv": label, "prompt": i, "len": len(p), "first_divergence": d}
            if d is not None:
                entry["engine_step"] = locate(hist, d, args.k, args.tau)
                entry["reference_step"] = locate(ref_hist[i], d, args.k, args.tau)
                entry["text"] = tok.decode(want[i][max(0, d - 8):d + 1])
            print(json.dumps(entry), flush=True)
        engine.stop() if hasattr(engine, "stop") else None
    DynamicLayer.update = buffered


if __name__ == "__main__":
    main()
