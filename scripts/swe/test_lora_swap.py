"""CPU test of block_server.LoraSwap and Engine.run_between_steps (2026-12-07), Qwen3.5-2B bf16.

1. Two random LoRA adapters A, B (all LORA_TARGETS, random A and B matrices) are saved with PEFT.
2. Reference: PEFT merge_and_unload of A (resp. B) into a fresh model. Swap: one model, LoraSwap.apply(A), then
   apply(B) in place. Every touched weight must match the reference to within 1 bf16 ulp (PEFT adds a bf16 delta,
   LoraSwap rounds once from fp32), and (on a GPU only) greedy tokens on a short prompt must agree; a swap back to the base
   (an adapter touching nothing) must restore the loaded weights exactly.
3. Engine.run_between_steps: the callable runs on the thread that drains the inbox, and its exception is returned.
Usage: test_lora_swap.py [--model /jfs/hf/Qwen/Qwen3.5-2B]
"""
import argparse, queue, sys, tempfile, threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer

from block_server import LoraSwap
from neural.model_loading import LORA_TARGETS, load_causal_lm
from neural.serving import Engine


def make_adapter(model_path, out, seed):
    torch.manual_seed(seed)
    m = load_causal_lm(model_path, device='cpu')
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS,
                                     init_lora_weights=False))
    for n, p in m.named_parameters():
        if 'lora_' in n:
            p.data.mul_(0.05)                  # random init is large; keep the delta a modest change
    m.save_pretrained(out)


def ulp_ok(a, b):
    """|a - b| <= one bf16 ulp of max(|a|, |b|) everywhere"""
    a, b = a.float(), b.float()
    ulp = torch.maximum(a.abs(), b.abs()).clamp_min(1e-30) * 2.0 ** -7
    return bool(((a - b).abs() <= ulp * 1.0001).all()), float((a - b).abs().max())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='/jfs/hf/Qwen/Qwen3.5-2B')
    args = ap.parse_args()
    torch.set_num_threads(16)
    tmp = Path(tempfile.mkdtemp())
    make_adapter(args.model, tmp/'A', 1); make_adapter(args.model, tmp/'B', 2)
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = torch.tensor([tok('def add(a, b):\n    return a + b\n\nprint(add(2, 3))')['input_ids']])

    swapped = load_causal_lm(args.model, device='cpu').eval()
    loaded = {n: p.detach().clone() for n, p in swapped.named_parameters()}
    swap = LoraSwap(swapped)
    ok = True
    for name in ('A', 'B'):
        n = swap.apply(tmp/name, version=name)
        ref = PeftModel.from_pretrained(load_causal_lm(args.model, device='cpu'), str(tmp/name)).merge_and_unload().eval()
        worst, bad = 0., 0
        rp = dict(ref.named_parameters())
        for pn, p in swapped.named_parameters():
            good, d = ulp_ok(p, rp[pn])
            worst = max(worst, d); bad += not good
        logit = {}
        if torch.cuda.is_available():          # the DeltaNet kernels (fla / Triton) need a GPU; on CPU weights only
            with torch.no_grad():
                la, lb = swapped.cuda()(ids.cuda()).logits.float(), ref.cuda()(ids.cuda()).logits.float()
            swapped.cpu()
            logit = dict(max_logit_diff=float((la - lb).abs().max()), same_argmax=float((la.argmax(-1) == lb.argmax(-1)).float().mean()))
        print(dict(adapter=name, modules=n, params_off_by_more_than_1ulp=bad, max_abs_weight_diff=worst, **logit))
        ok &= bad == 0 and logit.get('same_argmax', 1.0) == 1.0
        del ref
    # swap to an adapter that touches nothing: every weight back to its loaded value
    empty = tmp/'E'; empty.mkdir()
    (empty/'adapter_config.json').write_text((tmp/'A'/'adapter_config.json').read_text())
    from safetensors.torch import save_file
    save_file({}, str(empty/'adapter_model.safetensors'))
    swap.apply(empty)
    restored = all(torch.equal(p, loaded[pn]) for pn, p in swapped.named_parameters())
    print(dict(restored_exactly=restored)); ok &= restored

    eng = Engine.__new__(Engine); eng.inbox, eng.sessions = queue.Queue(), {}
    ran_on, results = [], []

    def caller():
        results.append(eng.run_between_steps(lambda: ran_on.append(threading.current_thread().name)))
        results.append(eng.run_between_steps(lambda: 1 / 0))

    th = threading.Thread(target=caller, name='http'); th.start()
    pending = []
    for _ in range(2):
        eng._take(eng.inbox.get(timeout=30), pending)
    th.join()
    hook = ran_on == [threading.current_thread().name] and results[0] is None and isinstance(results[1], ZeroDivisionError) and not pending
    print(dict(hook_ok=hook, ran_on=ran_on, results=[repr(r) for r in results])); ok &= hook
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
