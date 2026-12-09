"""HookLoRA (neural/masked_lora.py) against the direct formula, bit for bit (2026-12-09, after the hook was changed to
find the masked positions once per lora_mask): out[mask] += ((x[mask].float() @ A.T) @ B.T).to(out.dtype) at every
hooked module, nothing anywhere else; an all-zero mask and no mask leave the base output untouched; two masks in a row
(the second inside its own lora_mask) do not share positions. Usage: test_hook_lora.py [--device cuda]"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural.masked_lora import HookLoRA, lora_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dev = args.device
    torch.manual_seed(0)
    checked = 0
    for dtype in (torch.bfloat16, torch.float32):
        if dev == "cpu" and dtype is torch.bfloat16:
            continue
        d, r = 96, 8
        model = torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.Linear(d, 2 * d), torch.nn.Linear(2 * d, d))
        model = model.to(dev, dtype)
        hooks = HookLoRA(model)
        weights = {str(i): (torch.randn(r, m.in_features, device=dev), torch.randn(m.out_features, r, device=dev) * 0.1)
                   for i, m in enumerate(model) if i != 1}
        assert hooks.set(weights) == 2

        def direct(x, mask):
            for i, m in enumerate(model):
                out = torch.nn.functional.linear(x, m.weight, m.bias)
                if str(i) in weights and mask is not None and bool(mask.any()):
                    a, b = weights[str(i)]
                    sel = mask.bool()
                    out = out.clone()
                    out[sel] += ((x[sel].float() @ a.T) @ b.T).to(out.dtype)
                x = out
            return x

        with torch.no_grad():
            for batch, length in ((1, 1), (1, 37), (3, 50), (2, 4096)):
                x = torch.randn(batch, length, d, device=dev, dtype=dtype)
                masks = [None, torch.zeros(batch, length, device=dev), torch.ones(batch, length, device=dev),
                         (torch.rand(batch, length, device=dev) < 0.3).float(),
                         (torch.rand(batch, length, device=dev) < 0.7).long()]
                for mask in masks:
                    with lora_mask(mask):
                        got = model(x)
                    assert torch.equal(got, direct(x, mask)), (dtype, batch, length)
                    checked += 1
                with lora_mask(masks[3]):                      # nested: the inner mask has its own positions
                    with lora_mask(masks[4]):
                        inner = model(x)
                    outer = model(x)
                assert torch.equal(inner, direct(x, masks[4])) and torch.equal(outer, direct(x, masks[3]))
                assert torch.equal(model(x), direct(x, None))
                checked += 3
    print(f"ok: {checked} forwards equal the direct formula bit for bit ({dev})")


if __name__ == "__main__":
    main()
