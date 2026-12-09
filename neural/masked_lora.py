"""Token-masked LoRA (2026-12-08): the LoRA delta only at chosen positions (the compressed blocks of the hybrid
layout); every other position (tool output, template text, the turn being written) is computed by the base weights,
exactly as the uncompressed model computes it. Attention still mixes the two: ordinary positions read the keys/values
of the block positions, which the LoRA did compute.

Why: hyb_kl_where.py (12-08 21:30 entry) found that the hybrid student (LoRA everywhere) is already KL 0.022 from the
teacher with nothing compressed, half of its 0.042 in the hybrid layout.

Usage: patch_peft(model) once (PEFT LoRA Linear layers), then
    with lora_mask(mask):            # mask [B, T] (1 = apply the LoRA), the shape of the inputs' leading dims
        model(...)
outside lora_mask (or lora_mask(None)) the layers behave exactly as unpatched PEFT.
"""
import contextlib
import types

import torch

_MASK = [None]
_ROWS = [None]          # HookLoRA: flat indices of the mask's set positions, found once per lora_mask


@contextlib.contextmanager
def lora_mask(mask):
    prev = _MASK[0], _ROWS[0]
    _MASK[0], _ROWS[0] = mask, None
    try:
        yield
    finally:
        _MASK[0], _ROWS[0] = prev


def _masked_forward(self, x, *args, **kwargs):
    mask = _MASK[0]
    if mask is None or self.disable_adapters or self.merged or kwargs.get("adapter_names") is not None:
        return self._unmasked_forward(x, *args, **kwargs)
    assert tuple(mask.shape) == tuple(x.shape[:-1]), (tuple(mask.shape), tuple(x.shape))
    result = self.base_layer(x, *args, **kwargs)
    if not bool(mask.any()):
        return result
    dtype = result.dtype
    m = mask[..., None].to(result.dtype)
    for name in self.active_adapters:
        if name not in self.lora_A.keys():
            continue
        assert name not in self.lora_variant, "masked LoRA: plain LoRA only"
        a, b = self.lora_A[name], self.lora_B[name]
        xa = self._cast_input_dtype(x, a.weight.dtype)
        result = result + b(a(self.lora_dropout[name](xa))) * self.scaling[name] * m
    return result.to(dtype)


def patch_peft(model):
    """make every PEFT LoRA Linear of ``model`` honour lora_mask; returns the number of layers patched"""
    from peft.tuners.lora.layer import Linear
    n = 0
    for module in model.modules():
        if isinstance(module, Linear) and not hasattr(module, "_unmasked_forward"):
            module._unmasked_forward = module.forward
            module.forward = types.MethodType(_masked_forward, module)
            n += 1
    return n


class HookLoRA:
    """Serving (block_server.py --block-lora): an extra LoRA kept apart from the merged weights and added by forward
    hooks only where lora_mask is set (1 = apply). Unlike patch_peft, no mask (None) means NO LoRA, so every engine
    path that does not set a mask (decoding steps, ordinary prefill) runs the base weights."""

    def __init__(self, model):
        self.model, self.ab, self.handles = model, {}, {}

    def _hook(self, name):
        def hook(module, inputs, out):
            mask = _MASK[0]
            if mask is None:
                return out
            x = inputs[0]
            assert tuple(mask.shape) == tuple(x.shape[:-1]), (tuple(mask.shape), tuple(x.shape))
            rows = _ROWS[0]
            if rows is None:            # one GPU sync per forward, not two per hooked module (12-09: 400 modules
                rows = _ROWS[0] = mask.reshape(-1).nonzero().squeeze(-1)    # cost 0.16 s per request)
            if not rows.numel():
                return out
            a, b = self.ab[name]                                   # fp32, scale folded into b
            out = out.clone()
            delta = (x.reshape(-1, x.shape[-1]).index_select(0, rows).float() @ a.T) @ b.T
            out.view(-1, out.shape[-1]).index_add_(0, rows, delta.to(out.dtype))
            return out
        return hook

    @torch.no_grad()
    def set(self, weights):
        """weights: {module name: (A [r, in], B [out, r] * scale)}; modules not named lose their hook"""
        for name in set(self.handles) - set(weights):
            self.handles.pop(name).remove()
            self.ab.pop(name)
        for name, (a, b) in weights.items():
            self.ab[name] = (a, b)
            if name not in self.handles:
                self.handles[name] = self.model.get_submodule(name).register_forward_hook(self._hook(name))
        return len(weights)
