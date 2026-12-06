import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from neural import (
    BlockWriter,
    DiscretePacketReader,
    QwenPacketRuntime,
    sample_independent,
    slot_cross_entropy,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/jfs/hf/Qwen/Qwen3-8B")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the real 8B smoke test")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = Qwen3ForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    config = model.config
    writer = BlockWriter(model.get_output_embeddings(), 8, config.hidden_size).to(device=device, dtype=model.dtype)
    reader = DiscretePacketReader(model.get_input_embeddings(), 8, config.hidden_size).to(device=device, dtype=model.dtype)
    runtime = QwenPacketRuntime(model, reader)
    inputs = tokenizer("Compute 2 + 3. Show the intermediate state.", return_tensors="pt").to(device)

    with torch.no_grad():
        prefix = runtime.encode_prefix(inputs.input_ids)
    hidden = prefix.hidden_states[:, -1]
    logits = writer(hidden)
    generator = torch.Generator(device=device).manual_seed(97)
    sample = sample_independent(logits, generator=generator)
    branch = runtime.extend_macro(prefix, sample.tokens, pad_id=-1)
    loss = slot_cross_entropy(logits, sample.tokens, pad_id=-1) + branch.hidden_states.square().mean()
    loss.backward()
    writer_grad = writer.slot_embeddings.grad.abs().sum().item()
    reader_grad = reader.slot_embeddings.grad.abs().sum().item()

    with torch.no_grad():
        a = sample.tokens
        b = torch.flip(sample.tokens, dims=[1])
        mask = torch.arange(8, device=device) % 2 == 0
        mask = mask.unsqueeze(0).expand_as(a)
        mixed = runtime.mix_macro(prefix, a, b, mask)
        direct = runtime.extend_macro(prefix, torch.where(mask, a, b))
        mix_error = (mixed.hidden_states - direct.hidden_states).abs().max().item()
        result = {
            "model": args.model,
            "hidden_size": config.hidden_size,
            "vocab_size": config.vocab_size,
            "prefix_tokens": inputs.input_ids.shape[1],
            "packet_tokens": sample.tokens.shape[1],
            "prefix_cache_length": prefix.sequence_length,
            "branch_cache_length": branch.sequence_length,
            "mixed_cache_length": mixed.sequence_length,
            "loss": loss.item(),
            "writer_role_grad_sum": writer_grad,
            "reader_role_grad_sum": reader_grad,
            "mix_recompute_max_abs_error": mix_error,
            "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
            "elapsed_seconds": time.monotonic() - started,
        }
    if result["prefix_cache_length"] != result["branch_cache_length"] - 1:
        raise AssertionError("packet did not add exactly one physical cache position")
    if mix_error > 1e-5:
        raise AssertionError(f"mixed branch mismatch: {mix_error}")
    if writer_grad == 0 or reader_grad == 0:
        raise AssertionError("missing writer or reader gradients")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
