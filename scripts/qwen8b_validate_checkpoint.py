import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import Qwen3ForCausalLM

from neural import BlockWriter, DagTokenCodec, DiscretePacketReader, reader_distillation_loss, slot_cross_entropy
from pilot.dag_tasks import generate_dag_task
from scripts.qwen8b_full_sft import packet_forward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=9000)
    parser.add_argument("--nonzero-offset", action="store_true")
    parser.add_argument("--match-sft-offsets", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda:0")
    model = Qwen3ForCausalLM.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    adapters = torch.load(Path(args.checkpoint) / "adapters.pt", map_location="cpu", weights_only=True)
    original_vocab = adapters["original_vocab_size"]
    query_count = adapters.get("query_count", 1)
    query_stride = adapters.get("query_stride", 1009)
    reference = generate_dag_task(width=2, depth=2, modulus=5, seed=3000)
    codec = DagTokenCodec.from_task(reference, model.config.vocab_size, original_vocab)
    slots = adapters["slots"]
    writer = BlockWriter(
        model.get_output_embeddings(),
        slots,
        model.config.hidden_size,
        extra_tokens=model.config.vocab_size - original_vocab,
    ).to(device)
    reader = DiscretePacketReader(model.get_input_embeddings(), slots, model.config.hidden_size).to(device)
    writer.load_state_dict(adapters["writer"], strict=False)
    reader.load_state_dict(adapters["reader"], strict=False)
    tasks = [
        generate_dag_task(
            width=2,
            depth=2,
            modulus=5,
            seed=args.base_seed + group + query * query_stride,
        )
        for group in range(args.eval_batch_size)
        for query in range(query_count)
    ]
    prompts = torch.stack([codec.encode_prompt(task) for task in tasks]).to(device)
    def eval_offset(index):
        offset_index = 2 * index if args.match_sft_offsets else index + 1
        if args.nonzero_offset:
            return 1 + offset_index % 4
        return offset_index % 5

    packets = torch.stack([
        codec.encode_value_block(task, 0, offset=eval_offset(index))
        for index, task in enumerate(tasks)
    ]).to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        teacher = packet_forward(model, reader, prompts, packets, macro=False)[:, -1].float()
        student = packet_forward(model, reader, prompts, packets, macro=True)
        logits = writer(student[:, prompts.shape[1] - 1])
    read = reader_distillation_loss(student[:, -1].float(), teacher)
    write = slot_cross_entropy(logits.float(), packets, pad_id=codec.pad_id)
    correct = logits.argmax(dim=-1) == packets
    per_query_block = [
        correct.all(dim=-1)[query::query_count].float().mean().item()
        for query in range(query_count)
    ]
    examples = []
    for index in range(query_count):
        target_tokens = packets[index].detach().cpu()
        predicted_tokens = logits.argmax(dim=-1)[index].detach().cpu()
        try:
            predicted_raw = codec.decode_value_block(predicted_tokens, 2)
        except ValueError:
            predicted_raw = None
        examples.append({
            "query": index,
            "target": codec.decode_value_block(target_tokens, 2),
            "predicted": predicted_raw,
            "target_tokens": target_tokens.tolist(),
            "predicted_tokens": predicted_tokens.tolist(),
        })
    result = {
        "checkpoint": args.checkpoint,
        "base_seed": args.base_seed,
        "eval_batch_size": args.eval_batch_size,
        "read_loss": read.item(),
        "write_loss": write.item(),
        "token_accuracy": correct.float().mean().item(),
        "block_accuracy": correct.all(dim=-1).float().mean().item(),
        "zero_block_rate": (logits.argmax(dim=-1) == codec.value_token(0)).all(dim=-1).float().mean().item(),
        "per_query_block_accuracy": per_query_block,
        "min_query_block_accuracy": min(per_query_block),
        "examples": examples,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
