import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import Qwen3ForCausalLM

from neural import (
    BlockWriter,
    DagTokenCodec,
    cross_reinforce_loss,
    independent_reinforce_loss,
    mix_packets,
    sample_independent,
    score_function_loss,
)
from pilot.dag_tasks import block_verifier, generate_dag_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    started = time.monotonic()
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
    reference = generate_dag_task(width=2, depth=2, modulus=5, seed=3000)
    codec = DagTokenCodec.from_task(
        reference,
        vocab_size=model.config.vocab_size,
        token_offset=adapters["original_vocab_size"],
    )
    slots = adapters["slots"]
    query_count = adapters.get("query_count", 1)
    query_stride = adapters.get("query_stride", 1009)
    tasks = [
        generate_dag_task(
            width=2,
            depth=2,
            modulus=5,
            seed=3000 + group + query * query_stride,
        )
        for group in range(args.batch_size)
        for query in range(query_count)
    ]
    prompts = torch.stack([codec.encode_prompt(task) for task in tasks]).to(device)
    with torch.no_grad():
        prefix_hidden = model.model(prompts).last_hidden_state[:, -1]
    model_parameter_ids = {id(parameter) for parameter in model.parameters()}

    def new_writer():
        writer = BlockWriter(
            model.get_output_embeddings(),
            slots,
            model.config.hidden_size,
            extra_tokens=model.config.vocab_size - adapters["original_vocab_size"],
        ).to(device)
        writer.load_state_dict(adapters["writer"], strict=False)
        return writer

    initial_writer = new_writer()
    writers = {name: deepcopy(initial_writer) for name in ("ordinary", "independent", "cross")}
    optimizers = {
        name: torch.optim.Adam([
            parameter for parameter in writer.parameters()
            if id(parameter) not in model_parameter_ids and parameter.requires_grad
        ], lr=args.learning_rate)
        for name, writer in writers.items()
    }

    def rewards(tokens, reward_tasks):
        values = []
        for row, task in zip(tokens.detach().cpu(), reward_tasks):
            try:
                raw = codec.decode_value_block(row, task.width)
                values.append(block_verifier(task, 0)(raw))
            except ValueError:
                values.append(0)
        return torch.tensor(values, dtype=torch.float32, device=device)

    def evaluate(writer, seed):
        generator = torch.Generator(device=device).manual_seed(seed)
        eval_tasks = [generate_dag_task(width=2, depth=2, modulus=5, seed=7000 + index) for index in range(4)]
        eval_prompts = torch.stack([codec.encode_prompt(task) for task in eval_tasks]).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model.model(eval_prompts).last_hidden_state[:, -1]
            logits = writer(hidden)
        a = sample_independent(logits / args.temperature, generator=generator)
        b = sample_independent(logits / args.temperature, generator=generator)
        mask = (torch.arange(slots, device=device) % 2 == 0).unsqueeze(0).expand_as(a.tokens)
        c_tokens = mix_packets(a.tokens, b.tokens, mask)
        ua = rewards(a.tokens, eval_tasks)
        ub = rewards(b.tokens, eval_tasks)
        uc = rewards(c_tokens, eval_tasks)
        successful = (ua * ub) > 0
        kappa = 1 - uc[successful].mean().item() if successful.any() else None
        per_query = []
        for index in range(3):
            task = generate_dag_task(width=2, depth=2, modulus=5, seed=8000 + index)
            prompt = codec.encode_prompt(task).unsqueeze(0).to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                query_hidden = model.model(prompt).last_hidden_state[:, -1]
                query_logits = writer(query_hidden).expand(64, -1, -1)
            query_sample = sample_independent(query_logits / args.temperature, generator=generator)
            query_rewards = rewards(query_sample.tokens, [task] * 64)
            per_query.append(query_rewards.mean().item())
        return {
            "z": (ua + ub).mean().item() / 2,
            "kappa": kappa,
            "per_query_success_rates": per_query,
            "min_query_success": min(per_query),
            "mean_query_success": sum(per_query) / len(per_query),
            "mean_slot_entropy": torch.distributions.Categorical(logits=logits).entropy().mean().item(),
            "mean_max_probability": torch.softmax(logits, dim=-1).max(dim=-1).values.mean().item(),
        }

    results = {}
    for name, writer in writers.items():
        optimizer = optimizers[name]
        initial = evaluate(writer, 9000)
        history = []
        for step in range(args.steps):
            optimizer.zero_grad()
            generator = torch.Generator(device=device).manual_seed(10000 + step)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = writer(prefix_hidden)
            a = sample_independent(logits / args.temperature, generator=generator)
            b = sample_independent(logits / args.temperature, generator=generator)
            d = sample_independent(logits / args.temperature, generator=generator)
            ua = rewards(a.tokens, tasks)
            ub = rewards(b.tokens, tasks)
            ud = rewards(d.tokens, tasks)
            mask = (torch.arange(slots, device=device) % 2 == 0).unsqueeze(0).expand_as(a.tokens)
            c_tokens = mix_packets(a.tokens, b.tokens, mask)
            uc = rewards(c_tokens, tasks)
            zeros = torch.zeros_like(ua)
            if name == "ordinary":
                loss = (
                    score_function_loss(a.log_prob, ua)
                    + score_function_loss(b.log_prob, ub)
                    + score_function_loss(d.log_prob, ud)
                ) / 3
            elif name == "independent":
                loss = independent_reinforce_loss(
                    a.log_prob, b.log_prob, d.log_prob,
                    zeros, zeros, zeros,
                    ua, ub, ud,
                )
            else:
                loss = cross_reinforce_loss(
                    a.log_prob, b.log_prob,
                    zeros, zeros, zeros,
                    ua, ub, uc,
                )
            loss.backward()
            optimizer.step()
            history.append({
                "step": step,
                "loss": loss.item(),
                "z": (ua + ub + ud).mean().item() / 3,
                "j_cross": (ua * ub * uc).mean().item(),
                "j_independent": (ua * ub * ud).mean().item(),
            })
        results[name] = {
            "initial": initial,
            "final": evaluate(writer, 9000),
            "history": history,
            "blocks_per_update": 3,
            "total_blocks": 3 * args.steps,
        }
    output = {
        "checkpoint": args.checkpoint,
        "steps": args.steps,
        "temperature": args.temperature,
        "query_count": query_count,
        "reward_scope": "exact DAG block reward; no suffix rollout",
        "elapsed_seconds": time.monotonic() - started,
        "results": results,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({
        name: {"initial": value["initial"], "final": value["final"]}
        for name, value in results.items()
    }, indent=2))


if __name__ == "__main__":
    main()
