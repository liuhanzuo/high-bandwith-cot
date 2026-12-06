"""Checkpoint/readback compatibility for the unchanged upstream outcome-RL objective."""
import json
import hashlib
import math
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from neural.block_interface import CalibratedSlotWriter
from neural.text_blocks import (MixingBlockReader, SerialSlotWriter, decode_block,
                               teacher_forced_hidden as compressed_hidden)
from scripts.gsm8k_block_train import encode
from scripts.gsm8k_generate import INSTRUCTIONS, extract_answer, normalize
from scripts.small_b_train import GROUPS, LastTokenReader, PlainWriter, expanded_hidden

SHARED = ("lm_head.", "embedding.")
ACTIVE = {}


def build_modules(args, device):
    checkpoint = Path(args.init_dir)
    config = json.loads((checkpoint / "config.json").read_text())
    if config["group"] != args.group or GROUPS[args.group][0] != args.k:
        raise ValueError("RL group/K must match the SFT checkpoint")
    properties = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(args.memory_limit_gib * 2**30 / properties.total_memory,
                                              torch.cuda.current_device())
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    student = PeftModel.from_pretrained(model, checkpoint / "lora", is_trainable=True)
    backbone = student.get_base_model()
    saved = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=False)
    if saved["group"] != args.group or saved["step"] != 1250:
        raise ValueError("RL must start from the matching final SFT checkpoint")
    k, kind, mode = GROUPS[args.group]
    size = backbone.config.hidden_size
    head, embedding = backbone.get_output_embeddings(), backbone.get_input_embeddings()
    if kind == "plain":
        writer = PlainWriter(head)
    elif kind == "serial":
        writer = SerialSlotWriter(head, embedding, k, size,
                    rank=saved["writer"]["down"].shape[-1],
                    serial_rank=saved["writer"]["source"].shape[-1])
    else:
        writer = CalibratedSlotWriter(head, k, size, rank=saved["writer"]["down"].shape[-1])
    reader = MixingBlockReader(embedding, k, size) if mode == "compressed" else LastTokenReader(embedding)
    for label, module in (("writer", writer), ("reader", reader)):
        missing, unexpected = module.load_state_dict(saved[label], strict=False)
        if unexpected or any(not name.startswith(SHARED) for name in missing):
            raise RuntimeError(f"{label} checkpoint mismatch: {missing}, {unexpected}")
        current = module.state_dict()
        for name, value in saved[label].items():
            if not torch.equal(current[name].cpu(), value):
                raise RuntimeError(f"{label} tensor differs after reload: {name}")
    writer, reader = writer.to(device), reader.to(device)
    backbone._small_b_read_mode = mode
    ACTIVE.update(group=args.group, mode=mode, args=args)
    print(json.dumps({"checkpoint_loaded": str(checkpoint), "group": args.group,
        "writer": type(writer).__name__, "reader": type(reader).__name__, "read_mode": mode,
        "lora_parameters": sum(p.numel() for p in student.parameters() if p.requires_grad),
        "adapter_parameters": sum(p.numel() for module in (writer,reader)
            for name,p in module.named_parameters() if p.requires_grad and not name.startswith(SHARED))}), flush=True)
    del saved
    return student, backbone, writer, reader, kind, "standard"


def split_train(rows, dev_size):
    # Keep the 200 questions excluded before SFT, rather than introducing a new split after SFT.
    dev = [json.loads(line) for line in Path(ACTIVE["args"].dev).read_text().splitlines()]
    if len(dev) != dev_size:
        raise ValueError("Dev size does not match the pre-SFT holdout")
    if {r["id"] for r in rows} & {r["id"] for r in dev}:
        raise ValueError("RL pool overlaps the pre-SFT holdout")
    # Preserve the upstream SHA256(ID) ordering within the existing training pool.
    ranked = sorted(rows, key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
    return ranked, dev


def teacher_forced_hidden(backbone, reader, batch, k):
    if backbone._small_b_read_mode == "expanded":
        return expanded_hidden(backbone, reader, batch, k)
    return compressed_hidden(backbone, reader, batch, k)


@torch.no_grad()
def block_generate(backbone, writer, reader, prompts, k, eos_id, pad_id, max_tokens, device,
                   temperature=0.0, generator=None):
    """Same SFT decoder/readback, with the upstream rollout sampling generator exposed."""
    size, width = len(prompts), max(map(len, prompts))
    ids = torch.full((size, width), pad_id, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, prompt in enumerate(prompts):
        ids[row, -len(prompt):] = torch.tensor(prompt, device=device)
        mask[row, -len(prompt):] = 1
    lengths = mask.sum(1)
    position = (mask.cumsum(1) - 1).clamp_min(0)
    result = backbone.model(input_ids=ids, attention_mask=mask, position_ids=position, use_cache=True)
    hidden, cache = result.last_hidden_state[:, -1], result.past_key_values
    tokens, blocks = [[] for _ in prompts], [[] for _ in prompts]
    steps, done, finished = [0] * size, [False] * size, [False] * size
    mode = backbone._small_b_read_mode
    for step in range(1, math.ceil(max_tokens / k) + 1):
        choices = decode_block(writer, hidden, temperature=temperature, generator=generator)
        for row, block in enumerate(choices.tolist()):
            if done[row]:
                continue
            blocks[row].append(block)
            steps[row] += 1
            for token in block:
                if token == eos_id:
                    done[row] = finished[row] = True
                    break
                tokens[row].append(token)
                if len(tokens[row]) == max_tokens:
                    done[row] = True
                    break
        if all(done):
            break
        added = 1 if mode == "compressed" else k
        mask = torch.cat((mask, mask.new_ones(size, added)), dim=1)
        kwargs = {"attention_mask": mask, "past_key_values": cache, "use_cache": True}
        if mode == "compressed":
            kwargs["inputs_embeds"] = reader(choices).to(hidden.dtype).unsqueeze(1)
            kwargs["position_ids"] = (lengths - 1 + step * k).unsqueeze(1)
        else:
            kwargs["input_ids"] = choices
            kwargs["position_ids"] = lengths[:, None] + (step - 1) * k + torch.arange(k, device=device)[None]
        result = backbone.model(**kwargs)
        hidden, cache = result.last_hidden_state[:, -1], result.past_key_values
    return tokens, steps, blocks, finished


def evaluate(backbone, writer, reader, tokenizer, rows, k, batch_size, max_tokens, device,
             limit=None, instruction=INSTRUCTIONS["standard"]):
    rows = rows[:limit] if limit else rows
    backbone.eval()
    results = []
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["question"]))
    for start in range(0, len(order), batch_size):
        chunk = [rows[i] for i in order[start:start + batch_size]]
        prompts = [encode(tokenizer, row, with_completion=False, instruction=instruction) for row in chunk]
        tokens, steps, _, finished = block_generate(backbone, writer, reader, prompts, k,
            tokenizer.eos_token_id, tokenizer.pad_token_id, max_tokens, device)
        for row, sample, count, ended in zip(chunk, tokens, steps, finished):
            text = tokenizer.decode(sample, skip_special_tokens=True)
            predicted = extract_answer(text)
            results.append({"id": row["id"], "correct": predicted == normalize(row["final"]),
                "predicted": predicted, "tokens": len(sample), "steps": count, "text": text, "finished": ended})
    return {"accuracy": sum(r["correct"] for r in results) / len(results), "count": len(results),
        "mean_forward_steps": sum(r["steps"] for r in results) / len(results),
        "mean_tokens": sum(r["tokens"] for r in results) / len(results),
        "tokens_per_step": sum(r["tokens"] for r in results) / max(1,sum(r["steps"] for r in results)),
        "unfinished": sum(not r["finished"] for r in results) / len(results), "samples": results[:8]}, results


def save_training_checkpoint(directory, args, step, student, writer, reader, optimizer, scheduler,
                             generator, order, history, evaluations, best_state, best_step, best_entry):
    directory.mkdir(exist_ok=True, parents=True)
    student.save_pretrained(directory / "lora")
    torch.save({"group":args.group,"step":step,
        "writer":{n:v.detach().cpu() for n,v in writer.state_dict().items() if not n.startswith(SHARED)},
        "reader":{n:v.detach().cpu() for n,v in reader.state_dict().items() if not n.startswith(SHARED)},
        "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
        "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
        "generator_rng":generator.get_state(),"python_rng":__import__('random').getstate(),
        "order":order,"history":history,"evaluations":evaluations,
        "best_state":best_state,"best_step":best_step,"best_entry":best_entry}, directory / "training.pt")
    (directory / "config.json").write_text(json.dumps(vars(args),indent=2)+"\n")


def restore_training_checkpoint(directory, args, student, writer, reader, optimizer, scheduler, generator):
    """Resume the last training parameters, Adam moments, scheduler and every saved RNG."""
    import random
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file

    directory=Path(directory)
    previous=json.loads((directory/"config.json").read_text())
    invariant=("group","k","model","init_dir","train","dev","test","seed",
        "prompts_per_step","group_size","temperature","lora_lr","adapter_lr","mtp_lr",
        "max_new_tokens","eval_max_new_tokens","dev_size","eval_every")
    for key in invariant:
        if previous[key]!=getattr(args,key):
            raise ValueError(f"Resume setting differs: {key}: {previous[key]} != {getattr(args,key)}")
    saved=torch.load(directory/"training.pt",map_location="cpu",weights_only=False)
    if saved["group"]!=args.group or saved["step"]>=args.steps:
        raise ValueError("Resume must extend the same group's completed checkpoint")
    lora=load_file(str(directory/"lora/adapter_model.safetensors"))
    set_peft_model_state_dict(student,lora,adapter_name="default")
    current=get_peft_model_state_dict(student,adapter_name="default")
    if set(current)!=set(lora) or any(not torch.equal(current[n].cpu(),lora[n]) for n in current):
        raise RuntimeError("LoRA state differs after resume")
    for label,module in (("writer",writer),("reader",reader)):
        missing,unexpected=module.load_state_dict(saved[label],strict=False)
        if unexpected or any(not name.startswith(SHARED) for name in missing):
            raise RuntimeError(f"Resume {label} state mismatch: {missing}, {unexpected}")
    optimizer.load_state_dict(saved.pop("optimizer"))
    scheduler.load_state_dict(saved.pop("scheduler"))
    # Restore RNGs after all module construction/loading, without restarting warmup.
    random.setstate(saved.pop("python_rng"))
    torch.set_rng_state(saved.pop("torch_rng"))
    cuda_rng=saved.pop("cuda_rng")
    if cuda_rng:torch.cuda.set_rng_state_all(cuda_rng)
    generator.set_state(saved.pop("generator_rng"))
    saved.pop("writer");saved.pop("reader")
    return saved
