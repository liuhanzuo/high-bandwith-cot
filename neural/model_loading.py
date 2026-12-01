"""Load a causal LM for the block-CoT scripts (Qwen3 dense or Qwen3.5/3.8 hybrid, text only)."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM

# Attention/MLP projections for Qwen3, plus the Gated DeltaNet projections of Qwen3.5-family
# hybrid models (in_proj_qkv / in_proj_z / out_proj). PEFT ignores names a model does not have.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "out_proj"]


def load_causal_lm(path, device="cuda", dtype=torch.bfloat16):
    config = AutoConfig.from_pretrained(path)
    if getattr(config, "model_type", "") == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM

        model = Qwen3_5ForCausalLM.from_pretrained(path, config=config.text_config, dtype=dtype,
                                                   local_files_only=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True,
                                                     attn_implementation="sdpa")
    return model.to(device)
