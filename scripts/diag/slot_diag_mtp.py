import json, sys
sys.path.insert(0, "/home/high-bandwith-cot")
import torch
from peft import PeftModel
from transformers import AutoTokenizer
from neural.model_loading import load_causal_lm
from neural.mtp import MTPHead, MTPBlockWriter, mtp_block_logits
from neural.text_blocks import ResidualBlockReader, collate_blocks, IGNORE
from scripts.gsm8k_generate import build_prompt
M = "/jfs/hf/Qwen/Qwen3.8-27B"; RUN = "/jfs/liuhanzuo/cot-research/gsm8k/blocks-27b-mtp-std-k2"
tok = AutoTokenizer.from_pretrained(M)
base = load_causal_lm(M)
writer = MTPBlockWriter(MTPHead.from_checkpoint(M, base, dtype=torch.float32))
model = PeftModel.from_pretrained(base, RUN + "/lora").eval(); backbone = model.get_base_model()
ad = torch.load(RUN + "/adapters.pt", map_location="cuda")
writer.load_state_dict(ad["writer"], strict=False)
reader = ResidualBlockReader(backbone.get_input_embeddings(), 2, backbone.config.hidden_size, rank=ad["reader"]["down"].shape[-1]).cuda()
reader.load_state_dict(ad["reader"], strict=False)
rows = [json.loads(l) for l in open("/jfs/liuhanzuo/cot-research/gsm8k-27b/traces-test-1024.jsonl")][:200]
ex = [(tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"], tok(r["completion"], add_special_tokens=False)["input_ids"]) for r in rows]
hits = [0, 0]; tot = [0, 0]; first = [0, 0]; first_tot = [0, 0]
with torch.no_grad():
    for i in range(0, len(ex), 8):
        b = collate_blocks(ex[i:i+8], 2, tok.eos_token_id, tok.pad_token_id, torch.device("cuda"))
        pred = mtp_block_logits(backbone, reader, writer, b, 2).argmax(-1)
        for s in range(2):
            m = b.targets[..., s] != IGNORE
            hits[s] += int((pred[..., s][m] == b.targets[..., s][m]).sum()); tot[s] += int(m.sum())
            m0 = m.clone(); m0[:, 1:] = False   # first block only: no compressed input seen yet
            first[s] += int((pred[..., s][m0] == b.targets[..., s][m0]).sum()); first_tot[s] += int(m0.sum())
out = {"compressed_slot1_acc": hits[0]/tot[0], "compressed_slot2_acc": hits[1]/tot[1],
                  "first_block_slot1_acc": first[0]/first_tot[0], "first_block_slot2_acc": first[1]/first_tot[1],
                  "slots": tot}
print(json.dumps(out)); open("/jfs/liuhanzuo/cot-research/gsm8k-27b/slot-diag-mtp-std.json", "w").write(json.dumps(out, indent=2))
