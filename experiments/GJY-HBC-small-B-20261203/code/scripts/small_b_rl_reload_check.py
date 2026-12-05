"""Short real-checkpoint GPU validation; does not update any training weights."""
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neural.text_blocks import rollout_batch,writer_logits,IGNORE
from scripts.small_b_rl_support import build_modules,block_generate,teacher_forced_hidden
from scripts.small_b_train import GROUPS,generate
from scripts.gsm8k_block_train import encode


def main():
    root=Path('/home/tao/gjy/GJY-HBC-small-B-20261203')
    data=Path('/data/GJY-HBC-small-B-20261203')
    state=json.loads((root/'queue-status.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained('/data/model/GJY-HBC-Qwen2.5-Math-1.5B-Instruct',local_files_only=True)
    rows=[json.loads(line) for line in (data/'prepared/dev.jsonl').read_text().splitlines()][:2]
    prompts=[encode(tokenizer,row,with_completion=False) for row in rows]
    results=[]
    for group,(k,kind,mode) in GROUPS.items():
        checkpoint=Path(state['jobs'][group]['output'])/'checkpoint-01250'
        if not (checkpoint/'config.json').exists():continue
        args=SimpleNamespace(group=group,k=k,init_dir=str(checkpoint),
            model='/data/model/GJY-HBC-Qwen2.5-Math-1.5B-Instruct',memory_limit_gib=16.)
        student,backbone,writer,reader,_,_=build_modules(args,torch.device('cuda'))
        student.eval()
        with torch.no_grad():
            old=generate(backbone,writer,reader,prompts,k,mode,
                tokenizer.eos_token_id,tokenizer.pad_token_id,32)
            new=block_generate(backbone,writer,reader,prompts,k,
                tokenizer.eos_token_id,tokenizer.pad_token_id,32,'cuda')
            assert old==new,(group,'SFT versus RL decoder mismatch after real checkpoint reload')
            sampled=block_generate(backbone,writer,reader,prompts,k,
                tokenizer.eos_token_id,tokenizer.pad_token_id,32,'cuda',temperature=1.,
                generator=torch.Generator(device='cuda').manual_seed(1))
        student.train();student.zero_grad()
        batch=rollout_batch(prompts,sampled[2],k,tokenizer.eos_token_id,tokenizer.pad_token_id,'cuda')
        hidden,_=teacher_forced_hidden(backbone,reader,batch,k)
        logits=writer_logits(writer,hidden,batch.blocks)
        mask=batch.targets!=IGNORE
        ce=torch.nn.functional.cross_entropy(logits[mask].float(),batch.targets[mask],reduction='none')
        weights=torch.tensor([.5,-.5],device='cuda')[:,None,None].expand_as(mask)[mask]
        loss=(weights*ce).sum()/mask.sum()
        loss.backward()
        parameters={id(p):p for module in (student,writer,reader) for p in module.parameters() if p.requires_grad}
        assert all(torch.isfinite(p.grad).all() for p in parameters.values() if p.grad is not None)
        results.append({'group':group,'checkpoint_reload':True,'greedy_SFT_RL_equal':True,
            'sampled_replay_backward_finite':True,'peak_cuda_gib':torch.cuda.max_memory_allocated()/2**30})
        print('GPU_CHECK_PASS',json.dumps(results[-1]),flush=True)
        del parameters,loss,weights,ce,logits,hidden,batch,student,backbone,writer,reader
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    (root/'rl-real-checkpoint-checks.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
