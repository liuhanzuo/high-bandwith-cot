"""RL parity checks: SFT decoding, sampled-action probability replay and gradient accumulation."""
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen2Config,Qwen2ForCausalLM

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neural.block_interface import CalibratedSlotWriter
from neural.text_blocks import (MixingBlockReader,SerialSlotWriter,rollout_batch,writer_logits,IGNORE)
from scripts.small_b_train import GROUPS,PlainWriter,LastTokenReader,generate
from scripts.small_b_rl_support import block_generate,teacher_forced_hidden
import scripts.small_b_rl_support as support


def main():
    torch.manual_seed(38); torch.set_num_threads(2)
    results=[]
    for group,(k,kind,mode) in GROUPS.items():
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=31,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
            pad_token_id=0,eos_token_id=2,attention_dropout=0.)).eval()
        model._small_b_read_mode=mode
        head,embed=model.get_output_embeddings(),model.get_input_embeddings()
        writer=(PlainWriter(head) if kind=='plain' else
            SerialSlotWriter(head,embed,k,32,rank=4,serial_rank=8) if kind=='serial' else
            CalibratedSlotWriter(head,k,32,rank=4))
        reader=MixingBlockReader(embed,k,32) if mode=='compressed' else LastTokenReader(embed)
        with torch.no_grad():
            for module in (writer,reader):
                for name,p in module.named_parameters():
                    if not name.startswith(('lm_head.','embedding.')):
                        p.normal_(0,0.04)
        prompts=[[3,4,5],[6,7]]
        a=generate(model,writer,reader,prompts,k,mode,2,0,12)
        b=block_generate(model,writer,reader,prompts,k,2,0,12,'cpu')
        assert a==b,('SFT greedy decoding differs',group)
        cached_states=[]
        original_decode=support.decode_block
        def capture(writer,hidden,**kwargs):
            cached_states.append(hidden.detach().clone())
            return original_decode(writer,hidden,**kwargs)
        support.decode_block=capture
        try:
            sampled=block_generate(model,writer,reader,prompts,k,2,0,12,'cpu',
                temperature=1.,generator=torch.Generator().manual_seed(7))
        finally:
            support.decode_block=original_decode
        batch=rollout_batch(prompts,sampled[2],k,2,0,'cpu')
        hidden,_=teacher_forced_hidden(model,reader,batch,k)
        replay=writer_logits(writer,hidden,batch.blocks)
        # Recompute the same sampled actions one prefix at a time, independently of batching/cache.
        for row,prompt in enumerate(prompts):
            for j in range(len(sampled[2][row])):
                emitted=torch.tensor(sampled[2][row][j])[None,None,:]
                cached_logits=writer_logits(writer,cached_states[j][row:row+1,None,:],emitted)[0,0]
                torch.testing.assert_close(replay[row,j],cached_logits,atol=2e-6,rtol=2e-5)
                single=rollout_batch([prompt],[sampled[2][row][:j+1]],k,2,0,'cpu')
                states,_=teacher_forced_hidden(model,reader,single,k)
                expected=writer_logits(writer,states[:,-1:],single.blocks[:,-1:])[0,0]
                torch.testing.assert_close(replay[row,j],expected,atol=2e-6,rtol=2e-5)
        # EOS and padding are excluded exactly as in the repository rollout_batch.
        mask=batch.targets!=IGNORE
        denominator=sum(sum(len(blk) if 2 not in blk else blk.index(2)+1 for blk in blocks)
                        for blocks in sampled[2])
        assert int(mask.sum())==denominator
        advantages=torch.tensor([.5,-.5])
        params=list({id(p):p for module in (model,writer,reader) for p in module.parameters()}.values())
        selected=replay[mask].float()
        logp=-F.cross_entropy(selected,batch.targets[mask],reduction='none')
        weights=advantages[:,None,None].expand_as(mask)[mask]
        dense=-(weights*logp).sum()/denominator
        dense_grads=torch.autograd.grad(dense,params,allow_unused=True)
        model.zero_grad();writer.zero_grad();reader.zero_grad()
        micro_loss=0.
        for row in range(2):
            part=rollout_batch([prompts[row]],[sampled[2][row]],k,2,0,'cpu')
            states,_=teacher_forced_hidden(model,reader,part,k)
            logits=writer_logits(writer,states,part.blocks)
            valid=part.targets!=IGNORE
            loss=advantages[row]*F.cross_entropy(logits[valid].float(),part.targets[valid],reduction='sum')/denominator
            loss.backward();micro_loss+=float(loss)
        torch.testing.assert_close(torch.tensor(micro_loss),dense.detach(),atol=2e-6,rtol=2e-5)
        for p,gradient in zip(params,dense_grads):
            if gradient is not None:
                torch.testing.assert_close(p.grad,gradient,atol=3e-6,rtol=3e-4)
        rewards=torch.tensor([[1.,0.,1.,0.,1.,0.,1.,0.],[0.]*8,[1.]*8])
        adv=rewards-rewards.mean(1,keepdim=True)
        assert torch.equal(adv[0],torch.tensor([.5,-.5]*4)) and not adv[1:].any()
        results.append({'group':group,'k':k,'mode':mode,'sft_decoder':True,
            'sampled_replay':True,'eos_mask':True,'microbatch_loss_and_gradients':True})
        print('PASS',json.dumps(results[-1]),flush=True)
    if len(sys.argv)>1:
        Path(sys.argv[1]).write_text(json.dumps({'passed':True,'groups':results},indent=2)+'\n')


if __name__=='__main__':
    main()
