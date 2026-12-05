"""Validate crossover sampling/replay, latent EOS actions and the exact upstream gradient."""
import copy
import json
import random
import sys
from pathlib import Path

import torch
from transformers import Qwen2Config,Qwen2ForCausalLM

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neural.block_interface import CalibratedSlotWriter
from neural.text_blocks import MixingBlockReader,rollout_batch,writer_logits
from neural.reinforce import cross_reinforce_loss
from scripts.small_b_rl_support import block_generate,teacher_forced_hidden
from scripts.small_b_scr_core import fork_generate,crossover,replay_scores,branch_loss


def main():
    torch.manual_seed(91);torch.set_num_threads(2);results=[]
    for k in (2,4):
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=31,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,pad_token_id=0,
            eos_token_id=2,attention_dropout=0.)).eval()
        model._small_b_read_mode='compressed'
        writer=CalibratedSlotWriter(model.get_output_embeddings(),k,32,rank=4)
        reader=MixingBlockReader(model.get_input_embeddings(),k,32)
        with torch.no_grad():
            for module in (writer,reader):
                for name,p in module.named_parameters():
                    if not name.startswith(('lm_head.','embedding.')):p.normal_(0,.03)
        prompts=[[3,4,5],[6,7]];contexts=[{'prompt':p,'prefix':[]} for p in prompts]
        expected=block_generate(model,writer,reader,prompts,k,2,0,12,'cpu')
        actual=fork_generate(model,writer,reader,contexts,k,2,0,12,'cpu',temperature=0.)
        assert actual==expected,('empty-prefix decoder changed',k)
        contexts=[{'prompt':prompts[0],'prefix':[[8+i for i in range(k)]]},
                  {'prompt':prompts[1],'prefix':[]}]
        cached=[]
        sampled=fork_generate(model,writer,reader,contexts,k,2,0,12,'cpu',temperature=1.,
            generator=torch.Generator().manual_seed(44),observe=lambda step,h:cached.append(h))
        for row,context in enumerate(contexts):
            for index in range(len(sampled[2][row])):
                emitted=context['prefix']+sampled[2][row][:index+1]
                batch=rollout_batch([context['prompt']],[emitted],k,2,0,'cpu')
                states,_=teacher_forced_hidden(model,reader,batch,k)
                torch.testing.assert_close(states[0,-1],cached[index][row],atol=2e-6,rtol=2e-5)
        a=[8+i for i in range(k)];b=[16+i for i in range(k)]
        for seed in range(50):
            child,mask=crossover(a,b,k,random.Random(seed))
            assert 0<mask<(1<<k)-1
            assert all(child[i]==(a[i] if (mask>>i)&1 else b[i]) for i in range(k))
        child,_=crossover(a,b,k,random.Random(1))
        child_context={'prompt':prompts[0],'prefix':[[4+i for i in range(k)]]}
        cached=[]
        mixed=fork_generate(model,writer,reader,[child_context],k,2,0,16,'cpu',temperature=0.,
            forced=[child],observe=lambda step,h:cached.append(h))
        assert mixed[2][0][0]==child
        for index,h in enumerate(cached):
            history=child_context['prefix']+mixed[2][0][:index+1]
            batch=rollout_batch([child_context['prompt']],[history],k,2,0,'cpu')
            states,_=teacher_forced_hidden(model,reader,batch,k)
            torch.testing.assert_close(states[0,-1],h[0],atol=2e-6,rtol=2e-5)
        # A first-block EOS leaves latent sampled slots that may enter C; all count in parent score.
        parent_a=[2]+a[1:]
        suffix=[2]+[0]*(k-1)
        cases=[{'context':child_context,'blocks':[parent_a],'role':'A'},
               {'context':child_context,'blocks':[b,suffix],'role':'B'},
               {'context':child_context,'blocks':[child,suffix],'role':'C'}]
        block,suf,_,count=replay_scores(model,writer,reader,cases,k,2,0,'cpu')
        assert count==2*k+2 and float(block[2].detach())==0.
        # Direct equation, with a second failed attempted pair, must match microbatch accumulation.
        zero=block.new_zeros(1)
        direct=cross_reinforce_loss(torch.cat((block[0:1],zero)),torch.cat((block[1:2],zero)),
            torch.cat((suf[0:1],zero)),torch.cat((suf[1:2],zero)),torch.cat((suf[2:3],zero)),
            block.new_tensor([1.,0.]),block.new_ones(2),block.new_ones(2))
        params=list({id(p):p for module in (model,writer,reader) for p in module.parameters()}.values())
        gradients=torch.autograd.grad(direct,params,allow_unused=True)
        for p in params:p.grad=None
        accumulated=0.
        for case in cases:
            bp,sp,_,_=replay_scores(model,writer,reader,[case],k,2,0,'cpu')
            loss=branch_loss(bp,sp,[case['role']],2);loss.backward();accumulated+=float(loss.detach())
        torch.testing.assert_close(torch.tensor(accumulated),direct.detach(),atol=2e-6,rtol=2e-5)
        for p,gradient in zip(params,gradients):
            if gradient is not None:torch.testing.assert_close(p.grad,gradient,atol=3e-6,rtol=3e-4)
        # Forced C is never assigned its own independently sampled block likelihood.
        only_child={'context':child_context,'blocks':[[2]+[9]*(k-1)],'role':'C'}
        assert replay_scores(model,writer,reader,[only_child],k,2,0,'cpu') is None
        raw=[torch.tensor([1.],requires_grad=True) for _ in range(5)]
        failed=cross_reinforce_loss(*raw,torch.tensor([0.]),torch.tensor([1.]),torch.tensor([1.]))
        failed.backward();assert all(x.grad.item()==0. for x in raw)
        results.append({'k':k,'same_SFT_decoder':True,'sampled_cached_replay':True,
            'fresh_mixed_reader_and_cache':True,'nontrivial_slot_mixing':True,
            'upstream_cross_loss_and_microbatch_gradients':True,'no_child_block_score':True,
            'latent_parent_EOS_actions':True,'failed_parent_zero_gradient':True})
        print('PASS',json.dumps(results[-1]),flush=True)
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps({'passed':True,'groups':results},indent=2)+'\n')


if __name__=='__main__':main()
