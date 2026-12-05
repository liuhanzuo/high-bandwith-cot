"""CPU equivalence: uninterrupted versus full-state resumed outcome-policy updates, A-G."""
import copy
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from peft import LoraConfig,get_peft_model
from transformers import Qwen2Config,Qwen2ForCausalLM

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neural.block_interface import CalibratedSlotWriter
from neural.text_blocks import MixingBlockReader,SerialSlotWriter,rollout_batch,writer_logits,IGNORE
from scripts.small_b_rl_support import block_generate,teacher_forced_hidden,restore_training_checkpoint,SHARED
from scripts.small_b_train import GROUPS,PlainWriter,LastTokenReader


def main():
    torch.set_num_threads(2);torch.manual_seed(76);random.seed(76)
    configuration=Qwen2Config(vocab_size=31,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,pad_token_id=0,eos_token_id=2,attention_dropout=0.)
    frozen=copy.deepcopy(Qwen2ForCausalLM(configuration).state_dict())
    results=[]
    for group,(k,kind,mode) in GROUPS.items():
        def make():
            base=Qwen2ForCausalLM(configuration);base.load_state_dict(frozen)
            student=get_peft_model(base,LoraConfig(r=2,lora_alpha=2,lora_dropout=0.,
                target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
            backbone=student.get_base_model();backbone._small_b_read_mode=mode
            head,embedding=backbone.get_output_embeddings(),backbone.get_input_embeddings()
            writer=(PlainWriter(head) if kind=='plain' else
                SerialSlotWriter(head,embedding,k,32,rank=4,serial_rank=8) if kind=='serial' else
                CalibratedSlotWriter(head,k,32,rank=4))
            reader=MixingBlockReader(embedding,k,32) if mode=='compressed' else LastTokenReader(embedding)
            lora=[p for p in student.parameters() if p.requires_grad]
            wp=[p for n,p in writer.named_parameters() if not n.startswith(SHARED)]
            rp=[p for n,p in reader.named_parameters() if not n.startswith(SHARED)]
            optimizer=torch.optim.AdamW([{'params':lora,'lr':2e-5},{'params':rp,'lr':1e-4},
                                        {'params':wp,'lr':1e-4}],weight_decay=0.)
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(1.,(s+1)/10))
            return student,backbone,writer,reader,optimizer,scheduler

        def update(bundle,generator,order):
            student,backbone,writer,reader,optimizer,scheduler=bundle
            if len(order)<2:order.extend(random.sample(range(3,20),17))
            choices=[order.pop(),order.pop()]
            # Consume global Torch, Python and explicit sampling RNGs to test all three restorations.
            bump=int(torch.randint(0,3,()).item())
            prompts=[[3,4,choices[0]],[5,choices[1],6+bump]]
            student.eval()
            emitted=block_generate(backbone,writer,reader,prompts,k,2,0,8,'cpu',
                temperature=1.,generator=generator)
            student.train();optimizer.zero_grad(set_to_none=True)
            batch=rollout_batch(prompts,emitted[2],k,2,0,'cpu')
            hidden,_=teacher_forced_hidden(backbone,reader,batch,k)
            logits=writer_logits(writer,hidden,batch.blocks);mask=batch.targets!=IGNORE
            advantages=torch.tensor([.5,-.5])[:,None,None].expand_as(mask)[mask]
            loss=(advantages*F.cross_entropy(logits[mask].float(),batch.targets[mask],reduction='none')).sum()/mask.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],1.)
            torch.nn.utils.clip_grad_norm_([p for module in (writer,reader) for n,p in module.named_parameters()
                                           if not n.startswith(SHARED)],1.)
            optimizer.step();scheduler.step()
            return emitted,float(loss.detach())

        def tensor_state(bundle):
            return [{n:t.detach().clone() for n,t in module.state_dict().items()}
                    for module in bundle[:4]]

        bundle=make();generator=torch.Generator().manual_seed(77);order=[]
        update(bundle,generator,order);update(bundle,generator,order)
        student,backbone,writer,reader,optimizer,scheduler=bundle
        values=dict(group=group,k=k,model='tiny',init_dir='sft',train='train',dev='dev',test='test',seed=0,
            prompts_per_step=32,group_size=8,temperature=1.,lora_lr=2e-5,adapter_lr=1e-4,mtp_lr=1e-5,
            max_new_tokens=1024,eval_max_new_tokens=1024,dev_size=200,eval_every=50,steps=150)
        with tempfile.TemporaryDirectory(prefix='GJY-HBC-resume-') as temporary:
            checkpoint=Path(temporary);student.save_pretrained(checkpoint/'lora')
            state={'group':group,'step':2,
                'writer':{n:t for n,t in writer.state_dict().items() if not n.startswith(SHARED)},
                'reader':{n:t for n,t in reader.state_dict().items() if not n.startswith(SHARED)},
                'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':[],
                'generator_rng':generator.get_state(),'order':order,'history':[{'step':1},{'step':2}],
                'evaluations':[{'step':0,'accuracy':.25}],
                'best_state':{'sentinel':torch.tensor([7.])},'best_step':0,'best_entry':{'accuracy':.25}}
            torch.save(state,checkpoint/'training.pt')
            (checkpoint/'config.json').write_text(json.dumps(values))
            expected=update(bundle,generator,order)
            expected_parameters=tensor_state(bundle)
            expected_optimizer=copy.deepcopy(optimizer.state_dict())
            expected_order=order.copy();expected_python=random.getstate();expected_torch=torch.get_rng_state()
            expected_generator=generator.get_state()
            resumed=make();new_generator=torch.Generator().manual_seed(999)
            values['steps']=500
            loaded=restore_training_checkpoint(checkpoint,SimpleNamespace(**values),resumed[0],resumed[2],
                resumed[3],resumed[4],resumed[5],new_generator)
            assert resumed[5].last_epoch==2 and loaded['best_step']==0
            assert torch.equal(loaded['best_state']['sentinel'],torch.tensor([7.]))
            actual=update(resumed,new_generator,loaded['order'])
            assert actual==expected,(group,'sampled actions/loss differ')
            for expected_module,actual_module in zip(expected_parameters,tensor_state(resumed)):
                assert expected_module.keys()==actual_module.keys()
                for name in expected_module:
                    torch.testing.assert_close(actual_module[name],expected_module[name],rtol=0,atol=0)
            current=resumed[4].state_dict()
            assert current['param_groups']==expected_optimizer['param_groups']
            for identifier,state in expected_optimizer['state'].items():
                for name,value in state.items():
                    if torch.is_tensor(value):torch.testing.assert_close(current['state'][identifier][name],value,rtol=0,atol=0)
                    else:assert current['state'][identifier][name]==value
            assert loaded['order']==expected_order and random.getstate()==expected_python
            assert torch.equal(torch.get_rng_state(),expected_torch)
            assert torch.equal(new_generator.get_state(),expected_generator)
            results.append({'group':group,'uninterrupted_equals_resumed':True,
                'parameters_optimizer_scheduler_rng_question_order':True,'best_dev_preserved':True})
            print('PASS',json.dumps(results[-1]),flush=True)
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps({'passed':True,'groups':results},indent=2)+'\n')


if __name__=='__main__':main()
