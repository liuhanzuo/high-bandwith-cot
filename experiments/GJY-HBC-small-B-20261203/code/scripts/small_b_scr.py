"""B-SCR/G-SCR: original success-conditioned crossover REINFORCE on GSM8K."""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.gsm8k_block_train import encode
from scripts.gsm8k_generate import extract_answer,normalize
from scripts.small_b_rl import slot_microbatches
from scripts.small_b_rl_support import (SHARED,build_modules,split_train,block_generate,
    evaluate,restore_training_checkpoint)
from scripts.small_b_scr_core import fork_generate,crossover,replay_scores,branch_loss


def read_jsonl(path):
    # JSON strings may contain Unicode line separators; only physical file lines delimit JSONL.
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def collect(args,questions,prompts,tokenizer,backbone,writer,reader,generator,prefix_rng):
    device=next(backbone.parameters()).device;k=args.k
    eos,pad=tokenizer.eos_token_id,tokenizer.pad_token_id
    trunks=[];trunk_steps=0;trunk_tokens=0
    for start in range(0,len(prompts),args.rollout_batch):
        t,s,b,_=block_generate(backbone,writer,reader,prompts[start:start+args.rollout_batch],k,
            eos,pad,args.max_new_tokens,device,temperature=args.temperature,generator=generator)
        trunks.extend(b);trunk_steps+=sum(s);trunk_tokens+=sum(map(len,t))
    contexts=[]
    for prompt,trunk in zip(prompts,trunks):
        cut=prefix_rng.randrange(len(trunk))
        contexts.append({'prompt':prompt,'prefix':trunk[:cut]})
    expanded=[c for c in contexts for _ in range(args.group_size)]
    tokens=[];blocks=[];parent_steps=0;finished=[]
    for start in range(0,len(expanded),args.rollout_batch):
        t,s,b,f=fork_generate(backbone,writer,reader,expanded[start:start+args.rollout_batch],k,
            eos,pad,args.max_new_tokens,device,temperature=args.temperature,generator=generator)
        tokens.extend(t);blocks.extend(b);finished.extend(f);parent_steps+=sum(s)
    def reward(context,continuation,question):
        prefix=[token for block in context['prefix'] for token in block]
        text=tokenizer.decode(prefix+continuation,skip_special_tokens=True)
        return int(extract_answer(text)==normalize(question['final']))
    parent_rewards=[reward(c,t,q) for c,t,q in zip(expanded,tokens,
                      [q for q in questions for _ in range(args.group_size)])]
    attempts=len(questions)*(args.group_size//2)
    candidates=[];identical=0
    for qi,context in enumerate(contexts):
        for pair in range(args.group_size//2):
            ai=qi*args.group_size+2*pair;bi=ai+1
            # Lazy evaluation is exact: failed parents make U_A U_B U_C zero for every child.
            if not (parent_rewards[ai] and parent_rewards[bi]):continue
            child,mask=crossover(blocks[ai][0],blocks[bi][0],k,prefix_rng)
            identical+=int(blocks[ai][0]==blocks[bi][0])
            candidates.append({'context':context,'question':questions[qi],
                'ai':ai,'bi':bi,'child':child,'mask':mask})
    successful=[];child_tokens=0;child_steps=0;child_unfinished=0
    for start in range(0,len(candidates),args.rollout_batch):
        part=candidates[start:start+args.rollout_batch]
        t,s,b,f=fork_generate(backbone,writer,reader,[c['context'] for c in part],k,
            eos,pad,args.max_new_tokens,device,temperature=args.temperature,generator=generator,
            forced=[c['child'] for c in part])
        child_steps+=sum(s);child_tokens+=sum(map(len,t));child_unfinished+=sum(not x for x in f)
        for item,continuation,emitted in zip(part,t,b):
            if reward(item['context'],continuation,item['question']):
                successful.append({**item,'blocks':emitted})
    cases=[]
    for item in successful:
        cases.extend([{'context':item['context'],'blocks':blocks[item['ai']],'role':'A'},
                      {'context':item['context'],'blocks':blocks[item['bi']],'role':'B'},
                      {'context':item['context'],'blocks':item['blocks'],'role':'C'}])
    stats={'reward_mean':sum(parent_rewards)/len(parent_rewards),'attempted_pairs':attempts,
        'successful_parent_pairs':len(candidates),'successful_triples':len(successful),
        'cross_reward_mean':len(successful)/attempts,
        'kappa':1-len(successful)/len(candidates) if candidates else None,
        'parent_pair_coverage':len(candidates)/attempts,'identical_success_parent_pairs':identical,
        'trunk_rollouts':len(prompts),'parent_rollouts':len(expanded),'child_rollouts':len(candidates),
        'trunk_tokens':trunk_tokens,'parent_tokens':sum(map(len,tokens)),'child_tokens':child_tokens,
        'trunk_forward_steps':trunk_steps,'parent_forward_steps':parent_steps,'child_forward_steps':child_steps,
        'mean_shared_prefix_tokens':sum(len(c['prefix'])*k for c in contexts)/len(contexts),
        'parent_unfinished':sum(not x for x in finished)/len(finished),
        'child_unfinished':child_unfinished/max(1,len(candidates))}
    return cases,stats


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',choices=('B','G'),required=True)
    parser.add_argument('--k',type=int,required=True)
    parser.add_argument('--model',required=True);parser.add_argument('--init-dir',required=True)
    parser.add_argument('--train',required=True);parser.add_argument('--dev',required=True)
    parser.add_argument('--test',required=True);parser.add_argument('--output-dir',required=True)
    parser.add_argument('--steps',type=int,default=500);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--prompts-per-step',type=int,default=32)
    parser.add_argument('--group-size',type=int,default=8)
    parser.add_argument('--temperature',type=float,default=1.)
    parser.add_argument('--lora-lr',type=float,default=2e-5)
    parser.add_argument('--adapter-lr',type=float,default=1e-4)
    parser.add_argument('--mtp-lr',type=float,default=1e-5)
    parser.add_argument('--max-new-tokens',type=int,default=1024)
    parser.add_argument('--eval-max-new-tokens',type=int,default=1024)
    parser.add_argument('--dev-size',type=int,default=200)
    parser.add_argument('--eval-every',type=int,default=50)
    parser.add_argument('--eval-batch-size',type=int,default=16)
    parser.add_argument('--rollout-batch',type=int,default=16)
    parser.add_argument('--slot-budget',type=int,default=1024)
    parser.add_argument('--memory-limit-gib',type=float,default=16.)
    parser.add_argument('--resume')
    args=parser.parse_args();args.method='original-cross-reinforce';args.arm=args.group+'-SCR'
    if args.group_size%2:raise ValueError('Parent group size must contain complete A/B pairs')
    random.seed(args.seed);torch.manual_seed(args.seed);started=time.monotonic()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    def log(entry):
        print(json.dumps(entry),flush=True)
        with (out/'events.jsonl').open('a') as handle:handle.write(json.dumps(entry)+'\n')
        if 'cross_reward_mean' in entry:
            with (out/'history.jsonl').open('a') as handle:handle.write(json.dumps(entry)+'\n')
    device=torch.device('cuda')
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    student,backbone,writer,reader,kind,fmt=build_modules(args,device)
    if kind!='independent' or backbone._small_b_read_mode!='compressed':
        raise ValueError('SCR additions must keep independent heads and compressed readback')
    train=read_jsonl(args.train)
    pool,dev=split_train(train,args.dev_size)
    test=read_jsonl(args.test)
    lora=[p for p in student.parameters() if p.requires_grad]
    wp=[p for n,p in writer.named_parameters() if not n.startswith(SHARED)]
    rp=[p for n,p in reader.named_parameters() if not n.startswith(SHARED)]
    optimizer=torch.optim.AdamW([{'params':lora,'lr':args.lora_lr},
        {'params':rp,'lr':args.adapter_lr},{'params':wp,'lr':args.adapter_lr}],weight_decay=0.)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(1.,(s+1)/10))
    trainable={f'lora::{n}':p for n,p in student.named_parameters() if p.requires_grad}
    trainable.update({f'writer::{n}':p for n,p in writer.named_parameters() if not n.startswith(SHARED)})
    trainable.update({f'reader::{n}':p for n,p in reader.named_parameters() if not n.startswith(SHARED)})
    def snapshot():return {n:p.detach().to('cpu',copy=True) for n,p in trainable.items()}
    def restore(state):
        with torch.no_grad():
            for name,p in trainable.items():p.copy_(state[name].to(p.device))
    def run_eval(rows,split,step):
        metrics,results=evaluate(backbone,writer,reader,tokenizer,rows,args.k,args.eval_batch_size,
            args.eval_max_new_tokens,device)
        student.train();entry={'step':step,'split':split,**{n:v for n,v in metrics.items() if n!='samples'}}
        log({'eval':entry});return entry,results
    generator=torch.Generator(device=device).manual_seed(args.seed+1)
    prefix_rng=random.Random(args.seed+2)
    if args.resume:
        config=json.loads((Path(args.resume)/'config.json').read_text())
        if config.get('method')!=args.method:raise ValueError('Cannot silently resume ordinary RL as SCR')
        saved=restore_training_checkpoint(args.resume,args,student,writer,reader,optimizer,scheduler,generator)
        prefix_rng.setstate(saved['scr_rng'])
        order,history,evaluations=saved['order'],saved['history'],saved['evaluations']
        best_state,best_step,best_entry=saved['best_state'],saved['best_step'],saved['best_entry']
        first_step=saved['step']+1
        (out/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
        for entry in evaluations:log({'eval':entry,'inherited_from_resume':True})
        log({'resumed_from':args.resume,'completed_steps':saved['step'],'target_steps':args.steps,
             'optimizer_lrs':[group['lr'] for group in optimizer.param_groups],
             'scheduler_last_epoch':scheduler.last_epoch,'scr_rng_restored':True})
        del saved
    else:
        best_entry,_=run_eval(dev,'dev',0);evaluations=[best_entry]
        best_state=snapshot();best_step=0;order=[];history=[];first_step=1
    def save(directory,step):
        directory.mkdir(parents=True,exist_ok=True);student.save_pretrained(directory/'lora')
        temporary=directory/'training.tmp'
        torch.save({'group':args.group,'step':step,'method':args.method,
            'writer':{n:t.detach().cpu() for n,t in writer.state_dict().items() if not n.startswith(SHARED)},
            'reader':{n:t.detach().cpu() for n,t in reader.state_dict().items() if not n.startswith(SHARED)},
            'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state_all(),'generator_rng':generator.get_state(),
            'scr_rng':prefix_rng.getstate(),'order':order,'history':history,'evaluations':evaluations,
            'best_state':best_state,'best_step':best_step,'best_entry':best_entry},temporary)
        temporary.replace(directory/'training.pt')
        (directory/'config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
    log({'arm':args.arm,'method':args.method,'args':vars(args),'pool':len(pool),'dev':len(dev),
         'source_cross_loss_git_blob':'6a4df1066931206b2ca0841605776ac7875ab5f0',
         'prefix_rule':'uniform block boundary of an unfiltered on-policy trunk',
         'loss_normalizer':'all attempted parent pairs, not successful pairs or token count',
         'ordinary_task_loss_added':False,'child_mixed_block_logprob_added':False})
    for step in range(first_step,args.steps+1):
        tick=time.monotonic();questions=[]
        for _ in range(args.prompts_per_step):
            if not order:order=list(range(len(pool)));random.shuffle(order)
            questions.append(pool[order.pop()])
        prompts=[encode(tokenizer,q,with_completion=False) for q in questions]
        student.eval()
        cases,stats=collect(args,questions,prompts,tokenizer,backbone,writer,reader,generator,prefix_rng)
        rollout_seconds=time.monotonic()-tick
        student.train();optimizer.zero_grad(set_to_none=True)
        loss_value=0.;entropy=0.;sampled_slots=0
        batches=slot_microbatches([len(c['context']['prefix'])+len(c['blocks']) for c in cases],
                                 args.k,args.slot_budget)
        for indices in batches:
            part=[cases[i] for i in indices]
            result=replay_scores(backbone,writer,reader,part,args.k,tokenizer.eos_token_id,
                                 tokenizer.pad_token_id,device)
            if result is None:continue
            block,suffix,ent,count=result
            loss=branch_loss(block,suffix,[c['role'] for c in part],stats['attempted_pairs'])
            loss.backward();loss_value+=float(loss.detach());entropy+=ent;sampled_slots+=count
            del result,block,suffix,loss
        lora_norm=float(torch.nn.utils.clip_grad_norm_(lora,1.)) if cases else 0.
        adapter_norm=float(torch.nn.utils.clip_grad_norm_(wp+rp,1.)) if cases else 0.
        skipped=not(math.isfinite(lora_norm) and math.isfinite(adapter_norm))
        updated=bool(cases) and not skipped
        if skipped:optimizer.zero_grad(set_to_none=True)
        elif updated:optimizer.step()
        scheduler.step()
        entry={'step':step,**stats,'loss':loss_value,'optimizer_updated':updated,'skipped':skipped,
            'slot_entropy':entropy/max(1,sampled_slots),'scored_sampled_slots':sampled_slots,
            'lora_grad_norm':lora_norm,'adapter_grad_norm':adapter_norm,
            'rollout_seconds':rollout_seconds,'step_seconds':time.monotonic()-tick}
        history.append(entry);log(entry)
        if step%args.eval_every==0 or step==args.steps:
            entry,_=run_eval(dev,'dev',step);evaluations.append(entry)
            if entry['accuracy']>best_entry['accuracy']:
                best_entry,best_step,best_state=entry,step,snapshot()
            save(out/f'checkpoint-{step:05d}',step)
    save(out/'final',args.steps)
    final_test,final_results=run_eval(test,'test',args.steps)
    if best_step!=args.steps:
        restore(best_state);best_test,best_results=run_eval(test,'test-best-dev',best_step)
    else:best_test,best_results=final_test,final_results
    student.save_pretrained(out/'lora')
    torch.save({'group':args.group,'k':args.k,'writer_kind':kind,'reader_kind':'mixing',
        'read_mode':'compressed','format':fmt,'method':args.method,'rl_step':best_step,
        'writer':{n:t.cpu() for n,t in writer.state_dict().items() if not n.startswith(SHARED)},
        'reader':{n:t.cpu() for n,t in reader.state_dict().items() if not n.startswith(SHARED)}},out/'adapters.pt')
    for tag,results in (('final',final_results),('best-dev',best_results)):
        (out/f'test-predictions-{tag}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
    report={'args':vars(args),'history':history,'dev_evaluations':evaluations,'best_dev_step':best_step,
        'test_final':final_test,'test_best_dev':best_test,'elapsed_seconds':time.monotonic()-started,
        'peak_cuda_gib':torch.cuda.max_memory_allocated()/2**30,
        'optimizer_updates':sum(r['optimizer_updated'] for r in history),
        'total_attempted_pairs':sum(r['attempted_pairs'] for r in history),
        'total_parent_pairs':sum(r['successful_parent_pairs'] for r in history),
        'total_successful_triples':sum(r['successful_triples'] for r in history)}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    done={'arm':args.arm,'method':args.method,'steps':args.steps,'best_dev_step':best_step,
          'test_final':final_test,'test_best_dev':best_test,'optimizer_updates':report['optimizer_updates']}
    (out/'SCR_DONE.json').write_text(json.dumps(done)+'\n');log({'done':done})


if __name__=='__main__':main()
