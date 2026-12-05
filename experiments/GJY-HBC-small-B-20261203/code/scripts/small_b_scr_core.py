"""Success-conditioned crossover on discrete compressed blocks; upstream cross loss unchanged."""
import math
import torch
import torch.nn.functional as F

from neural.block_interface import mix_packets
from neural.reinforce import cross_reinforce_loss
from neural.text_blocks import IGNORE,decode_block,rollout_batch,writer_logits
from scripts.small_b_rl_support import teacher_forced_hidden


@torch.no_grad()
def fork_generate(backbone,writer,reader,contexts,k,eos,pad,max_tokens,device,
                  temperature=1.,generator=None,forced=None,observe=None):
    """Rebuild every branch from prompt + shared discrete prefix, never from a parent suffix cache.

    contexts contain prompt token IDs and preceding K-token compressed blocks. max_tokens is
    the complete answer budget, including the shared prefix. forced supplies the deterministic
    first child block; only subsequent blocks are sampled for that branch.
    """
    if backbone._small_b_read_mode!='compressed':raise ValueError('SCR requires the original compressed reader')
    embedding=backbone.get_input_embeddings();size=len(contexts)
    prefix_lengths=[len(c['prefix'])*k for c in contexts]
    lengths=[len(c['prompt'])+len(c['prefix']) for c in contexts]
    width=max(lengths);hidden_size=embedding.weight.shape[-1]
    inputs=torch.zeros(size,width,hidden_size,device=device,dtype=embedding.weight.dtype)
    mask=torch.zeros(size,width,device=device,dtype=torch.long)
    positions=torch.zeros_like(mask)
    for row,c in enumerate(contexts):
        prompt=torch.tensor(c['prompt'],device=device)
        parts=[embedding(prompt)]
        ids=list(range(len(prompt)))
        if c['prefix']:
            parts.append(reader(torch.tensor(c['prefix'],device=device)).to(inputs.dtype))
            ids.extend(len(prompt)-1+k*j for j in range(1,len(c['prefix'])+1))
        inputs[row,-lengths[row]:]=torch.cat(parts)
        positions[row,-lengths[row]:]=torch.tensor(ids,device=device)
        mask[row,-lengths[row]:]=1
    result=backbone.model(inputs_embeds=inputs,attention_mask=mask,position_ids=positions,use_cache=True)
    hidden,cache=result.last_hidden_state[:,-1],result.past_key_values
    tokens=[[] for _ in contexts];blocks=[[] for _ in contexts]
    finished=[False]*size;done=[False]*size;steps=[0]*size
    limit=math.ceil(max(max_tokens-length for length in prefix_lengths)/k)
    for step in range(1,limit+1):
        if observe is not None:observe(step,hidden.detach().clone())
        choices=(torch.tensor(forced,device=device,dtype=torch.long) if step==1 and forced is not None
                 else decode_block(writer,hidden,temperature=temperature,generator=generator))
        for row,block in enumerate(choices.tolist()):
            if done[row]:continue
            blocks[row].append(block);steps[row]+=1
            for token in block:
                if token==eos:
                    done[row]=finished[row]=True;break
                tokens[row].append(token)
                if prefix_lengths[row]+len(tokens[row])>=max_tokens:
                    done[row]=True;break
        if all(done):break
        mask=torch.cat((mask,mask.new_ones(size,1)),dim=1)
        position=torch.tensor([len(c['prompt'])-1+(len(c['prefix'])+step)*k for c in contexts],device=device)
        result=backbone.model(inputs_embeds=reader(choices).to(hidden.dtype).unsqueeze(1),
            attention_mask=mask,position_ids=position[:,None],past_key_values=cache,use_cache=True)
        hidden,cache=result.last_hidden_state[:,-1],result.past_key_values
    return tokens,steps,blocks,finished


def crossover(a,b,k,rng):
    bits=rng.randrange(1,(1<<k)-1)
    mask=torch.tensor([(bits>>slot)&1 for slot in range(k)],dtype=torch.bool)
    child=mix_packets(torch.tensor(a),torch.tensor(b),mask).tolist()
    return child,bits


def replay_scores(backbone,writer,reader,cases,k,eos,pad,device):
    """Return sampled parent-block and sampled suffix log-probabilities for each branch.

    Child crossover-block likelihood is excluded. All K latent parent first-block slots count,
    including slots after an early EOS, because crossover can use those sampled values.
    """
    prompts=[c['context']['prompt'] for c in cases]
    complete=[c['context']['prefix']+c['blocks'] for c in cases]
    batch=rollout_batch(prompts,complete,k,eos,pad,device)
    for row,c in enumerate(cases):
        fork=len(c['context']['prefix'])
        batch.targets[row,:fork]=IGNORE
        if c['role']=='C':batch.targets[row,fork]=IGNORE
        else:batch.targets[row,fork]=batch.blocks[row,fork]
    valid_blocks=(batch.targets!=IGNORE).any(-1)
    if not valid_blocks.any():return None
    hidden,_=teacher_forced_hidden(backbone,reader,batch,k)
    logits=writer_logits(writer,hidden[valid_blocks],batch.blocks[valid_blocks])
    targets=batch.targets[valid_blocks];valid=targets!=IGNORE
    selected=logits[valid].float()
    values=-F.cross_entropy(selected,targets[valid],reduction='none')
    coordinates=valid_blocks.nonzero()
    rows=coordinates[:,0,None].expand(-1,k)[valid]
    columns=coordinates[:,1,None].expand(-1,k)[valid]
    forks=torch.tensor([len(c['context']['prefix']) for c in cases],device=device)
    is_block=columns==forks[rows]
    block=values.new_zeros(len(cases)).scatter_add(0,rows,values*is_block)
    suffix=values.new_zeros(len(cases)).scatter_add(0,rows,values*~is_block)
    with torch.no_grad():
        logp=selected.log_softmax(-1)
        entropy=-(logp.exp()*logp).sum().item()
    return block,suffix,entropy,int(valid.sum())


def branch_loss(block,suffix,roles,total_pairs):
    """Linear microbatch decomposition of the repository's exact cross_reinforce_loss.

    Only triple-success cases are passed here. Failed trials have exactly zero contribution;
    division is by ALL attempted pairs, not by the number of successes or emitted tokens.
    """
    a=block.new_tensor([role=='A' for role in roles]);b=block.new_tensor([role=='B' for role in roles])
    c=block.new_tensor([role=='C' for role in roles]);ones=torch.ones_like(block)
    return cross_reinforce_loss(a*block,b*block,a*suffix,b*suffix,c*suffix,
                               ones,ones,ones)*len(roles)/total_pairs
