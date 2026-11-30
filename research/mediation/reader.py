"""Context reaches the carrier only through target-noun residual trajectories."""
import torch
from torch.nn.functional import normalize

PREFIX=24

def token_sequence(tokenizer,text):
    row=tokenizer([text])[0]
    return row[1:int(row.argmax())].tolist()

def prepare(tokenizer,words,contexts,role):
    stem='a drawing of a ' if role=='drawing' else 'a photo of the '
    stem_ids=token_sequence(tokenizer,stem)
    period=token_sequence(tokenizer,'.');assert len(period)==1
    neutral=token_sequence(tokenizer,'a scene with an object')
    neutral+=period*(PREFIX-len(neutral))
    donors=[];carriers=[];starts=[];ends=[];kept=[]
    for word,ctx in zip(words,contexts):
        ctx=list(ctx)
        while True:
            prefix=token_sequence(tokenizer,'a scene with '+', '.join('a '+words[j] for j in ctx)) if ctx else neutral[:]
            if len(prefix)<=PREFIX:break
            ctx.pop()
        prefix+=period*(PREFIX-len(prefix))
        tail=token_sequence(tokenizer,stem+word)
        assert tail[:len(stem_ids)]==stem_ids
        name=token_sequence(tokenizer,word)
        assert tail[len(stem_ids):]==name,(word,tail,name)
        donor=[49406]+prefix+tail+[49407]
        carrier=[49406]+neutral+tail+[49407]
        assert len(donor)==len(carrier)<=77
        start=1+PREFIX+len(stem_ids);end=start+len(name)
        assert donor[start:end]==carrier[start:end]==name
        donors.append(donor+[0]*(77-len(donor)))
        carriers.append(carrier+[0]*(77-len(carrier)))
        starts.append(start);ends.append(end);kept.append(ctx)
    ids=torch.tensor(donors,device='cuda');neutral_ids=torch.tensor(carriers,device='cuda')
    positions=torch.arange(77,device='cuda')[:,None]
    mask=(positions>=torch.tensor(starts,device='cuda')[None])&(positions<torch.tensor(ends,device='cuda')[None])
    return ids,neutral_ids,mask,kept

def states(model,ids):
    x=(model.token_embedding(ids)+model.positional_embedding).permute(1,0,2)
    trajectory=[]
    for block in model.transformer.resblocks:
        trajectory.append(x.clone());x=block(x)
    return trajectory,read(model,x,ids)

def read(model,x,ids):
    y=model.ln_final(x.permute(1,0,2))
    return normalize(y[torch.arange(len(ids),device=ids.device),ids.argmax(-1)]@model.text_projection,dim=-1)

def mediate(model,carrier_ids,donor_trajectory,mask):
    x=(model.token_embedding(carrier_ids)+model.positional_embedding).permute(1,0,2)
    for block,donor in zip(model.transformer.resblocks,donor_trajectory):
        x=torch.where(mask[:,:,None],donor,x)
        x=block(x)
    return read(model,x,carrier_ids)
