import numpy as np
import torch

@torch.inference_mode()
def measure(embeddings,ql,gl,same):
    matrices={n:(v[0].cuda()@v[1].cuda().T) for n,v in embeddings.items()}
    match=ql[:,None]==gl[None,:];out={};generator=torch.Generator().manual_seed(137)
    positive=[];negative=[]
    for i in range(len(ql)):
        pos=torch.where(match[i])[0];neg=torch.where(~match[i])[0]
        if same:pos=pos[pos!=i]
        assert len(pos)>0 and len(neg)>0
        positive.append(pos[torch.randint(len(pos),(128,),generator=generator)])
        negative.append(neg[torch.randint(len(neg),(128,),generator=generator)])
    pos=torch.stack(positive).cuda();neg=torch.stack(negative).cuda()
    rows=torch.arange(len(ql),device='cuda')[:,None];wins={}
    for name,s in matrices.items():
        if same:s.fill_diagonal_(-float('inf'))
        order=s.argsort(dim=1,descending=True,stable=True)[:,:64].cpu()
        if same:assert not (order==torch.arange(len(ql))[:,None]).any()
        relevance=match.gather(1,order)
        values=torch.stack([relevance[:,:k].float().mean(1) for k in (1,5,16,64)],1)
        for i in range(min(8,len(ql))):
            for j,k in enumerate((1,5,16,64)):
                count=sum(int(ql[i]==gl[g]) for g in order[i,:k].tolist())
                assert abs(float(values[i,j])-count/k)<1e-7
        delta=s[rows,pos]-s[rows,neg];wins[name]=(delta>0).float()+.5*(delta==0).float()
        out[name]=dict(purity=values,pair_win=wins[name].mean(1).cpu())
    semantic=wins['clip_semantic'];dino=wins['dinov2']
    wrong=semantic==0;correct=semantic==1
    conditional=dict(semantic_errors=int(wrong.sum()),semantic_correct=int(correct.sum()),
        dino_success_on_semantic_errors=float(dino[wrong].mean()),
        dino_failure_on_semantic_success=float((1-dino[correct]).mean()))
    return out,conditional

def stats(values,labels):
    cls=labels.unique();macro=torch.stack([values[labels==c].mean(0) for c in cls])
    return dict(sample_mean=values.mean(0).tolist(),class_mean=macro.mean(0).tolist(),per_class=macro.tolist())