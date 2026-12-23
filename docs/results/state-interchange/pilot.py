"""Test semantic-state interchangeability on retrospectively selected hard pairs."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
P=Path('/kaggle/working/clip-rank');OUT=P/'state-interchange'
sys.path.insert(0,str(P/'residual-evidence-audit'))
from native_clip import build_model
from study import CK
from state_interchange import read_with_state, projected, agreement, belief

def load(role,cats):
    records=[torch.load(OUT/f'{role}-{i}.pt',weights_only=True) for i in range(4)]
    names=sum([r['names'] for r in records],[])
    ids=sorted((i for i,n in enumerate(names) if Path(n).parent.name in cats),key=names.__getitem__)
    x=torch.cat([r['tokens'] for r in records])[ids]
    y=torch.tensor([cats.index(Path(names[i]).parent.name) for i in ids],device='cuda')
    return x,y

@torch.inference_mode()
def main(split):
    torch.manual_seed(42);torch.set_num_threads(1)
    cats=json.loads((P/'classes.json').read_text())[split]
    jit=torch.jit.load(CK,map_location='cpu');model=build_model(jit.state_dict()).cuda().eval();model.requires_grad_(False);del jit
    v=model.visual;q,qy=load('sketch',cats);g,gy=load('photo',cats)
    draw,photo=[torch.load(P/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    features={};states={}
    for name,tokens in [('q',q),('g',g)]:
        x=[];h=[]
        for i in range(0,len(tokens),256):
            t=tokens[i:i+256].cuda();a,b=read_with_state(v,t,t[:,0]);x.append(a);h.append(b)
        features[name]=torch.cat(x);states[name]=torch.cat(h)
    native=v.transformer.resblocks[-1](q[:16].cuda().permute(1,0,2))[0]
    check=float((projected(v,native)*features['q'][:16]).sum(1).min());assert check>.99999
    qp=belief(features['q'],draw).exp();gp=belief(features['g'],photo).exp()
    outputs={n:[] for n in ('semantic','visual','interchange','residual_only','image_independent')};errors=[]
    donor_index=torch.randperm(len(g),device='cuda',generator=torch.Generator(device='cuda').manual_seed(42))
    for start in range(0,len(q),128):
        end=min(start+128,len(q));qi=torch.arange(start,end,device='cuda');scores=qp[qi]@gp.T;match=qy[qi,None].eq(gy[None])
        pair=torch.stack((scores.masked_fill(~match,-torch.inf).argmax(1),scores.masked_fill(match,-torch.inf).argmax(1)),1)
        errors.append((gy[scores.argmax(1)]!=qy[qi]).cpu().numpy());candidate=pair.flatten();qid=qi.repeat_interleave(2)
        qt=q[qid.cpu()].cuda();gt=g[candidate.cpu()].cuda();qf=features['q'][qid];gf=features['g'][candidate]
        qswap,_=read_with_state(v,qt,gt[:,0]);gswap,_=read_with_state(v,gt,qt[:,0])
        diff=gt[:,0]-qt[:,0]
        qlinear=projected(v,states['q'][qid]+diff);glinear=projected(v,states['g'][candidate]-diff)
        shuffled=g[donor_index[candidate].cpu()].cuda();qshuf,_=read_with_state(v,qt,shuffled[:,0])
        vals={'semantic':(qp[qid]*gp[candidate]).sum(1),'visual':(qf*gf).sum(1),
              'interchange':agreement(qf,gf,qswap,gswap,draw,photo),
              'residual_only':agreement(qf,gf,qlinear,glinear,draw,photo),
              'image_independent':agreement(qf,gf,qshuf,gswap,draw,photo)}
        for name,value in vals.items():
            value=value.reshape(-1,2);outputs[name].append((value[:,0]-value[:,1]).cpu().numpy())
    margins={k:np.concatenate(v) for k,v in outputs.items()};bad=np.concatenate(errors)
    report=dict(split=split,queries=len(q),gallery=len(g),diagnostic_only=True,seed=42,self_consistency_min_cosine=check,baseline_top1_errors=int(bad.sum()),
                hard_pair_win_percent={k:float((v[bad]>0).mean()*100) for k,v in margins.items()},
                all_pair_win_percent={k:float((v>0).mean()*100) for k,v in margins.items()})
    (OUT/f'{split}.json').write_text(json.dumps(report,indent=2));np.savez_compressed(OUT/f'rows-{split}.npz',error=bad,**margins);print(json.dumps(report),flush=True)
if __name__=='__main__':main(sys.argv[1])
