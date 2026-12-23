"""Measure fixed-state recurrence using only frozen last-block operations."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
P=Path('/kaggle/working/clip-rank');OUT=P/'frozen-state-recurrence'
sys.path.insert(0,str(P/'residual-evidence-audit'))
sys.path.insert(0,str(P/'state-interchange'))
sys.path.insert(0,str(P/'projector-controls'))
from native_clip import build_model
from pilot import load
from study import CK
from score import evaluate

@torch.inference_mode()
def main(split):
    torch.manual_seed(42);torch.set_num_threads(1)
    cats=json.loads((P/'classes.json').read_text())[split]
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();m.requires_grad_(False);del ck
    q,qy=load('sketch',cats);g,gy=load('photo',cats);v=m.visual;b=v.transformer.resblocks[-1]
    features={};convergence={}
    for role,tokens in [('sketch',q),('photo',g)]:
        rows={t:[] for t in (1,2,4,8)};changes=[]
        for first in range(0,len(tokens),256):
            x=tokens[first:first+256].cuda();anchor=x[:,0];state=anchor;kv=b.ln_1(x.permute(1,0,2));steps=[]
            for iteration in range(1,9):
                query=b.ln_1(state[None]);a=b.attn(query,kv,kv,need_weights=False)[0][0]
                new=anchor+a;new=new+b.mlp(b.ln_2(new))
                steps.append((new.float()-state.float()).norm(dim=1)/(state.float().norm(dim=1)+1e-8));state=new
                if iteration in rows:rows[iteration].append(F.normalize((v.ln_post(state)@v.proj).float(),dim=1))
            changes.append(torch.stack(steps,1).cpu())
        features[role]={t:torch.cat(values) for t,values in rows.items()};delta=torch.cat(changes)
        convergence[role]=dict(median_relative_change=delta.median(0).values.tolist(),fraction_below_one_percent_at_8=float((delta[:,-1]<.01).float().mean()))
    draw,photo=[torch.load(P/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')];results={}
    for n in (1,2,4,8):
        qp=(100*(features['sketch'][n]@draw.T)).softmax(1);gp=(100*(features['photo'][n]@photo.T)).softmax(1)
        values=evaluate(qp,gp,qy,gy,split);results[f'step_{n}']=values;print(n,values.mean(0,dtype=np.float64).tolist(),flush=True)
    np.savez_compressed(OUT/f'rows-{split}.npz',**results)
    report=dict(split=split,queries=len(q),gallery=len(g),seed=42,diagnostic_only=True,convergence=convergence,scores_percent={n:(x.mean(0,dtype=np.float64)*100).tolist() for n,x in results.items()})
    (OUT/f'{split}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main(sys.argv[1])
