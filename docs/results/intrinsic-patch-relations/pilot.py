"""Retrospective graph comparison on all same-gallery hard query pairs."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

BASE=Path('/kaggle/working/clip-rank')
OUT=BASE/'intrinsic-patch-relations'
sys.path.insert(0,str(BASE/'state-interchange'))
from pilot import load as token_load
sys.path.insert(0,str(BASE/'latent-subject-inversion'))
from run import load
from intrinsic_patch_relations import relations,relation_score


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    classes=json.loads((BASE/'classes.json').read_text())[split]
    g,_,gy,_=load('photo',classes)
    q,flip,qy,_=load('sketch',classes)
    draw,photo=[torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    qp=((100*(q@draw.T)).softmax(1)+(100*(flip@draw.T)).softmax(1))/2
    gp=(100*(g@photo.T)).softmax(1)
    all_relations={}
    for role in ('sketch','photo'):
        tokens,labels=token_load(role,classes)
        assert torch.equal(labels.cpu(),qy if role=='sketch' else gy)
        all_relations[role]=torch.cat([relations(tokens[i:i+256].cuda()).cpu()
                                     for i in range(0,len(tokens),256)])
        del tokens
    i,j=torch.triu_indices(49,49,offset=1,device='cuda')
    permutation=torch.randperm(len(i),generator=torch.Generator().manual_seed(42)).cuda()
    results={name:[] for name in ('semantic','visual','coupled','rewired','edge_distribution')}
    wrong=[]
    max_residual=0.
    for first in range(0,len(q),64):
        ids=torch.arange(first,min(first+64,len(q)),device='cuda')
        score=qp[ids]@gp.T
        valid=qy[ids.cpu()].cuda()[:,None].eq(gy.cuda()[None])
        pair=torch.stack((score.masked_fill(~valid,-torch.inf).argmax(1),
                          score.masked_fill(valid,-torch.inf).argmax(1)),1)
        wrong.append((gy[score.argmax(1).cpu()]!=qy[ids.cpu()]).numpy())
        qi=ids.repeat_interleave(2)
        gi=pair.flatten()
        left=all_relations['sketch'][qi.cpu()].cuda()
        right=all_relations['photo'][gi.cpu()].cuda()
        coupled,residual=relation_score(left,right)
        max_residual=max(max_residual,residual)
        disrupted=right.clone()
        edge=right[:,i,j][:,permutation]
        disrupted[:,i,j]=edge
        disrupted[:,j,i]=edge
        control,residual=relation_score(left,disrupted)
        max_residual=max(max_residual,residual)
        sorted_left=left[:,i,j].sort(1).values
        sorted_right=right[:,i,j].sort(1).values
        values={'semantic':(qp[qi]*gp[gi]).sum(1),'visual':(q[qi]*g[gi]).sum(1),
                'coupled':coupled,'rewired':control,
                'edge_distribution':-(sorted_left-sorted_right).square().mean(1)}
        for name,value in values.items():
            matrix=value.reshape(-1,2)
            results[name].append((matrix[:,0]-matrix[:,1]).cpu().numpy())
        if first%1024==0: print(first,len(q),max_residual,flush=True)
    arrays={name:np.concatenate(rows) for name,rows in results.items()}
    hard=np.concatenate(wrong)
    assert len(hard)==len(q) and all(np.isfinite(x).all() for x in arrays.values())
    report=dict(split=split,queries=len(q),gallery=len(g),seed=42,diagnostic_only=True,
                hard_query_count=int(hard.sum()),entropy=.05,outer_iterations=20,
                sinkhorn_iterations=40,max_marginal_residual=max_residual,
                all_pair_accuracy={k:float((v>0).mean()*100) for k,v in arrays.items()},
                hard_pair_accuracy={k:float((v[hard]>0).mean()*100) for k,v in arrays.items()})
    np.savez_compressed(OUT/f'rows-{split}.npz',hard=hard,**arrays)
    (OUT/f'{split}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
