"""Full-gallery study. Labels enter only after scores have been calculated."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

P=Path('/kaggle/working/clip-rank')
CACHE=P/'sketchy'
OUT=P/'rotation-correspondence'
sys.path.insert(0,str(P))
from kd_eval import _retrieval_metrics
from rotation_correspondence import compare, layout


def load(role, cats):
    names=[]; views=[]; original=[]; flip=[]
    for h in range(4):
        paths,features=torch.load(OUT/f'{role}-{h}.pt',weights_only=True)
        base,orig,flipped=torch.load(CACHE/f'tu-{role}-{h}.pt',weights_only=True)
        assert paths==base
        names.extend(paths); views.append(features); original.append(orig)
        if flipped is not None: flip.append(flipped)
    order=sorted((i for i,n in enumerate(names) if Path(n).parent.name in cats),key=names.__getitem__)
    return (torch.cat(views)[order].cuda().float(),torch.cat(original)[order].cuda(),
            torch.cat(flip)[order].cuda().float() if flip else None,
            torch.tensor([cats.index(Path(names[i]).parent.name) for i in order]))


def replay(ranks,labels,y,features,unit,split):
    data=[]
    for row,label in zip(ranks.cpu(),y,strict=True):
        ap,prec,_,_=_retrieval_metrics(unit,features,label[None],labels[row],split)
        data.append(torch.stack((ap,prec)))
    return torch.stack(data).numpy()

@torch.inference_mode()
def main(split):
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_num_threads(1)
    cats=json.loads((P/'classes.json').read_text())[split]
    g,orig_g,_,gl=load('photo',cats); q,orig_q,flip,ql=load('sketch',cats)
    expected={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552)}
    assert (len(q),len(g))==expected[split]
    ck='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    model=torch.jit.load(ck,map_location='cuda').eval(); scale=float(model.logit_scale.exp()); del model
    draw,photo=[torch.load(P/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    query=((scale*(orig_q@draw.T)).softmax(1)+(scale*(flip@draw.T)).softmax(1))/2
    gallery=(scale*(orig_g@photo.T)).softmax(1).T.contiguous()
    table=layout(g.device); gl_gpu=gl.cuda(); k=200 if split=='sketchy_2' else len(g)
    level=torch.linspace(.75,-.75,k); features=torch.stack((level,(1-level.square()).sqrt()),1);unit=torch.tensor([[1.,0.]])
    names=('semantic','visual','cyclic','scrambled','mean_views','aligned_views'); rows={n:[] for n in names}; pairs={n:[] for n in names}
    invariance=[]
    for first in range(0,len(q),32):
        ib=slice(first,min(first+32,len(q)))
        chunks=[compare(q[ib],g[a:a+1024],scale,table) for a in range(0,len(g),1024)]
        scores={n:torch.cat([v[n] for v in chunks],1) for n in chunks[0]}
        if first==0:
            origin=scores['cyclic'][:3,:20]; a=compare(q[:3].roll(1,1),g[:20],scale,table)['cyclic']; b=compare(q[:3],g[:20].roll(2,1),scale,table)['cyclic']
            repeated=compare(q[:3,:1].expand(-1,4,-1),g[:20],scale,table)['cyclic'];invariance=[float((a-origin).abs().max()),float((b-origin).abs().max()),float(repeated.abs().max())]; assert max(invariance)<.0001
        scores['visual']=orig_q[ib] @ orig_g.T
        scores['semantic']=query[ib] @ gallery
        y=ql[ib]; match=y.cuda()[:,None].eq(gl_gpu[None,:]); s=scores['semantic']; good=s.masked_fill(~match,-torch.inf).argmax(1); bad=s.masked_fill(match,-torch.inf).argmax(1); ids=torch.arange(len(y),device='cuda')
        for n in names:
            ranks=scores[n].topk(k,1).indices
            rows[n].append(replay(ranks,gl,y,features,unit,split)); pairs[n].append((scores[n][ids,good]-scores[n][ids,bad]).cpu().numpy())
        if first%1024==0:print(first,len(q),flush=True)
    values={n:np.concatenate(rows[n]) for n in names}; margins={n:np.concatenate(pairs[n]) for n in names}; baseline_wrong=margins['semantic']<0
    assert all(v.shape==(len(q),2) and np.isfinite(v).all() for v in values.values())
    out={'split':split,'queries':len(q),'gallery':len(g),'scale':scale,'invariance':invariance,'metrics':['mAP@200','P@200'] if split=='sketchy_2' else ['mAP@all','P@100'],'scores_percent':{n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in values.items()},'baseline_top1_errors':int(baseline_wrong.sum()),'fraction_winning_correct_photo_on_errors':{n:float((v[baseline_wrong]>0).mean()) for n,v in margins.items()}}
    np.savez_compressed(OUT/f'rows-{split}.npz',labels=ql.numpy(),**values,**{'margin_'+n:v for n,v in margins.items()});(OUT/f'{split}.json').write_text(json.dumps(out,indent=2));print(out,flush=True)

if __name__=='__main__': main(sys.argv[1])
