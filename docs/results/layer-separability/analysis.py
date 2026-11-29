"""Label-assisted ABX evaluation only; no probes, fitting, or retrieval method."""
import json,hashlib
from pathlib import Path
import torch
O=Path('/kaggle/working/clip-rank/layer-domain-separability-audit')

def pairs(a,b,same):
    gen=torch.Generator().manual_seed(42);classes=b.unique().tolist()
    groups={c:(b==c).nonzero().flatten() for c in classes};positive=[];negative=[]
    for i,c in enumerate(a.tolist()):
        pool=groups[c];pool=pool[pool!=i] if same else pool
        assert len(pool)>0
        positive.append(pool[torch.randint(len(pool),(32,),generator=gen)])
        other=[k for k in classes if k!=c];nc=torch.randint(len(other),(32,),generator=gen)
        negative.append(torch.tensor([int(groups[other[k]][torch.randint(len(groups[other[k]]),(1,),generator=gen)]) for k in nc]))
    pos=torch.stack(positive);neg=torch.stack(negative)
    assert (b[pos]==a[:,None]).all() and (b[neg]!=a[:,None]).all()
    if same:assert (pos!=torch.arange(len(a))[:,None]).all()
    return pos,neg

@torch.inference_mode()
def analyze(split,saved,checks):
    torch.set_num_threads(1);report=dict(split=split,diagnostic_only=True,label_assisted_evaluation=True,no_training_or_gradients=True,views='original only',checks=checks,directions={})
    evidence={}
    for source,target in (('sketch','photo'),('photo','sketch'),('sketch','sketch'),('photo','photo')):
        a=saved[source];b=saved[target];pos,neg=pairs(a['labels'],b['labels'],source==target)
        key=source+'_to_'+target;rows={};entry={};classes=a['labels'].unique()
        for name,x in a['features'].items():
            x=x.cuda();y=b['features'][name].cuda();scores=[];margins=[]
            for off in range(0,len(x),256):
                z=x[off:off+256,None];p=pos[off:off+256].cuda();n=neg[off:off+256].cuda()
                delta=(z*(y[p]-y[n])).sum(-1)
                wins=(delta>0).float()+.5*(delta==0).float()
                scores.append(wins.mean(1).cpu());margins.append(delta.mean(1).cpu())
            wins=torch.cat(scores);margin=torch.cat(margins)
            macro=torch.stack([wins[a['labels']==c].mean() for c in classes])
            rows[name]=dict(pair_win_percent=100*float(wins.mean()),class_macro_win_percent=100*float(macro.mean()),mean_margin=float(margin.mean()))
            entry[name]=dict(per_anchor_wins=wins,per_anchor_margin=margin,class_wins=macro)
        report['directions'][key]=dict(anchors=len(a['labels']),candidates=len(b['labels']),pairs_per_anchor=32,conditions=rows)
        evidence[key]=dict(positive=pos,negative=neg,labels=a['labels'],conditions=entry)
        print(key,'native',rows['native'],'semantic',rows['semantic'],flush=True)
    path=O/(split+'.pt');torch.save(evidence,path)
    report['evidence_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
