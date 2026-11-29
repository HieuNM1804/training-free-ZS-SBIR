"""Semantic dictionary diagnostic with canonical retrieval metrics."""
import json,time,hashlib
from pathlib import Path
import torch
from data import load,evaluate,summary
P=Path('/kaggle/working/clip-rank');O=P/'visual-word-dictionary-diagnosis'

@torch.inference_mode()
def finish(split,banks,meta,checks):
    begin=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    q=q[ix].cuda();ql=ql[ix];g=g.cuda()
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    qb=(100*q@t.T).softmax(-1).mean(1);gb=(100*g@u.T).softmax(-1)
    base=evaluate(qb,gb,ql,gl,split)
    rows=dict(indices=ix,labels=ql,baseline_ap=base[0].cpu(),baseline_p=base[1].cpu())
    report=dict(split=split,queries=len(ix),gallery=len(g),checks=checks,baseline=summary(*base),conditions={},word_identity={},novelty='diagnostic only',no_gradients_or_training=True)
    for condition,bank in banks.items():
        b=bank.cuda();qp=(100*q@b.T).softmax(-1).mean(1);gp=(100*g@b.T).softmax(-1)
        ap,pr=evaluate(qp,gp,ql,gl,split)
        rows[condition+'_ap']=ap.cpu();rows[condition+'_p']=pr.cpu()
        report['conditions'][condition]=summary(ap,pr,base[0])
        report['word_identity'][condition]={}
        for name,target in (('drawing',t),('photo',u)):
            order=(b@target.T).argsort(1,descending=True);ranks=(order==torch.arange(len(b),device='cuda')[:,None]).nonzero()[:,1]+1
            report['word_identity'][condition][name]=dict(top1=float((ranks==1).float().mean()),median_rank=float(ranks.float().median()))
        print(condition,report['conditions'][condition],flush=True)
    report['seconds_evaluation']=time.time()-begin
    torch.save(rows,O/(split+'.pt'));torch.save(banks,O/(split+'-banks.pt'))
    (O/(split+'-rendering.json')).write_text(json.dumps(meta,indent=2))
    report['evidence_sha256']=hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
