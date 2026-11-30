"""Canonical full-gallery scoring for all fixed concept nominees."""
import json,hashlib,time
from pathlib import Path
import torch
from data import evaluate,summary
P=Path('/kaggle/working/clip-rank');O=P/'typographic-interaction-control'

@torch.inference_mode()
def finish(split,ix,ql,gl,q,g,t,ids,out,checks,meta):
    start=time.time();u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    gp=(100*g.cuda()@u.T).softmax(-1)
    qb=(100*q.cuda()@t.T).softmax(-1).mean(1);base=evaluate(qb,gp,ql,gl,split)
    restricted=torch.zeros_like(qb);restricted.scatter_(1,ids,qb.gather(1,ids));restricted/=restricted.sum(1,keepdim=True)
    out['restricted_baseline']=restricted.cpu()
    rows=dict(indices=ix,labels=ql,nominees=ids.cpu(),baseline_ap=base[0],baseline_p=base[1])
    report=dict(split=split,queries=len(ix),gallery=len(g),baseline=summary(*base),checks=checks,conditions={},diagnostic_only=True,novelty='low; typographic factorial control',no_gradients_or_training=True)
    for name,post in out.items():
        assert torch.isfinite(post).all() and (post.sum(1)-1).abs().max()<1e-5
        ap,pr=evaluate(post.cuda(),gp,ql,gl,split)
        rows[name+'_ap']=ap;rows[name+'_p']=pr
        report['conditions'][name]=summary(ap,pr,base[0]);print(name,report['conditions'][name],flush=True)
    torch.save(rows,O/(split+'.pt'));torch.save(out,O/(split+'-posteriors.pt'))
    (O/(split+'-rendering.json')).write_text(json.dumps(meta))
    report['evidence_sha256']=hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()
    report['seconds_evaluation']=time.time()-start
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
