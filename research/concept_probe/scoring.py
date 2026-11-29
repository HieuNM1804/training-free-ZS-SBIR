"""Canonical pilot evaluation with preserved per-query evidence."""
import json,time,hashlib
from pathlib import Path
import torch
from data import evaluate,summary
P=Path('/kaggle/working/clip-rank');O=P/'counterfactual-concept-probing'

@torch.inference_mode()
def finish(split,ix,ql,gl,q,g,t,outputs,checks):
    start=time.time();u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    gp=(100*g.cuda()@u.T).softmax(-1)
    qb=(100*q.cuda()@t.T).softmax(-1).mean(1)
    base=evaluate(qb,gp,ql,gl,split)
    rows=dict(indices=ix,labels=ql,baseline_ap=base[0].cpu(),baseline_p=base[1].cpu())
    report=dict(split=split,queries=len(ix),gallery=len(g),baseline=summary(*base),checks=checks,conditions={},no_gradients_or_training=True,novelty='provisional mechanism; not established',reference='constant white',concepts=601)
    for name,post in outputs.items():
        ap,pr=evaluate(post.cuda(),gp,ql,gl,split)
        rows[name+'_ap']=ap.cpu();rows[name+'_p']=pr.cpu()
        report['conditions'][name]=summary(ap,pr,base[0]);print(name,report['conditions'][name],flush=True)
    torch.save(rows,O/(split+'.pt'));torch.save(outputs,O/(split+'-posteriors.pt'))
    report['evidence_sha256']=hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()
    report['seconds_evaluation']=time.time()-start
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
