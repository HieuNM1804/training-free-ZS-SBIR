"""Canonical independent-query retrieval evaluation."""
from common import *
import time

@torch.inference_mode()
def finish(split,ix,ql,gl,q,g,t,u,outputs,checks,lexical,selection):
    start=time.time();gb=(100*g.cuda()@u.T).softmax(-1)
    qb=(100*q.cuda()@t.T).softmax(-1).mean(1)
    base=evaluate(qb,gb,ql,gl,split)
    rows=dict(indices=ix,labels=ql,baseline_ap=base[0].cpu(),baseline_p=base[1].cpu())
    report=dict(split=split,queries=len(ix),gallery=len(g),baseline=summary(*base),conditions={},checks=checks,lexical_heldout=lexical,selected=selection['selected'],matched_random=selection['control'],no_gradients_or_training=True,novelty='low; circuit ablation control')
    for name,post in outputs.items():
        ap,pr=evaluate(post.cuda(),gb,ql,gl,split)
        rows[name+'_ap']=ap.cpu();rows[name+'_p']=pr.cpu()
        report['conditions'][name]=summary(ap,pr,base[0]);print(name,report['conditions'][name],flush=True)
    torch.save(rows,O/(split+'.pt'));torch.save(outputs,O/(split+'-posteriors.pt'))
    report['evidence_sha256']=hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()
    report['seconds_evaluation']=time.time()-start
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
