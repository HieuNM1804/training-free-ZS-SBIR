"""Separate the deployable primary from side-specific diagnostic controls."""
import json,hashlib,time
from pathlib import Path
import torch
from data import evaluate,summary
O=Path('/kaggle/working/clip-rank/contribution-readout-control')

@torch.inference_mode()
def finish(split,ix,ql,gl,q,g,t,u,out,checks):
    begin=time.time();qb=(100*q.cuda()@t.T).softmax(-1).mean(1)
    gb=(100*g.cuda()@u.T).softmax(-1);base=evaluate(qb,gb,ql,gl,split)
    controls={'native':(out['sketch_native'],out['photo_native']),
              'patch_both':(out['sketch'],out['photo']),
              'patch_query_only':(out['sketch'],gb),
              'patch_gallery_only':(qb,out['photo'])}
    rows={'indices':ix,'labels':ql,'baseline_ap':base[0].cpu(),'baseline_p':base[1].cpu()}
    report=dict(split=split,queries=len(ix),gallery=len(g),baseline=summary(*base),conditions={},checks=checks,novelty='low; pooled TraceCLIP contribution readout',no_gradients_or_training=True)
    for name,(a,b) in controls.items():
        ap,pr=evaluate(a.cuda(),b.cuda(),ql,gl,split)
        rows[name+'_ap']=ap.cpu();rows[name+'_p']=pr.cpu()
        report['conditions'][name]=summary(ap,pr,base[0]);print(name,report['conditions'][name],flush=True)
    torch.save(rows,O/(split+'.pt'))
    torch.save(dict(outputs=out,indices=ix),O/(split+'-posteriors.pt'))
    report['seconds_evaluation']=time.time()-begin
    report['evidence_sha256']=hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

