"""Independent-query retrieval controls for a partial FreeCP adaptation."""
from data import evaluate,summary
import torch

def score_conditions(q,g,ql,gl,text,photo,native,spatial,permuted,split):
    gallery=(100*g@photo.T).softmax(1)
    baseline=evaluate((100*q@text.T).softmax(2).mean(1),gallery,ql,gl,split)
    logits=100*native@text.T
    report={'queries':len(q),'gallery':len(g),'baseline':summary(*baseline),'conditions':{}}
    rows={'baseline_ap':baseline[0],'baseline_p':baseline[1]}
    def record(name,mask):
        count=mask.sum(-1)
        fallback=count==0
        mask=mask|fallback[:,:,None]
        posterior=logits.masked_fill(~mask,-torch.inf).softmax(-1).mean(1)
        ap,pr=evaluate(posterior,gallery,ql,gl,split)
        report['conditions'][name]=dict(**summary(ap,pr,baseline[0]),kept_before_fallback=count.float().mean().item(),fallback_fraction=fallback.float().mean().item())
        rows[name+'_ap']=ap;rows[name+'_p']=pr
        print(name,report['conditions'][name],flush=True)
    record('native',torch.ones_like(logits,dtype=torch.bool))
    rank=logits.argsort(-1,descending=True).argsort(-1)
    for threshold in (.01,.03,.1):
        mask=spatial>threshold;count=mask.sum(-1)
        record('spatial-'+str(threshold),mask)
        record('count-matched-'+str(threshold),rank<count[:,:,None])
        record('permuted-'+str(threshold),permuted>threshold)
    return report,rows
