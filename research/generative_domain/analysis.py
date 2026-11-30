import numpy as np
import torch
from scipy.stats import rankdata

def discrimination(score,ql,gl):
    rows=[]
    for i,s in enumerate(score.cpu().numpy()):
        positive=(gl==ql[i]).numpy();n=int(positive.sum());m=int((~positive).sum())
        if n==0 or m==0:rows.append(float('nan'));continue
        auc=(rankdata(s)[positive].sum()-n*(n+1)/2)/(n*m)
        if i<8:
            a=s[positive,None];b=s[None,~positive]
            direct=float(((a>b).sum()+.5*(a==b).sum())/(n*m))
            assert abs(auc-direct)<1e-12
        rows.append(auc)
    values=torch.tensor(rows,dtype=torch.float64)
    valid=torch.isfinite(values);classes=ql[valid].unique()
    means=torch.stack([values[(ql==c)&valid].mean() for c in classes])
    return values,dict(class_macro=float(means.mean()),valid_queries=int(valid.sum()),classes=len(classes))

def contrasts(saved):
    ql=saved['query_labels'];classes=ql.unique();out={}
    base=saved['clip_clip_ap'];fq=saved['florence_clip_ap'];fg=saved['clip_florence_ap'];both=saved['florence_florence_ap']
    for name,delta in dict(query_reader=fq-base,photo_reader=fg-base,both_readers=both-base,interaction=both-fq-fg+base).items():
        delta=100*delta;macro=torch.stack([delta[ql==c].mean() for c in classes])
        ix=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        out[name]=dict(query_mean=float(delta.mean()),class_macro=float(macro.mean()),class_bootstrap_95=macro[ix].mean(1).quantile(torch.tensor([.025,.975])).tolist(),per_class=macro.tolist())
    return out
