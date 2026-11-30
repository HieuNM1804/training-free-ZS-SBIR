import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

def entropy(counts):
    p=counts.double()/counts.sum();p=p[p>0]
    return float(-(p*p.log()).sum())

def information(child,witness):
    _,c=torch.unique(child,return_inverse=True);_,w=torch.unique(witness,return_inverse=True)
    nc=int(c.max())+1;nw=int(w.max())+1
    joint=torch.bincount(c*nw+w,minlength=nc*nw).reshape(nc,nw).double()
    hc=entropy(joint.sum(1));hw=entropy(joint.sum(0));hj=entropy(joint.flatten())
    value=(hc+hw-hj)/hc if hc>1e-12 else 0.
    assert -1e-9<=value<=1+1e-9,value
    return max(0.,min(1.,value))

def merge_rows(levels,truth,witnesses):
    rows=[];classes=int(truth.max())+1
    for level in range(1,len(levels)):
        child=levels[level-1];parent=levels[level]
        for group in torch.unique(parent).tolist():
            mask=parent==group;c=child[mask];y=truth[mask]
            _,ci=torch.unique(c,return_inverse=True);count=int(ci.max())+1
            if count<2:continue
            table=torch.bincount(ci*classes+y,minlength=count*classes).reshape(count,classes)
            loss=float((table.max(1).values.sum()-table.sum(0).max())/len(y))
            rows.append(dict(level=level,parent=group,size=len(y),children=count,label_loss=loss,
                **{name:information(c,v[mask]) for name,v in witnesses.items()}))
    return rows

def report(rows):
    result={}
    for level in sorted({r['level'] for r in rows}):
        part=[r for r in rows if r['level']==level];loss=np.array([r['label_loss'] for r in part]);bad=loss>.05
        scores={}
        for name in ('cross','noun','permuted'):
            values=np.array([r[name] for r in part]);valid=len(np.unique(bad))==2
            corr=float(spearmanr(values,loss).statistic) if len(np.unique(values))>1 and len(np.unique(loss))>1 else None
            scores[name]=dict(auc=float(roc_auc_score(bad,values)) if valid else None,spearman=corr)
        result[str(level)]=dict(merges=len(part),bad_merges=int(bad.sum()),scores=scores)
    return result

def verify():
    c=torch.tensor([0,0,1,1]);same=c.clone();independent=torch.tensor([0,1,0,1])
    assert abs(information(c,same)-1)<1e-12 and abs(information(c,independent))<1e-12
    assert abs(information(c,torch.zeros(4,dtype=torch.long)))<1e-12
    return dict(identical=1,independent=0,constant=0)
