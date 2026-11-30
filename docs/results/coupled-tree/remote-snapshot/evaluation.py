from pathlib import Path
import torch
from data import summary
from hierarchy import means
from metrics import evaluate,quality
P=Path('/kaggle/working/clip-rank');O=P/'coupled-tree-inference-control'

def assess(split,qp,gp,ql,gl,sel,partitions,paired):
    reports={};checks={};qualities={};base=None
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,partitions=partitions)
    for name in ('baseline','budget','independent','coupled','word_shuffle'):
        primary=None
        if name!='baseline':
            qc,gc=partitions[name]
            if name in paired:primary=(qc[sel,None].cuda()==gc[None,:].cuda()).float()
            else:primary=(means(qp,qc)@means(gp,gc).T)[qc[sel].cuda()][:,gc.cuda()]
            qualities[name]=dict(sketch=quality(qc,ql),photo=quality(gc,gl))
        ap,precision,check=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
        reports[name]=summary(ap,precision,base);checks[name]=check
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,reports[name],flush=True)
    old=torch.load(P/'public-vocabulary-control'/(split+'.pt'),weights_only=True)
    error=float((saved['baseline_ap']-old['baseline_ap']).abs().max());assert error<2e-6
    torch.save(saved,O/(split+'.pt'))
    return dict(reports=reports,checks=checks,partition_quality=qualities,baseline_error=error)
