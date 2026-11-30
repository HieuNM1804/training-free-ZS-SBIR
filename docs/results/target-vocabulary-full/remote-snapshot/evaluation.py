"""Paired fixed-vocabulary controls with independent metric replay."""
import torch
from data import evaluate,summary
from banks import donor_mean
from verify import metric

def score(q,g,ql,gl,banks,ids,split):
    reports={};saved={};checks={};base=None
    for name,bank in banks.items():
        qp=(100*q@bank['drawing'].T).softmax(-1).mean(1)
        gp=(100*g@bank['photo'].T).softmax(-1)
        for suffix,photo in [('',gp),('_donor64',donor_mean(gp,ids))]:
            key=name+suffix;ap,precision=evaluate(qp,photo,ql,gl,split)
            reports[key]=summary(ap,precision,base)
            if base is None:base=ap
            saved[key+'_ap']=ap;saved[key+'_precision']=precision
            a,p=metric(qp,photo,ql,gl,split)
            ae=float((ap-a).abs().max());pe=float((precision-p).abs().max())
            assert ae<2e-6 and pe<2e-6,(key,ae,pe)
            checks[key]=dict(ap_max_error=ae,precision_max_error=pe)
            print(key,reports[key],flush=True)
    return reports,saved,checks
