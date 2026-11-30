import torch
import data
from metrics import evaluate,quality
from readout import bootstrap
from partition import means
from banks import donor_mean

@torch.inference_mode()
def assess(split,qp,gp,ql,gl,sel,parts,neighbors,full):
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,partitions=parts)
    reports={};checks={};qualities={};base=None
    conditions=[('baseline',qp[sel],gp,None),('donor64',qp[sel],donor_mean(gp,neighbors),None)]
    for name,(qc,gc) in parts.items():
        group=(means(qp,qc)@means(gp,gc).T)[qc[sel].cuda()][:,gc.cuda()]
        conditions.append((name,qp[sel],gp,group))
        # Joint cluster IDs can have gaps within one domain; compact only for diagnostics.
        qualities[name]=dict(query=quality(torch.unique(qc,sorted=True,return_inverse=True)[1],ql),photo=quality(torch.unique(gc,sorted=True,return_inverse=True)[1],gl))
        if name=='joint':conditions.append(('joint_identity',qp[sel],gp,(qc[sel,None].cuda()==gc[None,:].cuda()).float()))
    for name,q,g,primary in conditions:
        ap,pr,checks[name]=evaluate(q,g,ql[sel],gl,split,primary)
        if base is None:base=ap
        saved[name+'_ap']=ap;saved[name+'_precision']=pr
        reports[name]=dict(**data.summary(ap,pr,base),**bootstrap(ap,base,ql[sel]))
        print(split,name,reports[name],flush=True)
    for name,prior in [('baseline','augmented'),('donor64','augmented_donor64')]:
        error=float((saved[name+'_ap']-full[prior+'_ap'][sel]).abs().max())
        checks[name]['full_subset_error']=error;assert error<2e-6
    comparisons={}
    for name,reference in [('joint','independent'),('joint_identity','independent'),('independent','independent_tree'),('joint','independent_tree'),('joint','donor64')]:
        comparisons[name+'_vs_'+reference]=dict(**bootstrap(saved[name+'_ap'],saved[reference+'_ap'],ql[sel]),delta_mAP=float((saved[name+'_ap']-saved[reference+'_ap']).mean()*100))
    return saved,dict(reports=reports,checks=checks,quality=qualities,comparisons=comparisons)
