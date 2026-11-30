import torch
from metrics import evaluate,quality
from readout import bootstrap
import data

def means(x,y):
    y=y.cuda();n=int(y.max())+1
    out=torch.zeros(n,x.shape[1],device=x.device,dtype=x.dtype).index_add_(0,y,x)
    return out/torch.bincount(y,minlength=n).clamp_min(1)[:,None]

@torch.inference_mode()
def assess(split,qp,gp,ql,gl,old,partitions):
    sel=old['selected'];saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,partitions=partitions)
    reports={};checks={};qualities={};base=None
    for name,pair in [('baseline',None),*partitions.items()]:
        if pair is None:choices={'':None}
        else:
            qc,gc=pair
            primary=(means(qp,qc)@means(gp,gc).T)[qc[sel].cuda()][:,gc.cuda()]
            choices={'_semantic':primary}
            if name in ['joint','word_shuffle']:choices['_identity']=(qc[sel,None].cuda()==gc[None,:].cuda()).float()
            qualities[name]=dict(query=quality(qc,ql),gallery=quality(gc,gl))
        for suffix,primary in choices.items():
            label=name+suffix;ap,pr,check=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
            if base is None:base=ap
            saved[label+'_ap']=ap;saved[label+'_precision']=pr
            reports[label]=dict(**data.summary(ap,pr,base),**bootstrap(ap,base,ql[sel]));checks[label]=check
            print(split,label,reports[label],flush=True)
    assert torch.equal(saved['baseline_ap'],old['baseline_ap'])
    assert torch.equal(saved['independent_tree_semantic_ap'],old['independent_ap'])
    for name in ['joint_semantic','joint_identity','word_shuffle_semantic','word_shuffle_identity']:
        reports[name]['versus_independent_free']=bootstrap(saved[name+'_ap'],saved['independent_free_semantic_ap'],ql[sel])
        reports[name]['versus_independent_free']['delta_mAP']=float((saved[name+'_ap']-saved['independent_free_semantic_ap']).mean()*100)
    return saved,dict(reports=reports,checks=checks,qualities=qualities,baseline_replay_exact=True,independent_tree_replay_exact=True)
