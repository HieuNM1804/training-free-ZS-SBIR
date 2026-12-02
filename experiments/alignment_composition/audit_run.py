"""Execute preregistered label-dependent controls without selecting settings."""
import json,time
import torch
from subspace_geometry import rotation
from population_geometry import centroids,analyze


def run_diagnostics(c):
    q,qa,g,cols,mu=[c[k] for k in ['q','qa','g','columns','mu']]
    ids,evaluate,ql,gl,ql_all=[c[k] for k in ['ids','evaluate','ql','gl','ql_all']]
    qbase,gbase=q@cols,g@cols
    rq,_=rotation(qa.mean(0),mu);rg,_=rotation(g.mean(0),mu)
    qp,gp=q@rq@cols,g@rg@cols
    evaluate('tangent_cosine',[(ids,qbase,gbase)])
    evaluate('population_cosine',[(ids,qp,gp)])
    evaluate('tangent_no_gallery_norm',[(ids,qbase,gbase)],True)
    evaluate('population_no_gallery_norm',[(ids,qp,gp)],True)
    classes=ql_all.unique(sorted=True)
    assert torch.equal(classes,gl.unique(sorted=True))
    qc=centroids(qa,ql_all,classes);gc=centroids(g,gl,classes)
    rbq,_=rotation(qc.mean(0),mu);rbg,_=rotation(gc.mean(0),mu)
    evaluate('balanced_class_cosine',[(ids,q@rbq@cols,g@rbg@cols)])
    disjoint=[];mismatched=[];folds=[]
    for fold in range(2):
        held=classes[fold::2];train=classes[1-fold::2]
        ix=ids[torch.isin(ql,held)]
        trainmask=torch.isin(classes,train);heldmask=~trainmask
        a,_=rotation(qc[trainmask].mean(0),mu)
        b,_=rotation(gc[trainmask].mean(0),mu)
        wrong,_=rotation(gc[heldmask].mean(0),mu)
        disjoint.append((ix,q[ix.cuda()]@a@cols,g@b@cols))
        mismatched.append((ix,q[ix.cuda()]@a@cols,g@wrong@cols))
        folds.append(dict(query_classes=held.tolist(),anchor_classes=train.tolist(),query_count=len(ix)))
    assert sum(len(x[0]) for x in disjoint)==len(ids)
    evaluate('disjoint_class_cosine',disjoint)
    evaluate('mismatched_class_cosine',mismatched)
    from record_results import record
    record(c,qc,gc,classes,folds,analyze(qa,g,qc,gc),gbase,gp)
