import torch
from torch.nn.functional import normalize

def relation(a,b,r):
    return (normalize(a-r,dim=-1)*normalize(b-a,dim=-1)).sum(-1)

def compare(q,g,source,within,other,root,labels):
    actual=g[source];same=g[within];different=g[other]
    delta=(actual-root).norm(dim=1)-(q-root).norm(dim=1)
    ent=torch.stack([relation(q,x,root) for x in (actual,same,different)],1)
    cos=torch.stack([(q*x).sum(1) for x in (actual,same,different)],1)
    result=dict(sketch_more_generic=float((delta>1e-6).float().mean()),
        indistinguishable_radius=float((delta.abs()<=1e-6).float().mean()),radial_difference=float(delta.mean()))
    for kind,values in [('entailment',ent),('cosine',cos)]:
        for i,name in [(1,'same_category'),(2,'different_category')]:
            wins=(values[:,0]>values[:,i]).float()+.5*(values[:,0]==values[:,i]).float()
            macro=torch.stack([wins[labels==c].mean() for c in labels.unique()])
            result[kind+'_'+name]=dict(win_rate=float(wins.mean()),class_macro=float(macro.mean()))
    return result,dict(radial_difference=delta.cpu(),entailment=ent.cpu(),cosine=cos.cpu())
