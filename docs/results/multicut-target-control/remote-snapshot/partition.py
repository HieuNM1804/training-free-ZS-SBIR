import torch
from torch.nn.functional import normalize
from graph import costs,contract,fixture

def means(x,labels):
    labels=labels.to(x.device);n=int(labels.max())+1
    out=torch.zeros(n,x.shape[-1],device=x.device,dtype=x.dtype).index_add_(0,labels,x)
    return out/torch.bincount(labels,minlength=n).clamp_min(1)[:,None]

@torch.inference_mode()
def build(q,g,trees,old):
    qa=trees['query']['atoms'];ga=trees['photo']['atoms']
    a=normalize(means(normalize(q.mean(1),dim=-1),qa),dim=-1).cpu().double().numpy()
    b=normalize(means(g,ga),dim=-1).cpu().double().numpy()
    import numpy as np
    joint_cost,scaling=costs(np.concatenate([a,b]));n=len(a)
    ql,qtrace=contract(joint_cost[:n,:n]);gl,gtrace=contract(joint_cost[n:,n:])
    parts={'atoms':(qa,ga),'independent_tree':old['partitions']['independent'],'independent':(torch.from_numpy(ql)[qa],torch.from_numpy(gl)[ga])}
    labels,jtrace=contract(joint_cost)
    parts['joint']=(torch.from_numpy(labels[:n])[qa],torch.from_numpy(labels[n:])[ga])
    ca,sa=costs(a);cb,sb=costs(b);q2,tq=contract(ca);g2,tg=contract(cb)
    parts['separate_scale']=(torch.from_numpy(q2)[qa],torch.from_numpy(g2)[ga])
    traces=dict(independent_query=qtrace,independent_photo=gtrace,joint=jtrace,separate_query=tq,separate_photo=tg)
    raw=dict(joint_cost=torch.from_numpy(joint_cost),query_cost=torch.from_numpy(ca),photo_cost=torch.from_numpy(cb),query_centroids=torch.from_numpy(a),photo_centroids=torch.from_numpy(b))
    return parts,raw,dict(traces=traces,scaling=dict(joint=scaling,query=sa,photo=sb),fixture=fixture())
