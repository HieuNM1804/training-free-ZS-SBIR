import math
import numpy as np
import torch
from scipy.special import gammaln,ive

def logc(k,d):
    if k<1e-8:return gammaln(d/2)-math.log(2)-d/2*math.log(math.pi)
    nu=d/2-1;scaled=ive(nu,k)
    assert scaled>0 and np.isfinite(scaled),(k,d,scaled)
    return nu*math.log(k)-d/2*math.log(2*math.pi)-math.log(scaled)-k

def marginal(vector,n,k=100.):
    d=len(vector)
    return n*logc(k,d)+logc(0,d)-logc(k*np.linalg.norm(vector),d)

def make(vector,n,children,nodes,members):
    single=float(gammaln(n)+marginal(vector,n))
    split=sum(nodes[i]['map'] for i in children) if children else -math.inf
    evidence=float(np.logaddexp(single,sum(nodes[i]['evidence'] for i in children))) if children else single
    return dict(vector=vector,n=n,children=children,members=members,stop=single>=split,
        single=single,map=max(single,split),evidence=evidence)

def select(levels,observations):
    x=observations.cpu().double().numpy();nodes=[];previous=[]
    for i in torch.unique(levels[0]).tolist():
        ids=torch.where(levels[0]==i)[0]
        nodes.append(make(x[ids.numpy()].sum(0),len(ids),[],nodes,ids));previous.append(len(nodes)-1)
    for partition in levels[1:]+[torch.zeros(len(x),dtype=torch.long)]:
        groups={}
        for child in previous:
            parent=torch.unique(partition[nodes[child]['members']]);assert len(parent)==1
            groups.setdefault(int(parent[0]),[]).append(child)
        current=[]
        for children in groups.values():
            if len(children)==1:current.append(children[0]);continue
            vector=sum(nodes[j]['vector'] for j in children);n=sum(nodes[j]['n'] for j in children)
            ids=torch.cat([nodes[j]['members'] for j in children])
            nodes.append(make(vector,n,children,nodes,ids));current.append(len(nodes)-1)
        previous=current
    assert len(previous)==1
    chosen=[]
    def visit(i):
        if nodes[i]['stop']:chosen.append(i)
        else:
            for j in nodes[i]['children']:visit(j)
    visit(previous[0]);labels=torch.full((len(x),),-1,dtype=torch.long)
    for label,i in enumerate(chosen):labels[nodes[i]['members']]=label
    assert (labels>=0).all()
    root=nodes[previous[0]]
    return labels,dict(groups=len(chosen),nodes=len(nodes),log_map_weight=root['map'],
        log_sum_weight=root['evidence'],chosen_sizes=[nodes[i]['n'] for i in chosen])
