"""Exact tree-cut integration with fixed conjugate priors; no fitting."""
import math
import numpy as np
import torch
from scipy.special import gammaln,logsumexp

def log_marginal(counts):
    c=np.asarray(counts,dtype=np.float64);a=1./len(c)
    return float(gammaln(1.)-gammaln(1.+c.sum())+(gammaln(c+a)-gammaln(a)).sum())

def node(counts,children,nodes,members):
    single=float(gammaln(np.sum(counts)))+log_marginal(counts)
    split=sum(nodes[i]['map'] for i in children) if children else -math.inf
    total=float(np.logaddexp(single,sum(nodes[i]['evidence'] for i in children))) if children else single
    return dict(counts=counts,children=children,members=members,single=single,
        stop=single>=split,map=max(single,split),evidence=total)

def select(levels,votes,width=601):
    votes=votes.cpu();nodes=[];previous=[]
    for i in torch.unique(levels[0]).tolist():
        members=torch.where(levels[0]==i)[0]
        counts=torch.bincount(votes[members],minlength=width).numpy()
        nodes.append(node(counts,[],nodes,members));previous.append(len(nodes)-1)
    for partition in levels[1:]+[torch.zeros(len(votes),dtype=torch.long)]:
        groups={}
        for child in previous:
            parent=torch.unique(partition[nodes[child]['members']]);assert len(parent)==1
            groups.setdefault(int(parent[0]),[]).append(child)
        current=[]
        for children in groups.values():
            if len(children)==1:current.append(children[0]);continue
            counts=sum(nodes[j]['counts'] for j in children)
            members=torch.cat([nodes[j]['members'] for j in children])
            nodes.append(node(counts,children,nodes,members));current.append(len(nodes)-1)
        previous=current
    assert len(previous)==1
    chosen=[]
    def visit(i):
        if nodes[i]['stop']:chosen.append(i)
        else:
            for child in nodes[i]['children']:visit(child)
    visit(previous[0]);labels=torch.full((len(votes),),-1,dtype=torch.long)
    for label,i in enumerate(chosen):labels[nodes[i]['members']]=label
    assert (labels>=0).all()
    root=nodes[previous[0]]
    return labels,dict(groups=len(chosen),nodes=len(nodes),log_map_weight=root['map'],
        log_sum_weight=root['evidence'],chosen_sizes=[len(nodes[i]['members']) for i in chosen])

def fixture():
    votes=torch.tensor([0,0,1,1]);levels=[torch.arange(4),torch.tensor([0,0,1,1])]
    labels,report=select(levels,votes,3)
    cuts=[[[0,1,2,3]],[[0,1],[2,3]],[[0],[1],[2,3]],[[0,1],[2],[3]],[[0],[1],[2],[3]]]
    values=[]
    for cut in cuts:
        values.append(sum(float(gammaln(len(ids)))+log_marginal(torch.bincount(votes[ids],minlength=3).numpy()) for ids in cut))
    assert abs(max(values)-report['log_map_weight'])<1e-10
    assert abs(float(logsumexp(values))-report['log_sum_weight'])<1e-10
    counts=np.zeros(3);pred=0.
    for v in votes.tolist():pred+=math.log((counts[v]+1/3)/(counts.sum()+1));counts[v]+=1
    assert abs(pred-log_marginal(counts))<1e-10
    return dict(enumerated_cuts=len(cuts),evidence_error=abs(float(logsumexp(values))-report['log_sum_weight']),predictive_error=abs(pred-log_marginal(counts)))
