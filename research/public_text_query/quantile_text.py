"""Empirical marginal transport from source text evidence to target text evidence."""
import torch
from lean_projection import project

class QuantileTextRetrieval:
    @torch.inference_mode()
    def __init__(self,index,gallery,strength,knots=257):
        self.state=index.state;self.strength=strength
        s=self.state
        source=project(gallery,s['source'],s['bias'])
        levels=torch.linspace(0,1,knots,device=gallery.device)
        self.x=torch.quantile(source,levels,dim=0).T.contiguous()
        self.y=torch.quantile(s['photo'],levels,dim=0).T.contiguous()

    @torch.inference_mode()
    def invert(self,query):
        s=self.state;raw=project(query,s['source'],s['bias']).T.contiguous()
        right=torch.searchsorted(self.x,raw,right=True).clamp(1,self.x.shape[1]-1)
        left=right-1;x0=self.x.gather(1,left);x1=self.x.gather(1,right)
        fraction=((raw-x0)/(x1-x0).clamp_min(1e-8)).clamp(0,1)
        return (self.y.gather(1,left)+fraction*(self.y.gather(1,right)-self.y.gather(1,left))).T

    @torch.inference_mode()
    def score(self,query):
        s=self.state;desc=s['descriptors']
        if not len(query):return query.new_empty((0,len(s['photo'])))
        values,ids=self.invert(query).topk(s['hypotheses'],dim=1)
        prior=self.strength*(values-values[:,:1]);choices=None
        if desc is not None:
            raw=project(query,desc['source']).reshape(len(query),len(s['source']),desc['count'])
            choices=raw.argmax(2).gather(1,ids)
        output=[]
        for lo in range(0,len(query),16):
            if desc is None:table=s['photo'][:,ids[lo:lo+16]].permute(1,0,2)
            else:table=desc['photo'][:,ids[lo:lo+16],choices[lo:lo+16]].permute(1,0,2)
            output.append((table+prior[lo:lo+16,None,:]).amax(2))
        return torch.cat(output)
