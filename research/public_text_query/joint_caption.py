"""Joint, discrete concept-and-description inversion of each independent sketch."""
import torch
from lean_projection import project,project_tree

class JointCaptionInversion:
    def __init__(self,index,hypotheses):
        self.state=index.state
        self.hypotheses=min(hypotheses,len(self.state['source']))

    @torch.inference_mode()
    def score(self,query):
        s=self.state;desc=s['descriptors'];n=len(s['source'])
        if not len(query):return query.new_empty((0,len(s['photo'])))
        if desc is None:
            concepts=project(query,s['source'],s['bias']);choices=None
        else:
            raw=project(query,desc['source']).reshape(len(query),n,desc['count'])
            concepts,choices=raw.max(2)
            concepts=concepts+s['bias']
        if s['tree'] is not None:concepts=project_tree(query,concepts,s['tree'])
        values,ids=concepts.topk(self.hypotheses,dim=1)
        prior=100*s['query_prior']*(values-values[:,:1])
        if choices is not None:choices=choices.gather(1,ids)
        output=[]
        for lo in range(0,len(query),16):
            if choices is None:table=s['photo'][:,ids[lo:lo+16]].permute(1,0,2)
            else:table=desc['photo'][:,ids[lo:lo+16],choices[lo:lo+16]].permute(1,0,2)
            output.append((table+prior[lo:lo+16,None,:]).amax(2))
        return torch.cat(output)
