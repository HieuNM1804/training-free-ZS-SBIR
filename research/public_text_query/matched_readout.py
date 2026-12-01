"""Diagnostic readouts on identical public text evidence; no index construction."""
import torch
from lean_projection import project,project_tree

class MatchedReadout:
    def __init__(self,index,mode):
        self.index=index;self.mode=mode

    @torch.inference_mode()
    def score(self,query):
        if self.mode=='reference':return self.index.score(query)
        s=self.index.state
        concepts=project(query,s['source'],s['bias'])
        if s['tree'] is not None:concepts=project_tree(query,concepts,s['tree'])
        k=1 if self.mode=='single_text' else s['hypotheses']
        if self.mode=='marginal_all':k=len(s['source'])
        values,ids=concepts.topk(k,dim=1)
        prior=100*s['query_prior']*(values-values[:,:1])
        desc=s['descriptors'] if self.mode!='maximum_names_only' else None
        if desc is not None:
            raw=project(query,desc['source'])
            choices=raw.reshape(len(query),len(s['source']),desc['count']).argmax(2).gather(1,ids)
        rows=[]
        for lo in range(0,len(query),16):
            if desc is None:e=s['photo'][:,ids[lo:lo+16]].permute(1,0,2)
            else:e=desc['photo'][:,ids[lo:lo+16],choices[lo:lo+16]].permute(1,0,2)
            joint=e+prior[lo:lo+16,None,:]
            rows.append(joint.logsumexp(2) if self.mode.startswith('marginal') else joint.amax(2))
        return torch.cat(rows)
