"""Tensor-only retrieval. No model, benchmark metadata, or lexical resources needed."""
import torch
from lean_projection import project,project_tree

def move(value,device):
    if isinstance(value,torch.Tensor):return value.to(device)
    if isinstance(value,dict):return {k:move(v,device) for k,v in value.items()}
    if isinstance(value,list):return [move(v,device) for v in value]
    if isinstance(value,tuple):return tuple(move(v,device) for v in value)
    return value

class LeanPublicIndex:
    def __init__(self,artifact,device='cuda'):
        assert artifact['format_version']==1
        self.state=move(artifact,device)
        s=self.state;s['source']=s['source'].double()
        if s['tree'] is not None and len(s['tree']['internal']):
            s['tree']['source']=s['tree']['source'].double()
        if s['descriptors'] is not None:
            s['descriptors']['source']=s['descriptors']['source'].double()
        assert 0<s['hypotheses']<=len(s['source'])
        self.gallery_size=len(s['photo'])

    @classmethod
    def load(cls,path,device='cuda'):
        return cls(torch.load(path,map_location='cpu',weights_only=True),device)

    @torch.inference_mode()
    def score(self,query):
        s=self.state
        assert query.ndim==2 and query.shape[1]==s['source'].shape[1]
        if not len(query):return torch.empty((0,self.gallery_size),device=query.device)
        concepts=project(query,s['source'],s['bias'])
        if s['tree'] is not None:concepts=project_tree(query,concepts,s['tree'])
        values,ids=concepts.topk(s['hypotheses'],dim=1)
        prior=100*s['query_prior']*(values-values[:,:1])
        desc=s['descriptors']
        if desc is not None:
            raw=project(query,desc['source'])
            choices=raw.reshape(len(query),len(s['source']),desc['count']).argmax(2)
            choices=choices.gather(1,ids)
        result=[]
        for lo in range(0,len(query),16):
            if desc is None:evidence=s['photo'][:,ids[lo:lo+16]].permute(1,0,2)
            else:evidence=desc['photo'][:,ids[lo:lo+16],choices[lo:lo+16]].permute(1,0,2)
            result.append((evidence+prior[lo:lo+16,None,:]).amax(2))
        return torch.cat(result)
