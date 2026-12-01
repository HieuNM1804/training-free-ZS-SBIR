"""GR-CLIP-inspired source inversion; frozen targets and explicit mean provenance."""
import copy,torch
from lean_index import LeanPublicIndex
from lean_projection import project

class CenteredInversion:
    @torch.inference_mode()
    def __init__(self,index,image_center,strength):
        self.image_center=strength*image_center
        state=copy.deepcopy(index.state)
        text_center=state['source'].float().mean(0)
        def center(bank):
            return torch.nn.functional.normalize(bank.float()-strength*text_center,dim=1)
        state['source']=center(state['source'])
        state['bias']=torch.zeros_like(state['bias'])
        if state['descriptors'] is not None:
            state['descriptors']['source']=center(state['descriptors']['source'])
        if state['tree'] is not None and len(state['tree']['internal']):
            state['tree']['source']=center(state['tree']['source'])
            state['tree']['bias']=torch.zeros_like(state['tree']['bias'])
        self.index=LeanPublicIndex(state)

    @torch.inference_mode()
    def score(self,query):
        if not len(query):return self.index.score(query)
        rows=[]
        for lo in range(0,len(query),128):
            batch=query[lo:lo+128]
            padded=torch.zeros((128,query.shape[1]),device=query.device,dtype=torch.float64)
            padded[:len(batch)]=batch.double()-self.image_center.double()
            value=torch.nn.functional.normalize(padded,dim=1).float()
            rows.append(value[:len(batch)])
        value=torch.cat(rows)
        return self.index.score(value)
