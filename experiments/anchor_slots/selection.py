"""Exactly one public-word refinement per original top-eight anchor."""
import torch
from torch.nn.functional import normalize
from query_model import QueryModel

class ConditionalVocabulary(QueryModel):
    @torch.inference_mode()
    def __init__(self,constants):
        super().__init__(constants)
        assert self.atoms.shape==(20000,512)
        self.owners=torch.cat([(part@self.atoms[:601].T).argmax(-1) for part in self.atoms.split(512)])
        self.owners[:601]=torch.arange(601,device=self.atoms.device)

    @torch.inference_mode()
    def inspect(self,sketches):
        outputs=[];statistics=[]
        for batch in sketches.split(64):
            q=normalize(batch.double(),dim=-1)
            q=normalize(q-(q@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            score=q@self.atoms.T
            anchors=score[:,:601].topk(8,dim=-1).indices
            chosen=[];allowed=torch.zeros(len(q),device=q.device)
            for slot in range(8):
                gate=self.owners[None,:]==anchors[:,slot,None]
                allowed+=gate.sum(-1)
                chosen.append(score.masked_fill(~gate,-torch.inf).argmax(-1))
            ids=torch.stack(chosen,-1)
            assert torch.equal(self.owners[ids],anchors)
            assert (ids.sort(-1).values[:,1:]!=ids.sort(-1).values[:,:-1]).all()
            text=self.target[ids].sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
            overlap=(ids[:,:,None]==anchors[:,None,:]).any(-1).float().mean(-1)
            statistics.append(torch.stack([allowed,(ids>=601).float().mean(-1),overlap],-1))
        return torch.cat(outputs),torch.cat(statistics)

    def __call__(self,sketches):return self.inspect(sketches)[0]
