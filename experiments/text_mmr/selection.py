"""Text-only MMR selection; the final representation remains an unweighted sum."""
import torch
from torch.nn.functional import normalize
from query import Baseline

class TextMMR(Baseline):
    def __init__(self,constants,relevance_weight=0.7):
        super().__init__(constants)
        assert relevance_weight in (0.7,1.0)
        self.relevance_weight=relevance_weight
        self.similarity=self.atoms@self.atoms.T

    @torch.inference_mode()
    def inspect(self,sketches):
        vectors=[];selections=[];statistics=[]
        for batch in sketches.split(128):
            q=normalize(batch.double(),dim=-1)
            q=normalize(q-(q@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            relevance=q@self.atoms.T
            top=relevance.topk(8,dim=-1).indices
            if self.relevance_weight==1.0:ids=top
            else:
                chosen=[top[:,0]];maximum=self.similarity[chosen[0]].clone()
                used=torch.zeros_like(relevance,dtype=torch.bool)
                used.scatter_(1,chosen[0][:,None],True)
                for _ in range(7):
                    score=self.relevance_weight*relevance-(1-self.relevance_weight)*maximum
                    index=score.masked_fill(used,-torch.inf).argmax(-1)
                    chosen.append(index);used.scatter_(1,index[:,None],True)
                    maximum=torch.maximum(maximum,self.similarity[index])
                ids=torch.stack(chosen,dim=1)
            assert all(len(set(row))==8 for row in ids.cpu().tolist())
            text=self.target[ids].sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            vectors.append(normalize(text,dim=-1).float());selections.append(ids)
            pair=self.similarity[ids[:,:,None],ids[:,None,:]]
            redundancy=(pair.sum((1,2))-pair.diagonal(dim1=1,dim2=2).sum(1))/56
            mean_score=relevance.gather(1,ids).mean(1)
            overlap=(ids[:,:,None]==top[:,None,:]).any(-1).float().mean(-1)
            statistics.append(torch.stack([redundancy,mean_score,overlap],dim=1))
        return torch.cat(vectors),torch.cat(selections),torch.cat(statistics)

    def __call__(self,sketches):return self.inspect(sketches)[0]
