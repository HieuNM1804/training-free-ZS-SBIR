"""Joint seen selection of public-text geometry; one fixed query at inference."""
import torch
from torch.nn.functional import normalize
from text_top1 import TextTop1

class TextJoint(TextTop1):
    def __init__(self,encoder,words,**unused):
        super().__init__(encoder,words)
        _,_,vh=torch.linalg.svd(self.source-self.target.double(),full_matrices=False)
        self.domain_axes=vh.T.contiguous()
        _,_,vh=torch.linalg.svd(self.target.double(),full_matrices=False)
        self.target_axes=vh.T.contiguous()
        self.banks={}
        for rank in [0,4,16,32]:
            axis=self.domain_axes[:,:rank]
            source=normalize(self.source-(self.source@axis)@axis.T,dim=-1)
            _,_,vh=torch.linalg.svd(source,full_matrices=False)
            for common in [0,1,2,4]:
                nuisance=vh[:common].T.contiguous()
                dictionary=normalize(source-(source@nuisance)@nuisance.T,dim=-1)
                self.banks[(rank,common)]=(axis,nuisance,dictionary)

    @torch.inference_mode()
    def encode_selected(self,sketches,name):
        rank,common,target_rank=map(int,name.split('_')[1].split('x'))
        axis,nuisance,dictionary=self.banks[(rank,common)]
        target_axis=self.target_axes[:,:target_rank]
        target=self.target.double()
        target=normalize(target-(target@target_axis)@target_axis.T,dim=-1)
        results=[]
        for batch in sketches.split(128):
            q=normalize(batch.double()-(batch.double()@axis)@axis.T,dim=-1)
            q=normalize(q-(q@nuisance)@nuisance.T,dim=-1)
            scores,ids=(q@dictionary.T).topk(16,dim=-1)
            weights=(30*scores).softmax(-1)
            results.append(normalize((weights[:,:,None]*target[ids]).sum(1),dim=-1).float())
        return torch.cat(results)

    @torch.inference_mode()
    def variants(self,sketches):
        names=[f'joint_{rank}x{common}x{target}' for rank,common in self.banks for target in [0,1,2]]
        return {name:self.encode_selected(sketches,name) for name in names}
